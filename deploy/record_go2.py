"""Run a trained GO2 policy headless on the test terrain (pyramids with 12 cm
steps), check it, and record its motion for drone_sim.

  python deploy/record_go2.py --policy go2_level_level13_run0 --scenario stairs_up
  python deploy/record_go2.py --policy go2_level_level13_run0 --scenario random \
         --time 300 --seed 0 --out recordings/go2_random_s0.npz --video go2_random.mp4

Scenarios
  stairs_up : straight ahead at --vx over the pyramids (acceptance test)
  random    : random commands every 1.5-4 s inside the level range
              (+-0.4 / +-0.25 / +-0.6), 20 % stops, turns back near the edge
  pyramids  : walks to random goals, 70 % of them on top of a pyramid, at a
              random speed up to 0.4 m/s, with stops (for drone_sim recordings)
  route     : checkpoints, every leg crosses a pyramid at up to --max-angle
  nature    : checkpoints A -> B -> C ... 2-3.5 m apart on the random rough
              terrain of --terrain (steps meet the robot at any angle), no
              U-turns, never stops after the start
  python deploy/record_go2.py --terrain terrains/nature10.npy --terrain-env 3 --scenario nature
Prints: highest ground reached under the body, back tilt (mean / max / time
above 10 deg), falls. The .npz holds t, qpos (19), base velocity (world),
command, tilt, ground under the body - everything drone_sim needs to replay.
Physics is the real MuJoCo model with contacts, so the feet really step on
the stairs.
"""
import argparse
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MUJOCO_GL", "egl")

from functools import partial

import mujoco
import numpy as np
import torch

import policy_net as pn
import robots
import robots.base as robot_base
import robots.gait as gait
from cpu_heightmap.heightmap import create_sensor_matrix as _raw_sensor

TERRAIN_GROUP = np.array([1, 0, 0, 0, 0, 0], np.uint8)     # floor + stairs only (robot geoms are group 2/3)


def ground_below(m, d, xy, z_top=2.0):
    gid = np.zeros(1, np.int32)
    dist = mujoco.mj_ray(m, d, np.array([xy[0], xy[1], z_top]), np.array([0.0, 0.0, -1.0]),
                         TERRAIN_GROUP, 1, -1, gid)
    return z_top - dist if dist >= 0 else 0.0


class RandomCommand:
    def __init__(self, rng, u_min, u_max, hold=(1.5, 4.0), stop_prob=0.2, area=3.5):
        self.rng, self.u_min, self.u_max = rng, np.array(u_min), np.array(u_max)
        self.hold, self.stop_prob, self.area = hold, stop_prob, area
        self.cmd = np.zeros(3)
        self.t_next = 0.0

    def __call__(self, t, pos, yaw):
        if t >= self.t_next:
            self.t_next = t + self.rng.uniform(*self.hold)
            if self.rng.random() < self.stop_prob:
                self.cmd = np.zeros(3)
            else:
                self.cmd = self.rng.uniform(self.u_min, self.u_max)
                self.cmd[0] = abs(self.cmd[0]) * (1 if self.rng.random() < 0.8 else -1)   # mostly forward
        cmd = self.cmd.copy()
        if np.max(np.abs(pos[:2])) > self.area:           # near the edge: turn towards the centre
            to_c = np.arctan2(-pos[1], -pos[0])
            err = (to_c - yaw + np.pi) % (2 * np.pi) - np.pi
            cmd[2] = np.clip(1.5 * err, self.u_min[2], self.u_max[2])
            cmd[0] = 0.3 * self.u_max[0] if abs(err) < 1.0 else 0.0
            cmd[1] = 0.0
        return cmd


class WaypointCommand:
    """Walk to random goals, most of them on top of a pyramid, at a random
    speed inside the level range; stop for a while now and then."""

    def __init__(self, rng, u_min, u_max, tops, area=4.0, p_top=0.7, square=False):
        self.rng, self.u_max, self.tops, self.area, self.p_top = rng, np.array(u_max), tops, area, p_top
        self.square = square      # approach every pyramid face at right angles
        self.queue = []
        self.goal = None
        self.speed = 0.0
        self.t_stop_end = -1.0

    def _new_goal(self, pos):
        if self.queue:
            self.goal = self.queue.pop(0)
            return
        if self.square and len(self.tops):
            # Line up 1.3 m in front of a face of a pyramid, then walk straight
            # over it along the x or y axis (perpendicular to the steps).
            top = self.tops[self.rng.integers(len(self.tops))]
            ax = np.eye(2)[self.rng.integers(2)] * self.rng.choice([-1.0, 1.0])
            pre, post = top - 2.2 * ax, top + 1.5 * ax
            if np.all(np.abs(pre) < self.area) and np.all(np.abs(post) < self.area):
                self.goal, self.queue = pre, [pre + 0.25 * ax, post]
                self.speed = self.rng.uniform(0.5, 1.0) * self.u_max[0]
                return
        if len(self.tops) and self.rng.random() < self.p_top:
            # Walk OVER a pyramid: the goal is ~1 m beyond its top, on the far side
            # (the tops are smaller than the robot, it cannot stop on them).
            top = self.tops[self.rng.integers(len(self.tops))]
            d = top - pos[:2]
            self.goal = np.clip(top + d / max(np.linalg.norm(d), 1e-6) * 1.0, -self.area, self.area)
            self.speed = self.rng.uniform(0.5, 1.0) * self.u_max[0]
            return
        else:
            self.goal = self.rng.uniform(-self.area, self.area, 2)
        self.speed = self.rng.uniform(0.5, 1.0) * self.u_max[0]

    def __call__(self, t, pos, yaw):
        if t < self.t_stop_end:
            return np.zeros(3)
        if self.goal is None or np.linalg.norm(self.goal - pos[:2]) < 0.25:
            if self.goal is not None and not self.square and self.rng.random() < 0.3:
                self.t_stop_end = t + self.rng.uniform(1.0, 4.0)
            self._new_goal(pos)
        e = self.goal - pos[:2]
        err = (np.arctan2(e[1], e[0]) - yaw + np.pi) % (2 * np.pi) - np.pi
        wz = float(np.clip(1.5 * err, -self.u_max[2], self.u_max[2]))
        vx = self.speed * max(0.0, np.cos(err)) ** 2
        return np.array([vx, 0.0, wz])


class RouteCommand:
    """A route of checkpoints A -> B -> C ..., each leg crossing one pyramid
    (up and down) on a straight line. The crossing direction is the normal of a
    pyramid face turned by a random angle in [-max_angle, +max_angle], so the
    steps are often met at an angle. No U-turns: the next pyramid is chosen
    ahead of the robot. Speed is constant along a leg (momentum). Once it
    starts walking it NEVER stops (the drone must land on a moving robot):
    no stops between legs, turns are walked as arcs (forward speed at least
    min_fwd of the leg speed)."""

    def __init__(self, rng, u_max, tops, area=4.4, max_angle=45.0, run_up=2.2, run_out=1.6,
                 speed=(0.3, 0.4), stop_prob=0.0, min_fwd=0.35):
        self.rng, self.tops, self.area = rng, tops, area
        self.max_angle, self.run_up, self.run_out = np.deg2rad(max_angle), run_up, run_out
        self.speed_rng, self.stop_prob, self.min_fwd = speed, stop_prob, min_fwd
        self.wz_max = float(u_max[2])
        self.queue, self.goal, self.speed = [], None, 0.0
        self.t_stop_end = 2.0       # stands still only at the start (the drone takes off from its back)
        self.crossings, self.angles = 0, []

    def _plan(self, pos, yaw):
        fwd = np.array([np.cos(yaw), np.sin(yaw)])
        for _ in range(300):
            top = self.tops[self.rng.integers(len(self.tops))]
            normal = np.eye(2)[self.rng.integers(2)] * self.rng.choice([-1.0, 1.0])
            dlt = self.rng.uniform(-self.max_angle, self.max_angle)
            c, s = np.cos(dlt), np.sin(dlt)
            u = np.array([c * normal[0] - s * normal[1], s * normal[0] + c * normal[1]])
            start, end = top - self.run_up * u, top + self.run_out * u
            if not (np.all(np.abs(start) < self.area) and np.all(np.abs(end) < self.area)):
                continue
            to_start = start - pos[:2]
            d = np.linalg.norm(to_start)
            if d > 0.3 and np.dot(to_start / d, fwd) < -0.2:     # far behind the robot: a U-turn
                continue
            if np.dot(u, fwd) < -0.2:                            # crossing against the heading
                continue
            self.queue = [start, end]
            self.crossing_planned = True
            self.angles.append(float(np.rad2deg(dlt)))
            self.speed = self.rng.uniform(*self.speed_rng)
            return
        self.crossing_planned = False
        self.queue = [self.rng.uniform(-1.0, 1.0, 2)]           # near the edge: back to the middle
        self.speed = self.rng.uniform(*self.speed_rng)

    def __call__(self, t, pos, yaw):
        if t < self.t_stop_end:
            return np.zeros(3)
        if self.goal is None or np.linalg.norm(self.goal - pos[:2]) < 0.3:
            if self.goal is not None and not self.queue:          # a leg is finished
                self.crossings += int(getattr(self, "crossing_planned", False))
                if self.rng.random() < self.stop_prob:
                    self.t_stop_end = t + self.rng.uniform(1.0, 3.0)
            if not self.queue:
                self._plan(pos, yaw)
            self.goal = self.queue.pop(0)
        e = self.goal - pos[:2]
        err = (np.arctan2(e[1], e[0]) - yaw + np.pi) % (2 * np.pi) - np.pi
        wz = float(np.clip(2.0 * err, -self.wz_max, self.wz_max))
        vx = self.speed * max(self.min_fwd, max(0.0, np.cos(err)) ** 2)
        return np.array([vx, 0.0, wz])


class NatureRouteCommand:
    """Checkpoints A -> B -> C ... on the rough terrain: each next checkpoint
    2-3.5 m away, at most +-100 deg from the current heading (no U-turns),
    inside the rough area. Constant speed per leg; after the first 2 s it
    never stops (turns are walked as arcs)."""

    def __init__(self, rng, u_max, area=2.8, speed=(0.3, 0.4), min_fwd=0.35):
        self.rng, self.area, self.speed_rng, self.min_fwd = rng, area, speed, min_fwd
        self.wz_max = float(u_max[2])
        self.goal, self.speed, self.t_start = None, 0.0, 2.0
        self.crossings, self.angles = 0, []

    def _plan(self, pos, yaw):
        for _ in range(200):
            a = yaw + np.deg2rad(self.rng.uniform(-100, 100))
            g = pos[:2] + self.rng.uniform(2.0, 3.5) * np.array([np.cos(a), np.sin(a)])
            if np.all(np.abs(g) < self.area):
                return g
        return self.rng.uniform(-1.0, 1.0, 2)          # near the edge: back towards the middle

    def __call__(self, t, pos, yaw):
        if t < self.t_start:
            return np.zeros(3)
        if self.goal is None or np.linalg.norm(self.goal - pos[:2]) < 0.3:
            if self.goal is not None:
                self.crossings += 1
            self.goal = self._plan(pos, yaw)
            self.speed = self.rng.uniform(*self.speed_rng)
        e = self.goal - pos[:2]
        err = (np.arctan2(e[1], e[0]) - yaw + np.pi) % (2 * np.pi) - np.pi
        wz = float(np.clip(2.0 * err, -self.wz_max, self.wz_max))
        vx = self.speed * max(self.min_fwd, max(0.0, np.cos(err)) ** 2)
        return np.array([vx, 0.0, wz])


class StatsOverlay:
    """Statistics panel drawn on each video frame (PIL): back tilt now / max /
    mean / time above 10 deg with a 10 s tilt plot, forward and lateral speed
    against the command, turn rate against the command, trunk height above the
    ground, checkpoints, pushes and the safety guard."""

    def __init__(self, title, w, h, extra=""):
        from PIL import ImageFont
        import matplotlib
        fdir = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
        sc = h / 720
        self.f = ImageFont.truetype(os.path.join(fdir, "DejaVuSans.ttf"), int(19 * sc))
        self.fb = ImageFont.truetype(os.path.join(fdir, "DejaVuSans-Bold.ttf"), int(21 * sc))
        self.fs = ImageFont.truetype(os.path.join(fdir, "DejaVuSans.ttf"), int(15 * sc))
        self.title, self.extra, self.w, self.h, self.sc = title, extra, w, h, sc
        self.t, self.tilt, self.tmax, self.tsum, self.n, self.n10 = 0.0, 0.0, 0.0, 0.0, 0, 0
        self.v = np.zeros(3); self.wz = 0.0; self.cmd = np.zeros(3); self.trunk = 0.0; self.cp = None
        self.hist, self.t_push, self.guard, self.fell = [], -10.0, False, False

    def update(self, t, tilt, v_body, wz, cmd, trunk, checkpoints, guard=False):
        a = 0.1                                       # ~0.2 s smoothing of the gait sway
        if t > 2.0:                                   # statistics while walking (as the tests)
            self.tmax = max(self.tmax, tilt); self.tsum += tilt; self.n += 1; self.n10 += tilt > 10
        self.v = (1 - a) * self.v + a * np.asarray(v_body); self.wz = (1 - a) * self.wz + a * wz
        self.t, self.tilt, self.cmd, self.trunk, self.cp, self.guard = t, tilt, np.asarray(cmd), trunk, checkpoints, guard
        self.hist.append((t, tilt))
        while self.hist and self.hist[0][0] < t - 10.0:
            self.hist.pop(0)

    def draw(self, frame, t):
        from PIL import Image, ImageDraw
        img = Image.fromarray(frame).convert("RGBA")
        lay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        g = ImageDraw.Draw(lay)
        s = self.sc; x0, y0, pw = int(14 * s), int(14 * s), int(545 * s)
        lh = int(27 * s)
        rows = [
            ("Κλίση πλάτης", f"{self.tilt:4.1f}°", (230, 70, 50) if self.tilt > 10 else None),
            ("Μέγιστη κλίση", f"{self.tmax:4.1f}°", None),
            ("Μέση κλίση", f"{self.tsum / max(self.n, 1):4.1f}°", None),
            ("Χρόνος > 10°", f"{100 * self.n10 / max(self.n, 1):4.1f} %", None),
            ("Ταχύτητα εμπρός", f"{self.v[0]:+.2f} m/s  (εντολή {self.cmd[0]:+.2f})", None),
            ("Πλάγια ταχύτητα", f"{self.v[1]:+.2f} m/s", None),
            ("Ταχύτητα στροφής", f"{self.wz:+.2f} rad/s  (εντολή {self.cmd[2]:+.2f})", None),
            ("Κορμός από έδαφος", f"{self.trunk:.2f} m", None),
        ]
        if self.cp is not None:
            rows.append(("Checkpoints", f"{self.cp}", None))
        ph = int(64 * s) + lh * len(rows) + int(118 * s)
        g.rounded_rectangle([x0, y0, x0 + pw, y0 + ph], radius=int(10 * s), fill=(15, 15, 20, 175))
        g.text((x0 + 14 * s, y0 + 10 * s), self.title, font=self.fb, fill=(255, 255, 255))
        g.text((x0 + 14 * s, y0 + 38 * s), f"t = {t:5.1f} s" + (f"   {self.extra}" if self.extra else ""),
               font=self.fs, fill=(190, 190, 190))
        y = y0 + int(64 * s)
        for k, val, col in rows:
            g.text((x0 + 14 * s, y), k, font=self.f, fill=(200, 200, 200))
            g.text((x0 + 240 * s, y), val, font=self.f, fill=col or (255, 255, 255))
            y += lh
        # tilt over the last 10 s, with the 10 deg line
        gx0, gx1, gy1 = x0 + 14 * s, x0 + pw - 14 * s, y + 104 * s
        gy0, top = y + 30 * s, 15.0
        g.text((gx0, y + 6 * s), "Κλίση, τελευταία 10 s (0–15°)", font=self.fs, fill=(170, 170, 170))
        g.rectangle([gx0, gy0, gx1, gy1], outline=(110, 110, 110))
        yl = gy1 - (gy1 - gy0) * 10 / top
        g.line([gx0, yl, gx1, yl], fill=(230, 70, 50, 200), width=1)
        if len(self.hist) > 1:
            pts = [(gx1 - (gx1 - gx0) * (t - tt) / 10.0, gy1 - (gy1 - gy0) * min(a, top) / top) for tt, a in self.hist]
            g.line(pts, fill=(120, 190, 255), width=max(2, int(2 * s)))
        # events
        ev = []
        if t - self.t_push < 0.8:
            ev.append(("ΣΠΡΩΞΙΜΟ", (255, 170, 40)))
        if self.guard:
            ev.append(("ΕΠΙΤΗΡΗΤΗΣ: ΦΡΕΝΟ", (255, 170, 40)))
        if self.fell:
            ev.append(("ΠΤΩΣΗ", (230, 50, 50)))
        ex = x0 + pw + int(14 * s)
        for txt, col in ev:
            bw = g.textlength(txt, font=self.fb) + 24 * s
            g.rounded_rectangle([ex, y0, ex + bw, y0 + 38 * s], radius=int(8 * s), fill=col + (220,))
            g.text((ex + 12 * s, y0 + 7 * s), txt, font=self.fb, fill=(20, 20, 20))
            ex += bw + 10 * s
        return np.asarray(Image.alpha_composite(img, lay).convert("RGB"))


def load_terrain(m, path, env):
    """Put the boxes of one terrain of a .npy (nature_terrain.py / levelXX.npy
    layout) into the box geoms of the test scene; the rest go far away."""
    rows = np.load(path)[env]
    rows = rows[rows[:, 2] < 50]                     # used boxes only
    box_geoms = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]
    if len(rows) > len(box_geoms):
        raise SystemExit(f"terrain has {len(rows)} boxes, the test scene only {len(box_geoms)}")
    for i, g in enumerate(box_geoms):
        b = m.geom_bodyid[g]
        if i < len(rows):
            m.body_pos[b], m.body_quat[b], m.geom_size[g] = rows[i, :3], rows[i, 3:7], rows[i, 7:]
        else:
            m.body_pos[b], m.body_quat[b], m.geom_size[g] = [200.0 + i, 200.0, -5.0], [1, 0, 0, 0], [0.05, 0.05, 0.05]
        m.geom_rbound[g] = float(np.linalg.norm(m.geom_size[g]))
        m.geom_aabb[g] = np.r_[0.0, 0.0, 0.0, m.geom_size[g]]
        # The body's bounding-volume tree (used by MuJoCo's midphase when the
        # other body has several collision geoms, e.g. the full-collision legs)
        # was built for the placeholder box: update it too, or contacts with
        # the resized box are silently missed.
        if m.body_bvhnum[b] == 1:
            m.bvh_aabb[m.body_bvhadr[b]] = np.r_[m.geom_pos[g], m.geom_size[g]]
    print(f"terrain {path} #{env}: {len(rows)} boxes, step {100 * 2 * rows[:, 9].min():.1f} cm, "
          f"highest {np.max(rows[:, 2] + rows[:, 9]):.2f} m")


def pyramid_tops(m):
    """xy of the highest boxes of the terrain (the pyramid tops), whatever their height."""
    rows = []
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX:
            continue
        b = m.geom_bodyid[g]
        rows.append((m.body_pos[b][2] + m.geom_pos[g][2] + m.geom_size[g][2],
                     m.body_pos[b][:2] + m.geom_pos[g][:2]))
    if not rows:
        return np.zeros((0, 2))
    top = max(r[0] for r in rows)
    return np.array([xy for z, xy in rows if z > top - 0.01])


def terrain_boxes(m):
    """Axis-aligned boxes of the terrain: (centre x, centre y, half x, half y, top z).
    The test terrain only uses 90-degree rotations, so this is exact."""
    out = []
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX:
            continue
        b = m.geom_bodyid[g]
        R = np.zeros(9); mujoco.mju_quat2Mat(R, m.body_quat[b]); R = R.reshape(3, 3)
        c = m.body_pos[b] + R @ m.geom_pos[g]
        h = np.abs(R) @ m.geom_size[g]
        if c[2] + h[2] > 0.005 and abs(c[0]) < 50 and abs(c[1]) < 50:     # skip parked boxes
            out.append([c[0], c[1], h[0], h[1], c[2] + h[2]])
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="go2")
    ap.add_argument("--policy", default="go2_level_level13_run0", help="name under policies/policy_<name>")
    ap.add_argument("--method", default="level", help="observation layout: level/pgtt (same) or baseline")
    ap.add_argument("--scenario", choices=["stairs_up", "random", "pyramids", "pyramids_square", "route", "nature"],
                    default="stairs_up")
    ap.add_argument("--max-angle", type=float, default=45.0, help="route: max angle to the step face (deg)")
    ap.add_argument("--speed", type=float, nargs=2, default=[0.3, 0.4], metavar=("MIN", "MAX"),
                    help="route: walking speed of each leg, random in [MIN, MAX] m/s (the level policy "
                         "was trained up to 0.4 m/s)")
    ap.add_argument("--vx", type=float, default=0.4)
    ap.add_argument("--time", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", type=float, nargs=2, default=None, help="start x y (default: stairs_up 0.6 -2.8, random 0 0)")
    ap.add_argument("--freq", type=float, default=None, help="gait frequency (Hz)")
    ap.add_argument("--out", default=None, help="recording .npz")
    ap.add_argument("--video", default=None)
    ap.add_argument("--video-size", type=int, nargs=2, default=[1280, 720], metavar=("W", "H"),
                    help="video resolution (default 1280 720)")
    ap.add_argument("--no-overlay", action="store_true",
                    help="video without the statistics panel (tilt, speed, turn rate, ...)")
    ap.add_argument("--video-title", default=None, help="title in the statistics panel (default: the policy name)")
    ap.add_argument("--step-height", type=float, default=None,
                    help="rescale the terrain so every step is this high (m), e.g. 0.10")
    ap.add_argument("--terrain", default=None,
                    help="terrain .npy (terrain/nature_terrain.py) instead of the pyramids of the test scene")
    ap.add_argument("--terrain-env", type=int, default=0, help="which terrain of the .npy")
    ap.add_argument("--commands", choices=["level", "level_fast"], default="level",
                    help="command range of the policy: level (+-0.4/0.25/0.6) or level_fast "
                         "(+-0.5/0.3/0.7); sets the turning limit and the range check of --speed")
    ap.add_argument("--wz-max", type=float, default=None,
                    help="turning-rate limit of the route (rad/s); default: from --commands")
    ap.add_argument("--extra-mass", type=float, default=0.0,
                    help="payload on the back (kg): landing pad + drone, added to the trunk "
                         "7 cm above its centre of mass")
    ap.add_argument("--guard", choices=["none", "brake", "slow"], default="none",
                    help="safety supervisor around the policy (works on the real robot too: "
                         "IMU only): when the back tilts more than --guard-tilt or the trunk "
                         "rolls/pitches faster than --guard-rate, the command is set to 0 (brake) "
                         "or scaled by --guard-scale (slow) for --guard-hold seconds")
    ap.add_argument("--guard-tilt", type=float, default=10.0, help="deg")
    ap.add_argument("--guard-rate", type=float, default=99.0, help="rad/s, |roll rate, pitch rate| (off by default: the gait itself reaches 1.5-2)")
    ap.add_argument("--guard-hold", type=float, default=1.0, help="s")
    ap.add_argument("--guard-scale", type=float, default=0.3, help="command scale for --guard slow")
    ap.add_argument("--stress", action="store_true",
                    help="sim2real stress test: +20 ms control latency, LiDAR heightmap 0.1 s "
                         "old with +-3 cm localisation error and +-2 cm noise, floor friction "
                         "x0.7, motor Kp/Kd x0.9 and a 0.3 m/s push every 3-6 s")
    ap.add_argument("--no-push", action="store_true",
                    help="with --stress: no pushes (latency, LiDAR map errors, friction and motors "
                         "only, as in a normal lab run)")
    ap.add_argument("--hm-scale", type=float, default=1.0,
                    help="multiply the heightmap the policy sees (deploy_real.py of the original "
                         "code used 1.5): tests how sensitive a policy is to a mis-scaled map")
    ap.add_argument("--full-collision", action="store_true",
                    help="body and legs collide too (training uses a feet-only model)")
    args = ap.parse_args()
    t_end = args.time or (20.0 if args.scenario == "stairs_up" else 120.0)
    rng = np.random.default_rng(args.seed)

    consts = robots.get_robot_config(args.robot)
    cfg = consts.default_config()
    lvl = getattr(consts, f"{args.commands}_config")() if hasattr(consts, f"{args.commands}_config") else cfg
    print(f"commands {args.commands}: u_max {list(lvl.command_config.u_max)}")
    u_min, u_max = list(lvl.command_config.u_min), list(lvl.command_config.u_max)
    if args.wz_max is not None:   # tighter turning limit for the routes
        u_min[2], u_max[2] = -args.wz_max, args.wz_max
        print(f"turning limit {args.wz_max} rad/s")
    gait_freq = args.freq or consts.DEPLOY_DEFAULTS["gait_freq"]
    sensor = partial(_raw_sensor, dist_x=consts.dist_x, dist_y=consts.dist_y,
                     num_heightscans=consts.num_heightscans, num_widthscans=consts.num_widthscans)

    xml = consts.TEST_STAIRS_XML
    if args.full_collision:
        # Same terrain, but the robot model with collisions on body, thighs and calves.
        # The same full-collision robot as in training (experiments/train_full_collision.sh), if this
        # robot config has it; otherwise the menagerie go2_mjx.xml.
        full = consts.full_collisions_robot_xml().name if hasattr(consts, "full_collisions_robot_xml") else "go2_mjx.xml"
        txt = xml.read_text().replace("go2_mjx_feetonly.xml", full)
        xml = xml.parent / "_terrain_test_fullcol.xml"
        if not xml.exists() or xml.read_text() != txt:   # parallel runs: write only if needed
            xml.write_text(txt)
    m = mujoco.MjModel.from_xml_path(xml.as_posix(), assets=robot_base.get_assets(consts))
    if args.terrain:
        load_terrain(m, args.terrain, args.terrain_env)
    if args.stress:
        m.geom_friction[:, 0] *= 0.7
        m.actuator_gainprm[:, 0] *= 0.9
        m.actuator_biasprm[:, 1:3] *= 0.9
        srng = np.random.default_rng(args.seed + 1000)   # own stream: same routes as without --stress
        stress_xy = srng.uniform(-0.03, 0.03, 2)
        print(f"stress test: latency 20 ms, heightmap 0.1 s old, offset {stress_xy.round(3)} m, "
              "noise +-2 cm, friction x0.7, Kp/Kd x0.9, pushes 0.3 m/s every 3-6 s")
    if args.extra_mass > 0:
        # Payload as a point mass 7 cm above the trunk's centre of mass (top of
        # the back): new mass, shifted centre of mass and parallel-axis inertia.
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
        m0, x = float(m.body_mass[b]), float(args.extra_mass)
        p_pay = m.body_ipos[b] + np.array([0.0, 0.0, 0.07])
        com = (m0 * m.body_ipos[b] + x * p_pay) / (m0 + x)
        d0, d1 = m.body_ipos[b] - com, p_pay - com
        add = lambda mass, d: mass * np.array([d[1]**2 + d[2]**2, d[0]**2 + d[2]**2, d[0]**2 + d[1]**2])
        m.body_inertia[b] = m.body_inertia[b] + add(m0, d0) + add(x, d1)
        m.body_ipos[b] = com
        m.body_mass[b] = m0 + x
        print(f"payload: +{x:.2f} kg on the back (trunk {m0:.2f} -> {m0 + x:.2f} kg)")
    if args.step_height and not args.terrain:
        # Every box of the test terrain stands on the floor; its height is a whole
        # number of steps. Scale all of them so one step = --step-height.
        tops = [m.body_pos[m.geom_bodyid[g]][2] + m.geom_size[g][2]
                for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]
        step0 = min(tops)
        k = args.step_height / step0
        for g in range(m.ngeom):
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                m.body_pos[m.geom_bodyid[g]][2] *= k
                m.geom_size[g][2] *= k
        print(f"terrain steps rescaled: {step0 * 100:.0f} cm -> {args.step_height * 100:.0f} cm")
    m.dof_damping[6:] = cfg.Kd
    m.actuator_gainprm[:, 0] = cfg.Kp
    m.actuator_biasprm[:, 1] = -cfg.Kp
    m.opt.timestep = cfg.sim_dt
    n_sub = int(round(cfg.ctrl_dt / cfg.sim_dt))
    d = mujoco.MjData(m)
    d.qpos[:] = m.keyframe("home").qpos
    start = args.start if args.start is not None else ([0.6, -2.8] if args.scenario == "stairs_up" else [0.0, 0.0])
    d.qpos[:2] = start          # stairs_up: straight +x over the pyramid at (2.45, -2.8)
    default_pose = m.keyframe("home").qpos[7:].copy()
    mujoco.mj_forward(m, d)
    hs = sensor(m, d, d.qpos[:3], 0.0)
    d.qpos[2] += np.max(hs[..., 2])
    mujoco.mj_forward(m, d)

    policy = pn.policy_net(policy_file=f"policies/policy_{args.policy}")
    phase = gait.PHASES.copy()
    last_action = np.zeros(12)
    imu = m.site("imu").id
    cmd_fn = None
    if args.scenario == "random":
        cmd_fn = RandomCommand(rng, u_min, u_max)
    elif args.scenario == "nature":
        cmd_fn = NatureRouteCommand(rng, u_max, speed=tuple(args.speed))
    elif args.scenario == "route":
        tops = pyramid_tops(m)
        print(f"{len(tops)} pyramid tops in the terrain")
        cmd_fn = RouteCommand(rng, u_max, tops, max_angle=args.max_angle, speed=tuple(args.speed))
        if args.speed[1] > u_max[0] + 1e-6:
            print(f"note: --speed {args.speed[1]} m/s is above the policy's training range ({u_max[0]} m/s)")
    elif args.scenario in ("pyramids", "pyramids_square"):
        tops = pyramid_tops(m)
        print(f"{len(tops)} pyramid tops in the terrain")
        cmd_fn = WaypointCommand(rng, u_min, u_max, tops, square=args.scenario == "pyramids_square")

    ren = writer = cam = None
    if args.video:
        import imageio
        vw, vh = args.video_size
        m.vis.global_.offwidth, m.vis.global_.offheight = max(vw, m.vis.global_.offwidth), max(vh, m.vis.global_.offheight)
        ren = mujoco.Renderer(m, vh, vw)
        overlay = None if args.no_overlay else StatsOverlay(
            args.video_title or args.policy, vw, vh,
            extra=" · ".join(x for x in ("stress" if args.stress else "",
                                         "χωρίς σπρωξίματα" if args.stress and args.no_push else "",
                                         f"guard {args.guard}" if args.guard != "none" else "") if x))
        writer = imageio.get_writer(args.video, fps=25, quality=7, macro_block_size=8)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = m.body(consts.ROOT_BODY).id
        cam.distance, cam.elevation, cam.azimuth = 2.2, -20, 135

    log = {k: [] for k in ("t", "qpos", "vel", "cmd", "tilt", "ground")}
    cmd = np.array([args.vx, 0.0, 0.0])
    fell, k, t_vid = False, 0, 0.0
    guard_until, guard_n, guard_steps, n_ctrl = -1.0, 0, 0, 0
    cmd_base = cmd.copy()
    prev_action, t_push = None, 4.0
    while d.time < t_end:
        if k % n_sub == 0:
            R = d.site_xmat[imu].reshape(3, 3)
            yaw = np.arctan2(R[1, 0], R[0, 0])
            if cmd_fn is not None:
                cmd_base = cmd_fn(d.time, d.qpos[:3], yaw)
            cmd = np.array(cmd_base, dtype=float).copy()
            if args.guard != "none":
                # Safety supervisor: IMU only (gravity direction + gyro).
                tilt_now = float(np.rad2deg(np.arccos(np.clip(R[2, 2], -1, 1))))
                rate = float(np.linalg.norm(d.sensor("gyro").data[:2]))
                if (tilt_now > args.guard_tilt or rate > args.guard_rate) and d.time > 2.0:
                    if d.time >= guard_until:
                        guard_n += 1
                    guard_until = d.time + args.guard_hold
                if d.time < guard_until:
                    cmd = cmd * (0.0 if args.guard == "brake" else args.guard_scale)
                    guard_steps += 1
            n_ctrl += 1
            phase = np.fmod(phase + 2 * np.pi * gait_freq * cfg.ctrl_dt, 2 * np.pi)
            if args.stress:
                p_hm = d.qpos[:3].copy()
                p_hm[:2] += -0.1 * d.qvel[:2] + stress_xy
                z = sensor(m, d, p_hm, yaw)[..., 2].ravel()
                z = z + srng.uniform(-0.02, 0.02, z.shape)
            else:
                z = sensor(m, d, d.qpos[:3], yaw)[..., 2].ravel()
            obs = np.hstack([d.sensor("gyro").data, R.T @ np.array([0, 0, -1.0]), d.qpos[7:] - default_pose,
                             d.qvel[6:], np.cos(phase), np.sin(phase), args.hm_scale * (z - np.min(z)), gait_freq,
                             last_action, cmd]) if args.method != "baseline" else \
                np.hstack([d.sensor("gyro").data, R.T @ np.array([0, 0, -1.0]), d.qpos[7:] - default_pose,
                           d.qvel[6:], args.hm_scale * (z - np.min(z)), last_action, cmd])
            with torch.no_grad():
                last_action = policy(torch.tensor(obs, dtype=torch.float32).reshape(1, -1)).numpy().ravel()
            if args.stress:
                # 20 ms latency: the motors get the previous action
                applied = prev_action if prev_action is not None else last_action
                prev_action = last_action.copy()
                if d.time >= t_push and not args.no_push:
                    ang = srng.uniform(0, 2 * np.pi)
                    d.qvel[0:2] += 0.3 * np.array([np.cos(ang), np.sin(ang)])
                    if writer is not None and overlay is not None:
                        overlay.t_push = d.time
                    t_push = d.time + srng.uniform(3.0, 6.0)
            else:
                applied = last_action
            d.ctrl[:] = default_pose + cfg.action_scale * applied
            up = R[2, 2]
            tilt = float(np.rad2deg(np.arccos(np.clip(up, -1, 1))))
            log["t"].append(d.time); log["qpos"].append(d.qpos.copy()); log["vel"].append(d.qvel[:3].copy())
            log["cmd"].append(cmd.copy()); log["tilt"].append(tilt)
            log["ground"].append(ground_below(m, d, d.qpos[:2]))
            if writer is not None and overlay is not None:
                overlay.update(d.time, tilt, R.T @ d.qvel[:3], float(d.sensor("gyro").data[2]), cmd,
                               d.qpos[2] - log["ground"][-1], getattr(cmd_fn, "crossings", None),
                               guard=d.time < guard_until)
            if up < 0.5:
                fell = True
                print(f"FELL at t = {d.time:.1f} s")
                if writer is not None:
                    # hold the last picture 2 s, marked
                    ren.update_scene(d, camera=cam)
                    frame = ren.render()
                    if overlay is not None:
                        overlay.fell = True
                        frame = overlay.draw(frame, d.time)
                    for _ in range(50):
                        writer.append_data(frame)
                break
        mujoco.mj_step(m, d)
        k += 1
        if writer is not None and d.time >= t_vid:
            t_vid += 1 / 25
            ren.update_scene(d, camera=cam)
            frame = ren.render()
            writer.append_data(overlay.draw(frame, d.time) if overlay is not None else frame)
    if writer is not None:
        writer.close()

    tilt = np.array(log["tilt"]); g = np.array(log["ground"]); q = np.array(log["qpos"])
    # Distance over 1 s windows: the trunk sways +-1-2 cm at the gait frequency,
    # which a step-by-step sum would count as walking.
    k1 = max(1, int(round(1.0 / cfg.ctrl_dt)))
    dist = float(np.sum(np.linalg.norm(np.diff(q[::k1, :2], axis=0), axis=1))) if len(q) > k1 else 0.0
    print(f"\n{'FULL collision model' if args.full_collision else 'feet-only collision model (as in training)'}")
    print(f"policy {args.policy}  scenario {args.scenario}  {log['t'][-1]:.1f} s  walked {dist:.1f} m")
    print(f"  highest ground under the body: {g.max():.2f} m")
    print(f"  back tilt: mean {tilt.mean():.1f} deg, max {tilt.max():.1f} deg, "
          f"above 10 deg {100 * np.mean(tilt > 10):.1f} % of the time")
    print(f"  fell: {'YES' if fell else 'no'}")
    if args.guard != "none":
        print(f"  guard ({args.guard}): {guard_n} triggers, active {100 * guard_steps / max(n_ctrl, 1):.1f} % of the time")
    clr = q[:, 2] - g
    print(f"  trunk above the ground under it: mean {clr.mean():.2f} m, lowest {clr.min():.2f} m "
          f"(standing ~0.27 m), below 0.20 m {100 * np.mean(clr < 0.20):.0f} % of the time")
    if isinstance(cmd_fn, NatureRouteCommand):
        print(f"  route: {cmd_fn.crossings} legs finished (checkpoints reached)")
    if isinstance(cmd_fn, RouteCommand):
        a = np.abs(cmd_fn.angles) if cmd_fn.angles else np.zeros(1)
        print(f"  route: {cmd_fn.crossings} legs finished, approach angle to the steps "
              f"mean {a.mean():.0f} deg, max {a.max():.0f} deg")
    cmd_arr = np.array(log["cmd"])
    if len(q) > k1:
        net = np.linalg.norm(q[k1:, :2] - q[:-k1, :2], axis=1) / (k1 * cfg.ctrl_dt)
        asked = np.abs(cmd_arr[:-k1, 0]) > 0.1
        if asked.any():
            print(f"  asked to walk: mean command {np.abs(cmd_arr[:-k1, 0])[asked].mean():.2f} m/s, "
                  f"real speed {net[asked].mean():.2f} m/s, stuck (< 0.05 m/s) {100 * np.mean(net[asked] < 0.05):.0f} %")
            # Where does it get stuck? On which level of the pyramid (step 1, 2, ... top).
            stuck = asked & (net < 0.05)
            if stuck.any():
                bx = terrain_boxes(m)
                step = bx[:, 4].min() if len(bx) else 0.1          # one step = the lowest box
                n_top = int(round(bx[:, 4].max() / step)) if len(bx) else 0
                lev = np.clip(np.round(g[:-k1][stuck] / step).astype(int), 0, n_top)
                names = ["floor"] + [f"step {i}" for i in range(1, n_top)] + ["top"]
                parts = [f"{names[i]} {100 * np.mean(lev == i):.0f} %" for i in range(n_top + 1) if np.any(lev == i)]
                print(f"  where stuck (level under the body): {', '.join(parts)}")
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        np.savez_compressed(args.out, t=np.array(log["t"]), qpos=q, vel=np.array(log["vel"]),
                            cmd=np.array(log["cmd"]), tilt=tilt, ground=g,
                            boxes=terrain_boxes(m), dt=cfg.ctrl_dt,
                            terrain_xml=str(consts.TEST_STAIRS_XML), policy=args.policy,
                            full_collision=args.full_collision)
        print("saved", args.out)


if __name__ == "__main__":
    main()
