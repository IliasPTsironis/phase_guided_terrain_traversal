"""Safety layer of deploy_real.py (28/12/2026).

Pure Python + numpy: no Unitree SDK and no torch, so that
deploy/test_safety.py can check every rule without the robot. All thresholds
come from deploy/lab.yaml.

Levels: OK -> SLOW (command smoothly to 0, recovers) -> SIT (latched, the
sitting routine of button A). The worst active cause decides.
"""
import json
import os
import threading
import time

import numpy as np
import yaml

OK, SLOW, SIT = 0, 1, 2
LEVEL_NAME = {OK: "ok", SLOW: "slow", SIT: "sit"}

# PD-target ranges that MuJoCo enforced during training (ctrlrange in
# go2/xmls/go2_mjx_feetonly.xml), per leg: hip abduction, thigh, calf. The
# simulator clips every target to these; the real robot does not, so a target
# outside them is something the policy never caused in training.
CTRL_LOW = np.tile([-0.9472, -1.4, -2.6227], 4)
CTRL_HIGH = np.tile([0.9472, 2.5, -0.84776], 4)

# Bit of each cause in the black box ("reasons" column).
CAUSES = ["lowstate", "heightmap", "heightmap_bad", "odom", "loop", "obs_nan", "action",
          "deadman", "tilt", "battery", "motor_temp", "feet", "geofence"]
CAUSE_BIT = {c: 1 << i for i, c in enumerate(CAUSES)}


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def stage_limits(cfg, stage, max_speed=None, max_yaw=None, cmd_rate=None):
    """Command limits of a test stage; explicit values override the stage."""
    if stage not in cfg["stages"]:
        raise SystemExit(f"unknown --stage {stage}; choose from {list(cfg['stages'])}")
    s = dict(cfg["stages"][stage])
    if max_speed is not None:
        s["max_speed"] = max_speed
    if max_yaw is not None:
        s["max_yaw"] = max_yaw
    if cmd_rate is not None:
        s["cmd_rate"] = cmd_rate
    return s


def tilt_deg_from_gravity(g):
    """Back tilt from the gravity vector in the body frame (as in deploy_real)."""
    return float(np.degrees(np.arccos(np.clip(-g[2], -1.0, 1.0))))


def clean_heightmap(z, max_nan_fraction):
    """NaN cells (unseen by the LiDAR) are filled with the median of the map.
    Returns (map or None if too many NaN, number of NaN cells)."""
    z = np.asarray(z, dtype=np.float64)
    bad = ~np.isfinite(z)
    n = int(bad.sum())
    if n == 0:
        return z, 0
    if n > max_nan_fraction * z.size:
        return None, n
    z = z.copy()
    z[bad] = np.median(z[~bad])
    return z, n


class SafetyMonitor:
    """Keeps the time of the last message of each sensor and decides, at every
    policy step, OK / SLOW / SIT with the list of causes."""

    def __init__(self, cfg, clock=time.monotonic):
        self.cfg, self.clock = cfg, clock
        t = clock()
        self.last = {"lowstate": None, "heightmap": None, "odom": None}
        self.sat = False                    # latched SIT
        self.sit_causes = []
        self.level, self.causes = OK, []
        self._printed = set()
        self._deadman_released_at = None
        self._last_policy_t = None
        self._late_steps = 0
        self._foot_unloaded_since = [None] * 4
        self.foot_events = 0                # stance feet found unloaded (monitor mode too)
        self._feet_slow_until = -1.0
        self._foot_counted = [False] * 4
        self.heightmap_rejected = 0
        self.clipped_targets = 0
        self._t0 = t
        self.fence_center = None            # set at arming (start position)

    # ---- sensor time stamps ----
    def stamp(self, name):
        self.last[name] = self.clock()

    def age(self, name):
        t = self.last[name]
        return float("inf") if t is None else self.clock() - t

    def _say(self, key, msg):
        if key not in self._printed:
            print(msg, flush=True)
            self._printed.add(key)

    # ---- checks at 200 Hz (motor thread) ----
    def check_lowstate(self):
        """Called every 5 ms once the policy is armed. True -> sit now."""
        if self.age("lowstate") > self.cfg["timeouts"]["lowstate_sit"]:
            self._latch(["lowstate"])
            return True
        return False

    def _latch(self, causes):
        if not self.sat:
            self.sat = True
            self.sit_causes = list(causes)
            print(f"SAFETY: SIT ({', '.join(causes)})", flush=True)

    # ---- before arming (button B) ----
    def ready_to_arm(self, tilt_deg, deadman_held, soc, motor_temps):
        c, problems = self.cfg, []
        if self.age("lowstate") > c["timeouts"]["lowstate_sit"]:
            problems.append("no fresh LowState")
        if self.age("heightmap") > c["timeouts"]["heightmap_slow"]:
            problems.append(f"no fresh heightmap (last {self.age('heightmap'):.2f} s ago)")
        if c["geofence"]["enabled"] and self.age("odom") > c["timeouts"]["odom_slow"]:
            problems.append("geofence on but no fresh odometry")
        if tilt_deg > c["tilt"]["arm_max_deg"]:
            problems.append(f"not standing level ({tilt_deg:.1f} deg)")
        if c["deadman"]["enabled"] and not deadman_held:
            problems.append(f"hold the dead-man button {c['deadman']['button']} while pressing B")
        if soc is not None and soc < c["battery"]["arm_min"]:
            problems.append(f"battery {soc:.0f} % < {c['battery']['arm_min']} %")
        if motor_temps is not None and np.max(motor_temps) >= c["motors"]["slow"]:
            problems.append(f"motor temperature {np.max(motor_temps):.0f} C")
        return problems

    # ---- checks at 50 Hz (each policy step) ----
    def evaluate(self, *, tilt_deg, deadman_held, soc, motor_temps, foot_force, phase,
                 obs_finite, action):
        """Returns (level, causes). Also latches SIT."""
        c, now = self.cfg, self.clock()
        slow, sit = [], []

        # sensors
        if self.age("lowstate") > c["timeouts"]["lowstate_sit"]:
            sit.append("lowstate")
        hm = self.age("heightmap")
        if hm > c["timeouts"]["heightmap_sit"]:
            sit.append("heightmap")
        elif hm > c["timeouts"]["heightmap_slow"]:
            slow.append("heightmap")
        if c["geofence"]["enabled"]:
            od = self.age("odom")
            if od > c["timeouts"]["odom_sit"]:
                sit.append("odom")
            elif od > c["timeouts"]["odom_slow"]:
                slow.append("odom")

        # loop timing: late policy steps in a row
        if self._last_policy_t is not None and now - self._last_policy_t > c["loop"]["max_period"]:
            self._late_steps += 1
        else:
            self._late_steps = 0
        self._last_policy_t = now
        if self._late_steps >= c["loop"]["max_late_steps"]:
            sit.append("loop")

        # numbers going into / out of the network
        if not obs_finite:
            sit.append("obs_nan")
        if action is not None and (not np.all(np.isfinite(action))
                                   or np.max(np.abs(action)) > c["action"]["max_abs"]):
            sit.append("action")

        # dead-man button
        if c["deadman"]["enabled"]:
            if deadman_held:
                self._deadman_released_at = None
            else:
                if self._deadman_released_at is None:
                    self._deadman_released_at = now
                    print("SAFETY: dead-man button released -> slowing down", flush=True)
                if now - self._deadman_released_at > c["deadman"]["grace"]:
                    sit.append("deadman")
                else:
                    slow.append("deadman")

        # tilt
        if tilt_deg > c["tilt"]["sit_deg"]:
            sit.append("tilt")

        # battery
        if soc is not None:
            if soc < c["battery"]["sit"]:
                sit.append("battery")
            elif soc < c["battery"]["warn"]:
                self._say("battery_warn", f"SAFETY: battery {soc:.0f} % - finish the test soon")

        # motor temperatures
        if motor_temps is not None:
            tmax = float(np.max(motor_temps))
            if tmax >= c["motors"]["sit"]:
                sit.append("motor_temp")
            elif tmax >= c["motors"]["slow"]:
                slow.append("motor_temp")

        # foot contacts: a foot in the middle of its stance phase that carries
        # no load for `window` seconds (slipped, or stepped into a hole)
        fc = c["feet"]
        if fc["mode"] != "off" and foot_force is not None and phase is not None:
            unloaded_now = False
            for i in range(4):
                x = phase[i] / np.pi                 # 0..1 stance, 1..2 swing
                mid_stance = fc["stance_margin"] < x < 1.0 - fc["stance_margin"]
                if mid_stance and foot_force[i] < fc["min_force"]:
                    if self._foot_unloaded_since[i] is None:
                        self._foot_unloaded_since[i] = now
                    if now - self._foot_unloaded_since[i] >= fc["window"] - 1e-9:
                        unloaded_now = True
                        if not self._foot_counted[i]:      # one event per stance phase
                            self.foot_events += 1
                            self._foot_counted[i] = True
                else:
                    self._foot_unloaded_since[i] = None
                    if not mid_stance:
                        self._foot_counted[i] = False
            if unloaded_now:
                self._feet_slow_until = now + fc["hold"]
            if fc["mode"] == "slow" and now < self._feet_slow_until:
                slow.append("feet")           # held for `hold` s, so it does not flicker

        if sit:
            self._latch(sit)
        if self.sat:
            self.level, self.causes = SIT, self.sit_causes + [x for x in sit if x not in self.sit_causes]
        elif slow:
            self.level, self.causes = SLOW, slow
        else:
            self.level, self.causes = OK, []
        return self.level, self.causes

    def clip_targets(self, q):
        if not self.cfg["action"]["clip_to_ctrlrange"]:
            return q
        qc = np.clip(q, CTRL_LOW, CTRL_HIGH)
        self.clipped_targets += int(np.sum(qc != q))
        return qc

    # ---- geofence ----
    def set_fence_center(self, xy):
        self.fence_center = np.array(xy[:2], dtype=float)

    def fence_filter(self, cmd, xy, yaw):
        """Body-frame command (vx, vy, wz) near the fence edge: the part of the
        velocity that points out of the fence is removed. Returns
        (cmd, level, cause)."""
        g = self.cfg["geofence"]
        if not g["enabled"] or self.fence_center is None or xy is None:
            return cmd, OK, None
        p = np.asarray(xy[:2]) - self.fence_center
        half = np.array([g["half_x"], g["half_y"]])
        outside = np.abs(p) - half                       # > 0: beyond the edge
        if np.any(outside > g["sit_beyond"]):
            self._latch(["geofence"])
            return np.zeros(3), SIT, "geofence"
        c, s = np.cos(yaw), np.sin(yaw)
        v = np.array([c * cmd[0] - s * cmd[1], s * cmd[0] + c * cmd[1]])   # world frame
        near = np.abs(p) > half - g["margin"]
        for k in range(2):
            if near[k] and np.sign(v[k]) == np.sign(p[k]):
                v[k] = 0.0                               # no motion towards that edge
        out = np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1], cmd[2]])
        # Outside the edge (but not yet sit_beyond) the robot is NOT slowed:
        # the outward part is already removed, so it can only walk back in.
        active = (not np.allclose(out[:2], np.asarray(cmd)[:2])) or bool(np.any(outside > 0))
        return out, OK, ("geofence" if active else None)


class BlackBox:
    """Black box of a real run: one row per policy step, written in chunks of
    `chunk` seconds to logs_real/<date_time>/chunk_XXXX.npz, so that a crash
    loses at most one chunk. add() is called from the motor thread, flush()
    from the main thread."""

    def __init__(self, cfg, meta, root="."):
        b = cfg["blackbox"]
        self.enabled = b["enabled"]
        self.rows, self.lock, self.n_chunk = [], threading.Lock(), 0
        if not self.enabled:
            self.dir = None
            return
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.dir = os.path.join(root, b["folder"], stamp)
        os.makedirs(self.dir, exist_ok=True)
        with open(os.path.join(self.dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=1, default=str)
        with open(os.path.join(self.dir, "lab.yaml"), "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
        print(f"black box: {self.dir}", flush=True)

    def add(self, **row):
        if self.enabled:
            with self.lock:
                self.rows.append(row)

    def flush(self):
        if not self.enabled:
            return None
        with self.lock:
            rows, self.rows = self.rows, []
        if not rows:
            return None
        out = {k: np.array([r[k] for r in rows]) for k in rows[0]}
        path = os.path.join(self.dir, f"chunk_{self.n_chunk:04d}.npz")
        np.savez_compressed(path, **out)
        self.n_chunk += 1
        return path


def load_blackbox(folder):
    """All chunks of one run as one dict of arrays (for analysis / replay)."""
    files = sorted(f for f in os.listdir(folder) if f.startswith("chunk_") and f.endswith(".npz"))
    parts = [dict(np.load(os.path.join(folder, f))) for f in files]
    if not parts:
        return {}
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def decode_causes(bits):
    return [c for c in CAUSES if int(bits) & CAUSE_BIT[c]]
