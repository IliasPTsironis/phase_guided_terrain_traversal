"""Demo + sim-to-sim test of deploy_real.py (28/12/2026).

The real deploy_real.py (stand-up routines, button logic, policy step, safety
layer, black box) drives a MuJoCo GO2 instead of the robot. A fake Unitree
SDK carries the messages both ways:

    MuJoCo  --LowState (joints, IMU, feet, remote)-->  deploy_real.Custom
    MuJoCo  --heightmap 11x9 at 10 Hz------------->    (its own _set_heightmap)
    MuJoCo  <--LowCmd (q, kp, kd per motor)--------    LowCmdWrite at 200 Hz

Joint order, IMU frame and PD gains go through exactly the code the robot
runs, so a wrong leg order or sign shows up here as a robot that cannot walk.
A scripted operator presses the buttons and moves the stick; on the timeline
some faults are caused on purpose and the video shows what the safety layer
decides.

    MUJOCO_GL=egl python -m deploy.sim2sim_demo --video demo.mp4
    python -m deploy.sim2sim_demo --no-video                  # just the test
"""
import argparse
import os
import pickle
import struct
import sys
import types
from types import SimpleNamespace as NS

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import mujoco                                   # noqa: E402
import numpy as np                              # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--method", default="robust")
ap.add_argument("--level", default="nature10")
ap.add_argument("--run", type=int, default=0)
ap.add_argument("--stage", default="3_normal")
ap.add_argument("--terrain", default="terrains/nature10.npy")
ap.add_argument("--terrain-env", type=int, default=3)
ap.add_argument("--gains", choices=["train", "deploy"], default="train",
                help="PD gains of the simulated motors while the policy walks: 'train' = the "
                     "simulator's 40 / 0.5 the policy was trained with, 'deploy' = the 60 / 3 "
                     "deploy_real.py sends to the real motors (other motor dynamics)")
ap.add_argument("--time", type=float, default=34.0)
ap.add_argument("--video", default="demo_safety.mp4")
ap.add_argument("--no-video", action="store_true")
ap.add_argument("--video-size", type=int, nargs=2, default=[1280, 720])
ap.add_argument("--out-dir", default="demo_safety", help="black box of the demo goes here")
args = ap.parse_args()

# ------------------------------------------------------------- fake Unitree SDK
lowcmd_out = {}


class _Pub:
    def __init__(self, *a, **k): pass
    def Init(self): pass
    def Write(self, cmd):
        lowcmd_out["q"] = np.array([m.q for m in cmd.motor_cmd[:12]], float)
        lowcmd_out["kp"] = np.array([m.kp for m in cmd.motor_cmd[:12]], float)
        lowcmd_out["kd"] = np.array([m.kd for m in cmd.motor_cmd[:12]], float)


class _Sub:
    def __init__(self, *a, **k): pass
    def Init(self, *a, **k): pass


def _mod(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m


for name in ["unitree_sdk2py", "unitree_sdk2py.core", "unitree_sdk2py.idl", "unitree_sdk2py.idl.unitree_go",
             "unitree_sdk2py.idl.unitree_go.msg", "unitree_sdk2py.idl.nav_msgs", "unitree_sdk2py.idl.nav_msgs.msg",
             "unitree_sdk2py.idl.sensor_msgs", "unitree_sdk2py.idl.sensor_msgs.msg", "unitree_sdk2py.utils",
             "unitree_sdk2py.comm", "unitree_sdk2py.comm.motion_switcher", "unitree_sdk2py.go2",
             "unitree_sdk2py.go2.sport"]:
    _mod(name)
_mod("unitree_sdk2py.core.channel", ChannelPublisher=_Pub, ChannelSubscriber=_Sub,
     ChannelFactoryInitialize=lambda *a, **k: None)
_mod("unitree_sdk2py.idl.default", unitree_go_msg_dds__LowState_=lambda: None,
     unitree_go_msg_dds__LowCmd_=lambda: NS(head=[0, 0], level_flag=0, gpio=0, crc=0, motor_cmd=[
         NS(mode=0, q=0.0, kp=0.0, dq=0.0, kd=0.0, tau=0.0) for _ in range(20)]))
_mod("unitree_sdk2py.idl.unitree_go.msg.dds_", LowCmd_=object, LowState_=object)
_mod("unitree_sdk2py.idl.nav_msgs.msg.dds_", Odometry_=object)
_mod("unitree_sdk2py.idl.sensor_msgs.msg.dds_", PointCloud2_=object)
_mod("unitree_sdk2py.utils.crc", CRC=lambda: NS(Crc=lambda cmd: 0))
_mod("unitree_sdk2py.utils.thread", RecurrentThread=object)
_mod("unitree_sdk2py.comm.motion_switcher.motion_switcher_client", MotionSwitcherClient=object)
_mod("unitree_sdk2py.go2.sport.sport_client", SportClient=object)

policy_file = f"policies/policy_go2_{args.method}_{args.level}_run{args.run}"
try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False
    _mod("torch")
    _mod("deploy.policy_net", policy_net=lambda policy_file=None: None)


class NumpyPolicy:
    """Same network as deploy/policy_net.py (SiLU, tanh of the mean half), in
    numpy, for computers without torch. Reads the policy pickle without brax."""

    def __init__(self, path):
        class _Any:
            def __init__(self, *a, **k): pass
            def __setstate__(self, st): self.__dict__.update(st)

        class _U(pickle.Unpickler):
            def find_class(self, mod, name):
                try:
                    return super().find_class(mod, name)
                except Exception:
                    return type(name, (_Any,), {})
        p = _U(open(path, "rb")).load()
        self.mean = np.asarray(p[0].mean["state"]); self.std = np.asarray(p[0].std["state"])
        params = p[1]["params"] if len(p) == 3 else p[1].policy["params"]
        self.W = [np.asarray(params[k]["kernel"]) for k in params]
        self.b = [np.asarray(params[k]["bias"]) for k in params]

    def __call__(self, obs):
        x = (np.asarray(obs, np.float32) - self.mean) / self.std
        for W, b in zip(self.W[:-1], self.b[:-1]):
            x = x @ W + b
            x = x / (1 + np.exp(-x))                       # SiLU
        x = x @ self.W[-1] + self.b[-1]
        return np.tanh(x[: x.shape[-1] // 2])


sys.argv = ["deploy_real.py", "--method", args.method, "--level", args.level, "--run", str(args.run),
            "--stage", args.stage]
import deploy.deploy_real as dr                 # noqa: E402
import deploy.safety as sf                      # noqa: E402
import robots                                   # noqa: E402
import robots.base as robot_base                # noqa: E402
from deploy.cpu_heightmap.heightmap import create_sensor_matrix  # noqa: E402

# ------------------------------------------------------------- MuJoCo GO2
consts = robots.get_robot_config("go2")
xml = consts.TEST_STAIRS_XML
txt = xml.read_text().replace("go2_mjx_feetonly.xml", consts.full_collisions_robot_xml().name)
xml = xml.parent / "_terrain_test_fullcol.xml"          # same file record_go2.py --full-collision writes
if not xml.exists() or xml.read_text() != txt:
    xml.write_text(txt)
m = mujoco.MjModel.from_xml_path(xml.as_posix(), assets=robot_base.get_assets(consts))


def load_terrain(m, path, env):
    """As record_go2.load_terrain: the boxes of one terrain into the box geoms."""
    rows = np.load(path)[env]
    rows = rows[rows[:, 2] < 50]
    box_geoms = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]
    for i, g in enumerate(box_geoms):
        b = m.geom_bodyid[g]
        if i < len(rows):
            m.body_pos[b], m.body_quat[b], m.geom_size[g] = rows[i, :3], rows[i, 3:7], rows[i, 7:]
        else:
            m.body_pos[b], m.body_quat[b], m.geom_size[g] = [200.0 + i, 200.0, -5.0], [1, 0, 0, 0], [0.05] * 3
        m.geom_rbound[g] = float(np.linalg.norm(m.geom_size[g]))
        m.geom_aabb[g] = np.r_[0.0, 0.0, 0.0, m.geom_size[g]]
        if m.body_bvhnum[b] == 1:
            m.bvh_aabb[m.body_bvhadr[b]] = np.r_[m.geom_pos[g], m.geom_size[g]]


if args.terrain:
    load_terrain(m, args.terrain, args.terrain_env)
m.opt.timestep = dr.pd_dt                                # 5 ms: one physics step per LowCmd
m.dof_damping[6:] = 0.0                                  # the damping comes from kd of the LowCmd
d = mujoco.MjData(m)

# Actuator i = Unitree motor i (FR, FL, RR, RL) -> its joint's address in qpos / qvel.
# deploy_real reorders LowState itself (its `reorder`): here nothing is reordered.
qadr = np.array([m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in range(12)])
vadr = np.array([m.jnt_dofadr[m.actuator_trnid[i, 0]] for i in range(12)])
foot_geom = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n): k for k, n in enumerate(["FR", "FL", "RR", "RL"])}
SIT_POSE = np.array([0.0, 1.36, -2.65, 0.0, 1.36, -2.65, -0.2, 1.36, -2.65, 0.2, 1.36, -2.65])


def ground_z(xy):
    gid = np.zeros(1, np.int32)
    dist = mujoco.mj_ray(m, d, np.array([xy[0], xy[1], 2.0]), np.array([0.0, 0.0, -1.0]),
                         np.array([1, 0, 0, 0, 0, 0], np.uint8), 1, -1, gid)
    return 2.0 - dist if dist >= 0 else 0.0


# start lying on the ground in the pose of deploy_real's first routine
d.qpos[:7] = [0.0, 0.0, 0.0, 1, 0, 0, 0]
d.qpos[qadr] = SIT_POSE
mujoco.mj_forward(m, d)
d.qpos[2] = ground_z(d.qpos[:2]) + 0.12
mujoco.mj_forward(m, d)


def heightmap():
    R = d.site("imu").xmat.reshape(3, 3)
    yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    hs = create_sensor_matrix(m, d, d.qpos[:3], yaw, dist_x=consts.dist_x, dist_y=consts.dist_y,
                              num_heightscans=consts.num_heightscans, num_widthscans=consts.num_widthscans)
    return np.asarray(hs)[..., 2]


def foot_forces():
    f = np.zeros(4)
    c6 = np.zeros(6)
    for i in range(d.ncon):
        con = d.contact[i]
        k = foot_geom.get(con.geom1, foot_geom.get(con.geom2))
        if k is not None:
            mujoco.mj_contactForce(m, d, i, c6)
            f[k] += abs(c6[0])
    return f


def remote_bytes(buttons, ly=0.0, rx=0.0):
    keys = 0
    for b in buttons:
        keys |= 1 << getattr(dr.KeyMap, b)
    data = bytearray(40)
    data[2:4] = struct.pack("H", keys)
    data[8:12] = struct.pack("f", rx)
    data[20:24] = struct.pack("f", ly)
    return bytes(data)


# ------------------------------------------------------------- scripted operator
T_ARM = 9.0
EVENTS = [  # (start, end, caption) - what is shown at the bottom of the video
    (0.0, 7.5, "Σήκωμα: οι ρουτίνες του deploy_real.py (ξαπλωμένο → όρθιο)"),
    (7.6, 9.0, "Β χωρίς το L2 πατημένο → ΑΡΝΗΣΗ (έλεγχος πριν την ενεργοποίηση)"),
    (9.0, 14.0, "L2 + Β → ενεργή πολιτική · στάδιο {stage}: έως {vmax} m/s"),
    (14.0, 17.5, "Βλάβη: ο χάρτης LiDAR σταματά για 0,7 s → SLOW, μετά συνεχίζει"),
    (17.5, 20.0, "Κανονικό περπάτημα"),
    (20.0, 23.5, "Ο χειριστής αφήνει το L2 για 0,6 s → SLOW, το ξαναπατά → συνεχίζει"),
    (23.5, 27.0, "Κανονικό περπάτημα"),
    (27.0, 99.0, "Ο χειριστής αφήνει το L2 → SLOW, μετά από 1 s → SIT (κάθεται)"),
]


def operator(t, yaw, xy):
    """Buttons and sticks of the remote at time t (a person with the remote)."""
    buttons = {"L2"}
    if 7.6 <= t < 7.7:
        buttons = {"B"}                                  # B without the dead-man: refused
    if T_ARM <= t < T_ARM + 0.1:
        buttons = {"L2", "B"}
    if 20.0 <= t < 20.6 or t >= 27.0:
        buttons = set()                                  # dead-man released
    ly = 1.0 if t >= T_ARM + 1.0 else 0.0                # full stick forward (-> stage limit)
    # straight on; beyond 1.8 m from the start, turn back towards it (stays on the terrain)
    wz = 0.0
    if np.linalg.norm(xy) > 1.8:
        err = (np.arctan2(-xy[1], -xy[0]) - yaw + np.pi) % (2 * np.pi) - np.pi
        wz = float(np.clip(1.5 * err, -0.5, 0.5))
    rx = -wz / dr.cmd_scale[2]                           # deploy_real: cmd[2] = 0.8 * rx * -1
    return buttons, ly, rx


def heightmap_blocked(t):
    return 14.0 <= t < 14.7


# ------------------------------------------------------------- deploy_real
cfg = dr.CFG
cfg["blackbox"]["folder"] = args.out_dir
dr.CFG = cfg
c = dr.Custom()
c.lowcmd_publisher = _Pub()
c.clock = lambda: d.time
if not HAVE_TORCH:
    if not os.path.exists(policy_file):
        raise SystemExit(f"no {policy_file}")
    net = NumpyPolicy(policy_file)
    c._infer = lambda obs: net(obs)
print(f"policy {policy_file} ({'torch, as on the robot' if HAVE_TORCH else 'numpy copy of policy_net'}), "
      f"stage {args.stage}, simulated motor gains while walking: {args.gains}")

# ------------------------------------------------------------- video overlay
ren = writer = cam = None
if not args.no_video:
    import imageio
    from PIL import Image, ImageDraw, ImageFont
    import matplotlib
    vw, vh = args.video_size
    m.vis.global_.offwidth, m.vis.global_.offheight = max(vw, m.vis.global_.offwidth), max(vh, m.vis.global_.offheight)
    ren = mujoco.Renderer(m, vh, vw)
    writer = imageio.get_writer(args.video, fps=25, quality=7, macro_block_size=8)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = m.body("base").id
    cam.distance, cam.elevation, cam.azimuth = 2.0, -22, 135
    fdir = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
    sc = vh / 720
    F = ImageFont.truetype(os.path.join(fdir, "DejaVuSans.ttf"), int(18 * sc))
    FB = ImageFont.truetype(os.path.join(fdir, "DejaVuSans-Bold.ttf"), int(22 * sc))
    FS = ImageFont.truetype(os.path.join(fdir, "DejaVuSans.ttf"), int(15 * sc))
    LEVEL_COL = {sf.OK: (90, 200, 120), sf.SLOW: (240, 180, 60), sf.SIT: (235, 80, 70)}
    CAUSE_GR = {"heightmap": "χάρτης LiDAR αργεί", "deadman": "L2 ελεύθερο", "lowstate": "LowState χάθηκε",
                "tilt": "κλίση", "battery": "μπαταρία", "motor_temp": "θερμοκρασία", "loop": "βρόχος αργεί",
                "obs_nan": "NaN", "action": "ενέργεια", "feet": "πέλμα", "geofence": "φράχτης", "odom": "οδομετρία"}

    def draw(frame, t, buttons, tilt, v_body):
        img = Image.fromarray(frame)
        ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
        g = ImageDraw.Draw(ov)
        s = sc
        x0, y0, w, h = int(16 * s), int(16 * s), int(500 * s), int(330 * s)
        g.rounded_rectangle([x0, y0, x0 + w, y0 + h], radius=int(10 * s), fill=(20, 20, 24, 200))
        g.text((x0 + 14 * s, y0 + 10 * s), "deploy_real.py σε MuJoCo", font=FB, fill=(255, 255, 255))
        g.text((x0 + 14 * s, y0 + 40 * s), f"policy {args.method}_{args.level} · ψεύτικο Unitree SDK",
               font=FS, fill=(180, 180, 180))
        if not c.policy_armed:
            state, col = ("ΚΑΘΕΤΑΙ" if c.emergency else "ΣΗΚΩΜΑ / ΑΝΑΜΟΝΗ ΓΙΑ Β"), (170, 170, 170)
            if c.emergency:
                col = LEVEL_COL[sf.SIT]
        else:
            lvl = sf.SIT if c.emergency else c.level
            state, col = {sf.OK: "OK", sf.SLOW: "SLOW", sf.SIT: "SIT"}[lvl], LEVEL_COL[lvl]
        causes = sorted(set(c.monitor.sit_causes if c.emergency and c.monitor.sit_causes else c.causes))
        rows = [("Χρόνος", f"{t:5.1f} s", None),
                ("Στάδιο", f"{dr.STAGE} (≤ {dr.LIMITS['max_speed']:.2f} m/s)", None),
                ("Ασφάλεια", state, col),
                ("Αιτία", ", ".join(CAUSE_GR.get(x, x) for x in causes) or "-", col if causes else None),
                ("L2 (νεκρός άνθρωπος)", "πατημένο" if "L2" in buttons else "ΕΛΕΥΘΕΡΟ",
                 None if "L2" in buttons else LEVEL_COL[sf.SLOW]),
                ("Εντολή vx / ωz", "-" if c.emergency else f"{c.cmd[0]:+.2f} m/s  {c.cmd[2]:+.2f} rad/s", None),
                ("Ταχύτητα κορμού", f"{v_body[0]:+.2f} m/s", None),
                ("Κλίση πλάτης", f"{tilt:4.1f}°", (235, 80, 70) if tilt > 10 else None),
                ("Ηλικία χάρτη LiDAR", f"{min(c.monitor.age('heightmap'), 9.9):.2f} s",
                 LEVEL_COL[sf.SLOW] if c.monitor.age("heightmap") > 0.3 else None)]
        y = y0 + 72 * s
        for k, val, vcol in rows:
            g.text((x0 + 14 * s, y), k, font=F, fill=(200, 200, 200))
            g.text((x0 + 250 * s, y), val, font=F, fill=vcol or (255, 255, 255))
            y += 27 * s
        cap = next((e[2] for e in EVENTS if e[0] <= t < e[1]), "")
        cap = cap.format(stage=dr.STAGE, vmax=f"{dr.LIMITS['max_speed']:.2f}".replace(".", ","))
        if cap:
            bw = g.textlength(cap, font=FB) + 30 * s
            bx, by = (vw - bw) / 2, vh - 70 * s
            g.rounded_rectangle([bx, by, bx + bw, by + 44 * s], radius=int(10 * s), fill=(20, 20, 24, 210))
            g.text((bx + 15 * s, by + 9 * s), cap, font=FB, fill=(255, 255, 255))
        return np.asarray(Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB"))

# ------------------------------------------------------------- run
t_hm, t_vid = -1.0, 0.0
log = {"t": [], "tilt": [], "z": [], "vx": [], "level": []}
fell = False
_out = sys.stdout
while d.time < args.time:
    t = d.time
    R = d.site("imu").xmat.reshape(3, 3)
    yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    buttons, ly, rx = operator(t, yaw, d.qpos[:2])
    ls = NS(imu_state=NS(quaternion=list(d.sensor("orientation").data), gyroscope=list(d.sensor("gyro").data)),
            motor_state=[NS(q=float(d.qpos[qadr[i % 12]]), dq=float(d.qvel[vadr[i % 12]]), temperature=40)
                         for i in range(20)],
            wireless_remote=remote_bytes(buttons, ly=ly, rx=rx), bms_state=NS(soc=80), foot_force=list(foot_forces()))
    c.LowStateMessageHandler(ls)
    if t - t_hm >= 0.1 - 1e-9 and not heightmap_blocked(t):
        c._set_heightmap(heightmap())
        t_hm = t
    c.LowCmdWrite()
    if "q" in lowcmd_out:
        kp, kd = lowcmd_out["kp"], lowcmd_out["kd"]
        if args.gains == "train" and c.policy_armed and not c.emergency:
            # The simulator's motors of training (robots/base.py): Kp 40, and a damping of
            # 1.0 = dof_damping Kd 0.5 + the 0.5 of the actuator's biasprm in the XML.
            kp, kd = np.full(12, 40.0), np.full(12, 1.0)
        m.actuator_gainprm[:12, 0] = kp
        m.actuator_biasprm[:12, 1] = -kp
        m.actuator_biasprm[:12, 2] = -kd
        d.ctrl[:12] = lowcmd_out["q"]
    mujoco.mj_step(m, d)
    tilt = float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))
    v_body = R.T @ d.qvel[:3]
    if c.policy_armed and not c.emergency and R[2, 2] < 0.5:
        fell = True
    if len(log["t"]) == 0 or t - log["t"][-1] >= 0.02 - 1e-9:
        log["t"].append(t); log["tilt"].append(tilt); log["z"].append(d.qpos[2] - ground_z(d.qpos[:2]))
        log["vx"].append(v_body[0]); log["level"].append(2 if c.emergency else c.level)
    if writer is not None and t >= t_vid:
        t_vid += 1 / 25
        ren.update_scene(d, camera=cam)
        writer.append_data(draw(ren.render(), t, buttons, tilt, v_body))
if writer is not None:
    writer.close()
c.blackbox.flush()

# ------------------------------------------------------------- what happened
T = np.array(log["t"]); tilt = np.array(log["tilt"]); z = np.array(log["z"]); vx = np.array(log["vx"])
lvl = np.array(log["level"])
walk = (T > T_ARM + 3) & (T < 14.0)                    # 12-14 s, before the first fault
print(f"\nstood up: trunk {np.median(z[(T > 8) & (T < 9)]):.2f} m above the ground before B (standing ~0.27)")
print(f"B without L2 at 7.6 s refused: {'yes' if c._t_armed is None or c._t_armed > 8.0 else 'NO'}; "
      f"armed with L2 + B at t = {c._t_armed if c._t_armed is not None else float('nan'):.2f} s")
print(f"walking 12-14 s: speed {vx[walk].mean():.2f} m/s (command {dr.LIMITS['max_speed']:.2f}), "
      f"tilt mean {tilt[walk].mean():.1f} deg, max {tilt[walk].max():.1f} deg")


def first(cond):
    i = np.flatnonzero(cond)
    return T[i[0]] if len(i) else None


ev = [("heightmap stopped at 14.0 s", first((T >= 14.0) & (lvl == 1)), first((T >= 14.7) & (lvl == 0))),
      ("L2 released at 20.0 s", first((T >= 20.0) & (lvl == 1)), first((T >= 20.6) & (lvl == 0))),
      ("L2 released at 27.0 s", first((T >= 27.0) & (lvl == 1)), first((T >= 27.0) & (lvl == 2)))]
for name, a, b in ev:
    print(f"{name}: slow at {a if a is None else round(a, 2)} s, "
          f"{'sit' if '27' in name else 'back to ok'} at {b if b is None else round(b, 2)} s")
print(f"end: trunk {z[-1]:.2f} m above the ground (sitting ~0.1), fell while walking: {'YES' if fell else 'no'}")
print(f"black box: {c.blackbox.dir}")
if writer is not None:
    print(f"video: {args.video}")
