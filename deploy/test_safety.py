"""Offline test of the safety layer of deploy_real.py (28/12/2026).

Runs the REAL deploy_real.py code (its 200 Hz motor loop, its policy step,
its arming) against a fake Unitree SDK and a fake clock - no robot, no
network. Every scenario makes one thing go wrong and checks that the robot
reacts as lab.yaml says (slow / sit / refuse to arm).

    python -m deploy.test_safety            # real policy if torch + file exist, else a fake one
    python -m deploy.test_safety --fake     # always the fake (zero) policy
"""
import argparse
import copy
import os
import shutil
import struct
import sys
import tempfile
import types
from types import SimpleNamespace as NS

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--fake", action="store_true", help="fake policy (zeros) instead of the trained network")
ap.add_argument("--method", default="robust")
ap.add_argument("--level", default="nature10")
ap.add_argument("--run", type=int, default=0)
ap.add_argument("-v", "--verbose", action="store_true", help="show the messages of deploy_real")
args = ap.parse_args()

# ---------------------------------------------------------------- fake SDK
published = []


class _Pub:
    def __init__(self, *a, **k): pass
    def Init(self): pass
    def Write(self, cmd): published.append([m.q for m in cmd.motor_cmd[:12]])


class _Sub:
    def __init__(self, *a, **k): pass
    def Init(self, *a, **k): pass


def _lowcmd():
    return NS(head=[0, 0], level_flag=0, gpio=0, crc=0,
              motor_cmd=[NS(mode=0, q=0.0, kp=0.0, dq=0.0, kd=0.0, tau=0.0) for _ in range(20)])


def _mod(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


for name in ["unitree_sdk2py", "unitree_sdk2py.core", "unitree_sdk2py.idl", "unitree_sdk2py.idl.unitree_go",
             "unitree_sdk2py.idl.unitree_go.msg", "unitree_sdk2py.idl.nav_msgs", "unitree_sdk2py.idl.nav_msgs.msg",
             "unitree_sdk2py.idl.sensor_msgs", "unitree_sdk2py.idl.sensor_msgs.msg", "unitree_sdk2py.utils",
             "unitree_sdk2py.comm", "unitree_sdk2py.comm.motion_switcher", "unitree_sdk2py.go2",
             "unitree_sdk2py.go2.sport"]:
    _mod(name)
_mod("unitree_sdk2py.core.channel", ChannelPublisher=_Pub, ChannelSubscriber=_Sub,
     ChannelFactoryInitialize=lambda *a, **k: None)
_mod("unitree_sdk2py.idl.default", unitree_go_msg_dds__LowCmd_=_lowcmd, unitree_go_msg_dds__LowState_=lambda: None)
_mod("unitree_sdk2py.idl.unitree_go.msg.dds_", LowCmd_=object, LowState_=object)
_mod("unitree_sdk2py.idl.nav_msgs.msg.dds_", Odometry_=object)
_mod("unitree_sdk2py.idl.sensor_msgs.msg.dds_", PointCloud2_=object)
_mod("unitree_sdk2py.utils.crc", CRC=lambda: NS(Crc=lambda cmd: 0))
_mod("unitree_sdk2py.utils.thread", RecurrentThread=object)
_mod("unitree_sdk2py.comm.motion_switcher.motion_switcher_client", MotionSwitcherClient=object)
_mod("unitree_sdk2py.go2.sport.sport_client", SportClient=object)

policy_file = f"policies/policy_go2_{args.method}_{args.level}_run{args.run}"
use_real = not args.fake and os.path.exists(policy_file)
if use_real:
    try:
        import torch  # noqa: F401
    except ImportError:
        use_real = False
if not use_real:
    # deploy_real imports torch and deploy.policy_net at the top: stand-ins
    if "torch" not in sys.modules:
        try:
            import torch  # noqa: F401
        except ImportError:
            _mod("torch")
    _mod("deploy.policy_net", policy_net=lambda policy_file=None: None)

tmp = tempfile.mkdtemp(prefix="test_safety_")
sys.argv = ["deploy_real.py", "--method", args.method, "--level", args.level, "--run", str(args.run)]
_stdout = sys.stdout
if not args.verbose:
    sys.stdout = open(os.devnull, "w")
import deploy.deploy_real as dr                                        # noqa: E402
import deploy.safety as sf                                             # noqa: E402
sys.stdout = _stdout
BASE_CFG = copy.deepcopy(dr.CFG)
print(f"policy: {'trained network ' + policy_file if use_real else 'fake (zeros)'}")

# ---------------------------------------------------------------- fake robot
STAND = np.array([0, 0.9, -1.8] * 4, float)   # joint angles of the standing pose
DT = dr.pd_dt                      # 5 ms motor loop
PRESS_B_AT = 7.6                   # s: stand-up routines take 2 + 0.5 + 5 s


def remote_bytes(buttons=(), ly=0.0, lx=0.0, rx=0.0):
    keys = 0
    for b in buttons:
        keys |= 1 << getattr(dr.KeyMap, b)
    d = bytearray(40)
    d[2:4] = struct.pack("H", keys)
    d[4:8] = struct.pack("f", lx)
    d[8:12] = struct.pack("f", rx)
    d[20:24] = struct.pack("f", ly)
    return bytes(d)


class World:
    """State of the fake robot and of its sensors, changed by the scenarios."""

    def __init__(self):
        self.t = 0.0
        self.tilt_deg = 0.0
        self.buttons = {"L2"}
        self.ly = 0.0
        self.soc, self.temp, self.feet = 80.0, 35.0, [120.0] * 4
        self.send_lowstate, self.send_heightmap, self.send_odom = True, True, False
        self.heightmap = np.zeros((11, 9))
        self.xy, self.yaw = np.zeros(2), 0.0
        self.step_dt = DT          # clock advance per motor tick (bigger = late loop)

    def lowstate(self, q):
        a = np.radians(self.tilt_deg) / 2
        return NS(imu_state=NS(quaternion=[np.cos(a), np.sin(a), 0.0, 0.0], gyroscope=[0.0, 0.0, 0.0]),
                  motor_state=[NS(q=float(q[i % 12]), dq=0.0, temperature=self.temp) for i in range(20)],
                  wireless_remote=remote_bytes(self.buttons, ly=self.ly),
                  bms_state=NS(soc=self.soc), foot_force=list(self.feet))


def new_robot(cfg_changes=None, stage="2_slow"):
    cfg = copy.deepcopy(BASE_CFG)
    cfg["blackbox"]["folder"] = os.path.join(tmp, "logs_real")
    for path, value in (cfg_changes or {}).items():
        d = cfg
        keys = path.split(".")
        for k in keys[:-1]:
            d = d[k]
        d[keys[-1]] = value
    dr.CFG, dr.STAGE = cfg, stage
    dr.LIMITS = sf.stage_limits(cfg, stage)
    sys.stdout = open(os.devnull, "w") if not args.verbose else _stdout
    try:
        c = dr.Custom()
    finally:
        sys.stdout = _stdout
    c.lowcmd_publisher = _Pub()        # Init() (real DDS) is not called
    w = World()
    c.clock = lambda: w.t
    if not use_real:
        c._infer = lambda obs: np.zeros(12)
    return c, w


def run(c, w, until, event=None, hm_period=0.1):
    """Advance the fake world to time `until` (s), one motor tick at a time."""
    q = STAND.copy()
    last_hm = -1.0
    sys.stdout = open(os.devnull, "w") if not args.verbose else _stdout
    try:
        while w.t < until:
            if event:
                event(c, w)
            if w.send_lowstate:
                c.LowStateMessageHandler(w.lowstate(q))
            if w.send_heightmap and w.t - last_hm >= hm_period:
                c._set_heightmap(w.heightmap.copy())
                last_hm = w.t
            if w.send_odom:
                c.OdomMessageHandler(NS(pose=NS(pose=NS(position=NS(x=w.xy[0], y=w.xy[1], z=0.0),
                                                        orientation=NS(w=np.cos(w.yaw / 2), x=0.0, y=0.0,
                                                                       z=np.sin(w.yaw / 2))))))
            c.LowCmdWrite()
            if published:
                q = np.array(published[-1])
            # the fake robot moves with the command it was given (for the geofence)
            v = np.array([np.cos(w.yaw) * c.cmd[0] - np.sin(w.yaw) * c.cmd[1],
                          np.sin(w.yaw) * c.cmd[0] + np.cos(w.yaw) * c.cmd[1]])
            w.xy = w.xy + v * w.step_dt
            w.t += w.step_dt
    finally:
        sys.stdout = _stdout


def arm(c, w, extra_buttons=()):
    """Stand up, then press B (with the buttons in w.buttons) for one tick."""
    run(c, w, PRESS_B_AT)
    held = set(w.buttons)
    w.buttons = held | {"B"} | set(extra_buttons)
    run(c, w, PRESS_B_AT + 2 * DT)
    w.buttons = held
    return c.policy_armed


# ---------------------------------------------------------------- scenarios
results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))


def armed_robot(**kw):
    c, w = new_robot(**kw)
    assert arm(c, w), "could not arm in a normal situation"
    return c, w


# 1. normal walk: armed, follows the stick up to the stage limit, nothing triggers
c, w = armed_robot()
w.ly = 1.0
run(c, w, PRESS_B_AT + 5)
check("normal walk: no reaction", not c.emergency and c.level == sf.OK, f"causes {c.causes}")
check("stage 2_slow: command capped at 0.15 m/s", abs(c.cmd[0] - 0.15) < 1e-6, f"vx {c.cmd[0]:.3f}")
check("targets inside the training ranges", np.all(np.array(published[-1]) >= sf.CTRL_LOW - 1e-9)
      and np.all(np.array(published[-1]) <= sf.CTRL_HIGH + 1e-9))

# 2. stage 1_stand: the stick does nothing
c, w = new_robot(stage="1_stand")
arm(c, w)
w.ly = 1.0
run(c, w, PRESS_B_AT + 3)
check("stage 1_stand: no motion command", np.allclose(c.cmd, 0) and not c.emergency, f"cmd {c.cmd}")

# 3-6. arming refused
for label, change in [("dead-man not held", lambda w: w.buttons.discard("L2")),
                      ("robot tilted 15 deg", lambda w: setattr(w, "tilt_deg", 15.0)),
                      ("battery 25 %", lambda w: setattr(w, "soc", 25.0)),
                      ("motor at 70 C", lambda w: setattr(w, "temp", 70.0))]:
    c, w = new_robot()
    change(w)
    check(f"arming refused: {label}", not arm(c, w))
c, w = new_robot()
w.send_heightmap = False
check("arming refused: no heightmap", not arm(c, w))

# 7. LowState stops (cable / DDS): sit within 50 ms
c, w = armed_robot()
t_stop = w.t + 1.0
run(c, w, t_stop)
w.send_lowstate = False
run(c, w, t_stop + 0.06)
check("LowState lost -> sit within 60 ms", c.emergency and "lowstate" in c.monitor.sit_causes,
      f"{c.monitor.sit_causes}")

# 8. heightmap late 0.5 s: slow, then recovers
c, w = armed_robot()
w.ly = 1.0
run(c, w, w.t + 2)
w.send_heightmap = False
run(c, w, w.t + 0.5)
slow = c.level == sf.SLOW and "heightmap" in c.causes
w.send_heightmap = True
run(c, w, w.t + 1.0)
check("heightmap 0.5 s late -> slow, then back to normal", slow and c.level == sf.OK and not c.emergency
      and c.cmd[0] > 0.1, f"vx after {c.cmd[0]:.2f}")

# 9. heightmap lost: sit after 1 s
c, w = armed_robot()
w.send_heightmap = False
run(c, w, w.t + 1.2)
check("heightmap lost 1.2 s -> sit", c.emergency and "heightmap" in c.monitor.sit_causes)

# 10. heightmap with NaN: few are filled, many reject the map
c, w = armed_robot()
hm = np.zeros((11, 9)); hm.flat[:9] = np.nan               # 9 % unknown cells
w.heightmap = hm
run(c, w, w.t + 1.5)
check("heightmap 9 % NaN -> filled, keeps walking", not c.emergency and np.all(np.isfinite(c.heightmap)))
hm = np.zeros((11, 9)); hm.flat[:50] = np.nan              # 50 %
w.heightmap = hm
run(c, w, w.t + 1.5)
check("heightmap 50 % NaN -> rejected -> sit", c.emergency and "heightmap" in c.monitor.sit_causes)

# 10b. something tall in the map (chair, wall): cut to what training saw, no reaction
c, w = armed_robot()
hm = np.zeros((11, 9)); hm[2:5, 6:9] = 0.9                  # 90 cm object at the side
w.heightmap = hm
seen = []
c._infer = lambda obs: (seen.append(np.max(obs[38:137])), np.zeros(12))[1]
run(c, w, w.t + 0.5)
check("90 cm object in the map -> the policy sees at most 0.40 m, keeps walking",
      not c.emergency and max(seen) <= 0.40 + 1e-9 and c.hm_clipped == 9, f"max seen {max(seen):.2f} m")

# 11. dead-man released: slow at once, sit after 1 s; re-pressed in time: back to normal
c, w = armed_robot()
w.ly = 1.0
run(c, w, w.t + 2)
w.buttons.discard("L2")
run(c, w, w.t + 0.5)
slow = c.level == sf.SLOW
w.buttons.add("L2")
run(c, w, w.t + 1.0)
check("dead-man released 0.5 s -> slow, re-pressed -> normal", slow and c.level == sf.OK and not c.emergency)
w.buttons.discard("L2")
run(c, w, w.t + 1.2)
check("dead-man released 1.2 s -> sit", c.emergency and "deadman" in c.monitor.sit_causes)

# 12. tilt 30 deg -> sit (as the old --max-tilt)
c, w = armed_robot()
run(c, w, w.t + 1)
w.tilt_deg = 30.0
run(c, w, w.t + 0.05)
check("tilt 30 deg -> sit", c.emergency and "tilt" in c.monitor.sit_causes)

# 13. battery and motors
c, w = armed_robot()
w.soc = 12.0
run(c, w, w.t + 0.1)
check("battery 12 % -> sit", c.emergency and "battery" in c.monitor.sit_causes)
c, w = armed_robot()
w.temp = 68.0
run(c, w, w.t + 0.1)
s1 = c.level == sf.SLOW and not c.emergency
w.temp = 80.0
run(c, w, w.t + 0.1)
check("motor 68 C -> slow, 80 C -> sit", s1 and c.emergency and "motor_temp" in c.monitor.sit_causes)

# 14. impossible / NaN action from the network (its output is tanh: |a| <= 1)
c, w = armed_robot()
c._infer = lambda obs: np.full(12, 0.999)                  # largest possible action: no reaction
run(c, w, w.t + 0.2)
q = np.array(published[-1])
check("action 0.999 (largest after tanh) -> no reaction, targets in range",
      not c.emergency and np.all(q <= sf.CTRL_HIGH + 1e-9) and np.all(q >= sf.CTRL_LOW - 1e-9))
c._infer = lambda obs: np.full(12, 1.5)                    # impossible for the network
run(c, w, w.t + 0.05)
check("action 1.5 (impossible after tanh) -> sit", c.emergency and "action" in c.monitor.sit_causes)
c, w = armed_robot()
c._infer = lambda obs: np.full(12, np.nan)
run(c, w, w.t + 0.05)
check("NaN action -> sit, NaN never sent to the motors",
      c.emergency and "action" in c.monitor.sit_causes and np.all(np.isfinite(published)))
mon = sf.SafetyMonitor(BASE_CFG)
check("target clipping (safety net) works", np.allclose(mon.clip_targets(np.full(12, 9.0)), sf.CTRL_HIGH))

# 15. late policy loop (computer overloaded): 5 late steps in a row -> sit
c, w = armed_robot()
w.step_dt = 0.008                                          # 4 ticks = 32 ms per policy step
run(c, w, w.t + 0.3)
check("policy loop 32 ms instead of 20 -> sit", c.emergency and "loop" in c.monitor.sit_causes)

# 16. foot contact monitor (mode monitor: counts, does not slow)
c, w = armed_robot()
w.feet = [120.0, 0.0, 120.0, 120.0]                        # FL never loaded
run(c, w, w.t + 3)
check("unloaded foot, mode monitor -> counted, no reaction", c.monitor.foot_events > 0 and c.level == sf.OK,
      f"events {c.monitor.foot_events}")
c, w = armed_robot(cfg_changes={"feet.mode": "slow"})
w.feet = [120.0, 0.0, 120.0, 120.0]
run(c, w, w.t + 1)
check("unloaded foot, mode slow -> slow", c.level == sf.SLOW and "feet" in c.causes)

# 17. geofence: stops at the edge without slowing, sits far outside
c, w = new_robot(cfg_changes={"geofence.enabled": True}, stage="4_full")
w.send_odom = True
arm(c, w)
w.ly = 1.0
run(c, w, w.t + 12)                                        # 0.4 m/s towards +x for 12 s
check("geofence: stops at the edge (2 m fence, 0.5 m margin)", 1.4 < w.xy[0] < 2.0 and not c.emergency,
      f"x = {w.xy[0]:.2f} m")
w.ly = 0.0
w.yaw = np.pi                                              # facing back inside
w.ly = 1.0
run(c, w, w.t + 2)
check("geofence: can walk back inside", w.xy[0] < 1.2 and not c.emergency, f"x = {w.xy[0]:.2f} m")
w.xy = np.array([2.5, 0.0])                                # e.g. odometry jump
run(c, w, w.t + 0.05)
check("geofence: 0.5 m outside -> sit", c.emergency and "geofence" in c.monitor.sit_causes)
c, w = new_robot(cfg_changes={"geofence.enabled": True})
w.send_odom = True
arm(c, w)
w.send_odom = False
run(c, w, w.t + 2.2)
check("geofence: odometry lost 2.2 s -> sit", c.emergency and "odom" in c.monitor.sit_causes)

# 18. black box
c, w = armed_robot()
w.ly = 1.0
run(c, w, w.t + 3)
w.tilt_deg = 30.0
run(c, w, w.t + 0.1)
c.blackbox.flush()
log = sf.load_blackbox(c.blackbox.dir)
n = len(log.get("t", []))
check("black box: one row per policy step, causes recorded",
      140 <= n <= 160 and log["obs"].shape[1] == 153 and log["level"][-1] == sf.SIT
      and "tilt" in sf.decode_causes(log["reasons"][-1])
      and os.path.exists(os.path.join(c.blackbox.dir, "lab.yaml")),
      f"{n} rows, last causes {sf.decode_causes(log['reasons'][-1]) if n else '-'}")

# 19. lab_check.py (pre-test check of the topics), with fake messages
import deploy.lab_check as lc                              # noqa: E402
F = lambda n, o: NS(name=n, offset=o, datatype=7, count=1)
pts = np.zeros(99, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("i", "<f4")])
pts["z"] = np.linspace(-0.05, 0.08, 99)
cloud = NS(width=9, height=11, fields=[F("x", 0), F("y", 4), F("z", 8), F("intensity", 12)], point_step=16,
           data=pts.tobytes(), is_bigendian=False, is_dense=True)
old = np.array([p[2] for p in dr.read_points(cloud, field_names=("x", "y", "z"))]).reshape(11, 9)
check("lab_check reads the map exactly as deploy_real", np.array_equal(lc.pointcloud_z(cloud), old))


def lab(send_hm=True, send_odom=False, soc=80.0):
    t = [0.0]
    chk = lc.LabCheck(BASE_CFG, clock=lambda: t[0])
    w = World(); w.soc = soc
    for k in range(2500):                                  # 5 s
        t[0] = k * 0.002
        chk.on_lowstate(w.lowstate(STAND))
        if send_hm and k % 50 == 0:
            chk.on_heightmap(cloud)
        if send_odom and k % 25 == 0:
            chk.on_odom(NS(pose=NS(pose=NS(position=NS(x=0.01 * k / 25, y=0.0, z=0.0)))))
    return chk.report()


lines, ok, geo = lab()
check("lab_check: everything arrives -> READY", ok and not geo, lines[-1])
lines, ok, geo = lab(send_hm=False)
check("lab_check: no heightmap -> NOT READY", not ok and any(l.startswith("NO") and "heightmap" in l for l in lines))
lines, ok, geo = lab(soc=20.0)
check("lab_check: battery 20 % -> NOT READY", not ok)
lines, ok, geo = lab(send_odom=True)
check("lab_check: odometry arrives -> geofence can be enabled", ok and geo and "geofence.enabled" in lines[-1])

# ---------------------------------------------------------------- report
shutil.rmtree(tmp, ignore_errors=True)
width = max(len(r[0]) for r in results)
for name, ok, detail in results:
    print(f"{'PASS' if ok else 'FAIL'}  {name:<{width}}  {detail}")
n_fail = sum(not r[1] for r in results)
print(f"\n{len(results) - n_fail}/{len(results)} passed")
sys.exit(1 if n_fail else 0)
