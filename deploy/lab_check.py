"""Pre-test check in the lab (29/12/2026): listens to the robot's topics for a
few seconds, without sending anything to the motors, and says whether
deploy_real.py will get what it needs.

    python -m deploy.lab_check                      # 5 s, default network interface
    python -m deploy.lab_check --network eth0 --time 10

Checks (thresholds from deploy/lab.yaml):
  rt/lowstate            rate (~500 Hz), battery, motor temperatures, foot
                         forces, IMU tilt (robot standing?), remote buttons
  rt/elevation_heightmap rate (~10 Hz), shape 11x9, unknown (NaN) cells,
                         height range (z - min) against heightmap.clip_max
  geofence topic         (rt/aft_mapped_to_init) rate and position: tells if
                         geofence.enabled can be switched on
Only reads; safe to run with the robot lying, standing or in sport mode.
"""
import argparse
import time

import numpy as np

import deploy.safety as sf


def pointcloud_z(msg):
    """The z field of a PointCloud2 as an array (rows of `width`), read the way
    deploy_real.read_points does, without importing deploy_real."""
    f = next(f for f in msg.fields if f.name == "z")
    if f.datatype != 7:                                   # FLOAT32, as the elevation map sends
        raise ValueError(f"z field of datatype {f.datatype}, expected 7 (float32)")
    raw = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(-1, msg.point_step)
    z = raw[:, f.offset:f.offset + 4].copy().view(">f4" if msg.is_bigendian else "<f4").ravel()
    z = z.astype(float)
    return z.reshape(-1, msg.width) if msg.width else z


class LabCheck:
    def __init__(self, cfg, clock=time.monotonic):
        self.cfg, self.clock = cfg, clock
        self.t0 = clock()
        self.n = {"lowstate": 0, "heightmap": 0, "odom": 0}
        self.first, self.last_t = {}, {}
        self.ls = None
        self.hm_shapes, self.hm_nan, self.hm_range = set(), [], []
        self.odom_xy = []
        self.soc = []
        self.temps_max = []
        self.feet = []
        self.tilts = []
        self.buttons_seen = set()

    def _tick(self, k):
        t = self.clock()
        self.n[k] += 1
        self.first.setdefault(k, t)
        self.last_t[k] = t

    # ---- message handlers (same message types as deploy_real.py) ----
    def on_lowstate(self, msg):
        self._tick("lowstate")
        self.ls = msg
        bms = getattr(msg, "bms_state", None)
        if bms is not None and getattr(bms, "soc", None) is not None:
            self.soc.append(float(bms.soc))
        try:
            self.temps_max.append(max(float(msg.motor_state[i].temperature) for i in range(12)))
        except Exception:
            pass
        try:
            self.feet.append(np.array(list(msg.foot_force)[:4], dtype=float))
        except Exception:
            pass
        from deploy.common.rotation_helper import get_gravity_orientation
        self.tilts.append(sf.tilt_deg_from_gravity(get_gravity_orientation(msg.imu_state.quaternion)))
        try:
            from deploy.common.remote_controller import KeyMap, RemoteController
            rc = RemoteController()
            rc.set(msg.wireless_remote)
            for name in ("A", "B", self.cfg["deadman"]["button"]):
                if rc.button[getattr(KeyMap, name)] == 1:
                    self.buttons_seen.add(name)
        except Exception:
            pass

    def on_heightmap_array(self, z):
        self._tick("heightmap")
        z = np.asarray(z, dtype=float)
        self.hm_shapes.add(z.shape)
        self.hm_nan.append(float(np.mean(~np.isfinite(z))) if z.size else 1.0)
        if np.isfinite(z).any():
            self.hm_range.append(float(np.nanmax(z) - np.nanmin(z)))

    def on_heightmap(self, msg):
        self.on_heightmap_array(pointcloud_z(msg))

    def on_odom(self, msg):
        self._tick("odom")
        p = msg.pose.pose.position
        self.odom_xy.append((float(p.x), float(p.y)))

    # ---- report ----
    def rate(self, k):
        if self.n[k] < 2:
            return 0.0
        return (self.n[k] - 1) / max(self.last_t[k] - self.first[k], 1e-9)

    def report(self):
        """Returns (lines, ok_to_test, geofence_ok)."""
        c, out, ok = self.cfg, [], True

        def line(good, text):
            out.append(f"{'OK  ' if good else ('NO  ' if good is False else '--  ')} {text}")
            return good

        r = self.rate("lowstate")
        ok &= line(r > 100, f"rt/lowstate: {self.n['lowstate']} messages, {r:.0f} Hz (expected ~500)")
        if self.ls is not None:
            if self.soc:
                ok &= line(self.soc[-1] >= c["battery"]["arm_min"],
                           f"battery {self.soc[-1]:.0f} % (B needs >= {c['battery']['arm_min']} %)")
            else:
                line(None, "battery: no bms_state.soc in this SDK version (battery rule inactive)")
            if self.temps_max:
                ok &= line(self.temps_max[-1] < c["motors"]["slow"],
                           f"hottest motor {self.temps_max[-1]:.0f} C (slow from {c['motors']['slow']} C)")
            else:
                line(None, "motor temperatures: not in this SDK version (rule inactive)")
            if self.feet:
                f = np.array(self.feet)
                line(None, f"foot forces (raw) FR FL RR RL: mean {np.round(f.mean(0)).astype(int).tolist()}, "
                           f"min {np.round(f.min(0)).astype(int).tolist()}  (calibrate with show_blackbox --calibrate)")
            else:
                line(None, "foot forces: not in this SDK version (feet rule inactive)")
            line(None, f"IMU tilt {self.tilts[-1]:.1f} deg (B needs < {c['tilt']['arm_max_deg']} deg when standing)")
            line(None, f"remote buttons seen while listening: {sorted(self.buttons_seen) or 'none'} "
                       f"(press {c['deadman']['button']} once to check the dead-man button)")

        r = self.rate("heightmap")
        ok &= line(r >= 1 / c["timeouts"]["heightmap_slow"],
                   f"rt/elevation_heightmap: {self.n['heightmap']} maps, {r:.1f} Hz "
                   f"(needs > {1 / c['timeouts']['heightmap_slow']:.1f} Hz, else slow)")
        if self.n["heightmap"]:
            good_shape = self.hm_shapes == {(11, 9)}
            ok &= line(good_shape, f"heightmap shape {sorted(self.hm_shapes)} (expected (11, 9))")
            nan = max(self.hm_nan)
            ok &= line(nan <= c["heightmap"]["max_nan_fraction"],
                       f"unknown (NaN) cells: up to {100 * nan:.0f} % (rejected above "
                       f"{100 * c['heightmap']['max_nan_fraction']:.0f} %)")
            if self.hm_range:
                rg = max(self.hm_range)
                line(None, f"map height range up to {rg:.2f} m (the policy sees at most "
                           f"{c['heightmap']['clip_max']:.2f} m; on flat floor expect a few cm)")

        topic = c["geofence"]["topic"]
        r = self.rate("odom")
        geo_ok = r > 1 / c["timeouts"]["odom_slow"]
        if self.n["odom"] >= 2:
            xy = np.array(self.odom_xy)
            moved = float(np.linalg.norm(xy[-1] - xy[0]))
            line(geo_ok, f"{topic}: {r:.1f} Hz, position ({xy[-1, 0]:.2f}, {xy[-1, 1]:.2f}) m, "
                         f"moved {moved:.2f} m while listening")
        else:
            line(False if c["geofence"]["enabled"] else None, f"{topic}: nothing received")
        if c["geofence"]["enabled"]:
            ok &= geo_ok
        out.append("")
        out.append("READY for deploy_real.py" if ok else "NOT READY: fix the NO lines first")
        if geo_ok and not c["geofence"]["enabled"]:
            out.append(f"odometry arrives: geofence.enabled can be set to true in lab.yaml")
        return out, bool(ok), bool(geo_ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", default=None)
    ap.add_argument("--time", type=float, default=5.0)
    ap.add_argument("--config", default="deploy/lab.yaml")
    a = ap.parse_args()
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.nav_msgs.msg.dds_ import Odometry_
    from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_
    cfg = sf.load_config(a.config)
    if a.network:
        ChannelFactoryInitialize(0, a.network)
    else:
        ChannelFactoryInitialize(0)
    chk = LabCheck(cfg)
    subs = []
    for topic, typ, fn in [("rt/lowstate", LowState_, chk.on_lowstate),
                           ("rt/elevation_heightmap", PointCloud2_, chk.on_heightmap),
                           (cfg["geofence"]["topic"], Odometry_, chk.on_odom)]:
        s = ChannelSubscriber(topic, typ)
        s.Init(fn, 10)
        subs.append(s)
    print(f"listening {a.time:.0f} s ...", flush=True)
    time.sleep(a.time)
    lines, ok, _ = chk.report()
    print("\n".join(lines))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
