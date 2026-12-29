"""Summary and plot of one black-box run of deploy_real.py (28/12/2026).

    python -m deploy.show_blackbox logs_real/20261228_160000          # text summary
    python -m deploy.show_blackbox logs_real/20261228_160000 --png    # + blackbox.png in that folder

The foot-force panel is what lab.yaml feet.min_force is calibrated from: the
value must sit clearly below the forces of the stance phases and above those
of the swing phases.
"""
import argparse
import os

import numpy as np

import deploy.safety as sf

ap = argparse.ArgumentParser()
ap.add_argument("folder")
ap.add_argument("--png", action="store_true")
ap.add_argument("--calibrate", action="store_true",
                help="suggest lab.yaml values from this run (foot forces, motor heating, map age)")
ap.add_argument("--config", default="deploy/lab.yaml")
a = ap.parse_args()

log = sf.load_blackbox(a.folder)
if not log:
    raise SystemExit(f"no chunk_*.npz in {a.folder}")
t = log["t"]
n = len(t)
print(f"{a.folder}: {n} policy steps, {t[-1] - t[0]:.1f} s")
print(f"tilt: mean {np.nanmean(log['tilt']):.2f} deg, max {np.nanmax(log['tilt']):.1f} deg, "
      f"> 10 deg {100 * np.mean(log['tilt'] > 10):.2f} % of the time")
print(f"command vx: max {np.max(log['cmd'][:, 0]):.2f} m/s; policy step {np.median(log['policy_ms']):.2f} ms "
      f"(max {np.max(log['policy_ms']):.2f}); heightmap age max {np.max(log['hm_age']):.2f} s")
print(f"targets clipped: {int(log['clipped'][-1])}; unloaded stance feet: {int(log['foot_events'][-1])}")
if "hm_clipped" in log:
    k = log["hm_clipped"] > 0
    print(f"map cells above clip_max: in {100 * k.mean():.1f} % of the steps (max {int(log['hm_clipped'].max())} cells)")
if np.isfinite(log["soc"]).any():
    print(f"battery {np.nanmax(log['soc']):.0f} -> {np.nanmin(log['soc']):.0f} %; "
          f"hottest motor {np.nanmax(log['temps']):.0f} C")
for lvl in (sf.SLOW, sf.SIT):
    idx = np.flatnonzero(log["level"] == lvl)
    if len(idx):
        causes = sorted({c for b in log["reasons"][idx] for c in sf.decode_causes(b)})
        print(f"{sf.LEVEL_NAME[lvl]}: {len(idx)} steps from t = {t[idx[0]]:.1f} s, causes {causes}")

if a.calibrate:
    cfg = sf.load_config(a.config)
    print("\n--- calibration (suggested lab.yaml values) ---")
    # gait phase of each foot from the observation (cos 4, sin 4 at 30:38)
    ph = np.mod(np.arctan2(log["obs"][:, 34:38], log["obs"][:, 30:34]), 2 * np.pi) / np.pi   # 0..1 stance, 1..2 swing
    mgn = cfg["feet"]["stance_margin"]
    feet = log["feet"]
    if np.isfinite(feet).any():
        stance = (ph > mgn) & (ph < 1 - mgn)
        swing = (ph > 1 + mgn) & (ph < 2 - mgn)
        lo_st, hi_sw = [], []
        for i, name in enumerate(["FR", "FL", "RR", "RL"]):
            st, sw = feet[stance[:, i], i], feet[swing[:, i], i]
            if len(st) < 20 or len(sw) < 20:
                print(f"{name}: too few steps (stance {len(st)}, swing {len(sw)})"); continue
            p5, p95 = np.percentile(st, 5), np.percentile(sw, 95)
            lo_st.append(p5); hi_sw.append(p95)
            print(f"{name}: stance median {np.median(st):.0f}, 5 % {p5:.0f} | swing median {np.median(sw):.0f}, 95 % {p95:.0f}")
        if lo_st:
            lo, hi = min(lo_st), max(hi_sw)
            if lo > hi:
                print(f"feet.min_force: {0.5 * (lo + hi):.0f}   (between swing {hi:.0f} and stance {lo:.0f}; "
                      f"then feet.mode: slow)")
            else:
                print(f"feet: stance and swing forces overlap (stance 5 % {lo:.0f} <= swing 95 % {hi:.0f}): "
                      f"keep feet.mode: monitor")
    else:
        print("feet: no foot forces in this log")
    T = log["temps"]
    if np.isfinite(T).any() and t[-1] - t[0] > 60:
        mins = (t - t[0]) / 60
        slopes = [np.polyfit(mins, T[:, j], 1)[0] for j in range(12)]
        j = int(np.argmax(slopes)); tmax = float(np.nanmax(T[-1]))
        left = (cfg["motors"]["slow"] - tmax) / max(slopes[j], 1e-6)
        print(f"motors: fastest heating {slopes[j]:.2f} C/min (motor {j}), now {tmax:.0f} C -> "
              f"{cfg['motors']['slow']} C (slow) in ~{left:.0f} min at this pace")
    else:
        print("motors: need a run longer than 1 min with temperatures")
    age = log["hm_age"]
    p50, p99 = np.percentile(age, 50), np.percentile(age, 99)
    print(f"map age: median {p50:.2f} s, 99 % {p99:.2f} s, max {age.max():.2f} s "
          f"(slow at {cfg['timeouts']['heightmap_slow']} s: "
          f"{'fine' if p99 < 0.7 * cfg['timeouts']['heightmap_slow'] else 'close - check the map rate'})")
    pm = np.percentile(log["policy_ms"], 99)
    print(f"policy step: 99 % {pm:.1f} ms (must stay well under 20 ms)")

if a.png:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    ax[0].plot(t, log["tilt"], lw=0.8); ax[0].axhline(10, ls="--", c="gray", lw=0.6)
    ax[0].set_ylabel("tilt (deg)")
    ax[1].plot(t, log["cmd_raw"][:, 0], lw=0.6, c="gray", label="stick vx")
    ax[1].plot(t, log["cmd"][:, 0], lw=0.9, label="vx given")
    ax[1].plot(t, log["cmd"][:, 2], lw=0.9, label="wz given")
    ax[1].legend(fontsize=8, loc="upper right"); ax[1].set_ylabel("command")
    for i, name in enumerate(["FR", "FL", "RR", "RL"]):
        ax[2].plot(t, log["feet"][:, i], lw=0.6, label=name)
    ax[2].legend(fontsize=8, ncol=4, loc="upper right"); ax[2].set_ylabel("foot force (raw)")
    ax[3].plot(t, log["level"], drawstyle="steps-post", lw=0.9)
    ax[3].set_yticks([0, 1, 2], ["ok", "slow", "sit"]); ax[3].set_xlabel("time since arming (s)")
    fig.tight_layout()
    out = os.path.join(a.folder, "blackbox.png")
    fig.savefig(out, dpi=120)
    print(f"saved {out}")
