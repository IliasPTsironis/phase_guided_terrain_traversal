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
