"""Batch evaluation of GO2 policies with record_go2.py (thesis tables).

Runs every combination of policy x speed x payload x terrain in parallel,
keeps one log per run in evals/<tag>/ (finished runs are skipped, so an
interrupted evaluation can be resumed), and writes summary.csv and
summary.md with one row per (policy, speed, payload, turning limit).

Examples (from the repository root, with the .venv active):
  # 1. comparison with Ntagkas (pgtt) at 0.4 m/s, 28 terrains, 150 s
  python deploy/eval_go2.py --tag final --name compare --policies go2_pgtt_level13_run0 \\
      go2_climb_nature10_run0 go2_fastf_nature10_run0 --speeds 0.4
  # 2. speed sweep of the final policy (+ plot)
  python deploy/eval_go2.py --tag final --name speed --policies go2_fastf_nature10_run0 \\
      --speeds 0.3 0.4 0.5 --plot
"""
import argparse, csv, itertools, os, re, shlex, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PAT = {
    "t": r"scenario \S+\s+([\d.]+) s",
    "fell": r"fell: (\w+)",
    "tilt_mean": r"tilt: mean ([\d.]+)",
    "tilt_max": r"tilt: mean [\d.]+ deg, max ([\d.]+)",
    "above10": r"above 10 deg ([\d.]+) %",
    "trunk": r"under it: mean ([\d.]+)",
    "legs": r"route: (\d+) legs",
    "stuck": r"stuck \(< 0.05 m/s\) (\d+) %",
    "speed": r"real speed ([\d.]+)",
}
OPTIONAL = {"guard_on": r"guard \(\w+\): \d+ triggers, active ([\d.]+) %",
            "guard_n": r"guard \(\w+\): (\d+) triggers"}


def parse(txt):
    out = {}
    for k, p in PAT.items():
        g = re.search(p, txt)
        if not g:
            return None
        v = g.group(1)
        out[k] = (v == "YES") if k == "fell" else float(v)
    for k, p in OPTIONAL.items():
        g = re.search(p, txt)
        if g:
            out[k] = float(g.group(1))
    return out


def run_one(job, a, logdir):
    pol, v, mass, wz, e = job
    name = f"{pol}{'_' + a.label if a.label else ''}_v{v}_m{mass}_w{wz}_e{e}.txt"
    log = logdir / name
    if log.exists() and parse(log.read_text()):
        return job, parse(log.read_text())
    cmd = [sys.executable, "deploy/record_go2.py", "--policy", pol, "--terrain", a.terrain,
           "--terrain-env", str(e), "--scenario", "nature", "--time", str(a.time),
           "--seed", str(a.seed), "--speed", str(v), str(v), "--commands", a.commands,
           "--full-collision"]
    if mass > 0:
        cmd += ["--extra-mass", str(mass)]
    if wz > 0:
        cmd += ["--wz-max", str(wz)]
    cmd += shlex.split(a.record_args)
    env = dict(os.environ, JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="")
    r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    log.write_text(r.stdout + f"\nexit code {r.returncode}"
                   + (" (killed: out of memory?)" if r.returncode in (-9, 137) else "")
                   + "\n" + r.stderr[-3000:])
    return job, parse(r.stdout)


def summarise(rows):
    n = len(rows)
    up = [r for r in rows if not r["fell"]] or rows
    minutes = sum(r["t"] for r in rows) / 60.0
    maxes = sorted(r["tilt_max"] for r in up)
    return {
        "runs": n,
        "falls": sum(r["fell"] for r in rows),
        "falls_per_min": round(sum(r["fell"] for r in rows) / minutes, 3),
        "checkpoints_per_min": round(sum(r["legs"] for r in rows) / minutes, 2),
        "stuck_gt30": sum(r["stuck"] > 30 for r in rows),
        "stuck_mean_%": round(sum(r["stuck"] for r in rows) / n, 1),
        "tilt_mean_deg": round(sum(r["tilt_mean"] for r in rows) / n, 2),
        "tilt_max_median_deg": round(maxes[len(maxes) // 2], 1),
        "above10_%": round(sum(r["above10"] for r in up) / len(up), 2),
        "trunk_m": round(sum(r["trunk"] for r in rows) / n, 3),
        "speed_m_s": round(sum(r["speed"] for r in rows) / n, 3),
        **({"guard_active_%": round(sum(r["guard_on"] for r in rows) / n, 1),
            "guard_per_min": round(sum(r["guard_n"] for r in rows) / minutes, 2)}
           if all("guard_on" in r for r in rows) else {}),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="folder name under evals/")
    ap.add_argument("--policies", nargs="+", required=True)
    ap.add_argument("--speeds", type=float, nargs="+", default=[0.4])
    ap.add_argument("--masses", type=float, nargs="+", default=[0.0], help="payload on the back (kg)")
    ap.add_argument("--wz-max", type=float, nargs="+", default=[0.0],
                    help="turning limits (rad/s); 0 = from --commands (0.7 for level_fast)")
    ap.add_argument("--terrains", type=int, default=28, help="terrains 0..N-1 of the .npy")
    ap.add_argument("--terrain", default="terrains/nature10.npy")
    ap.add_argument("--time", type=float, default=150.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--commands", default="level_fast")
    ap.add_argument("--workers", type=int, default=min(6, max(1, (os.cpu_count() or 2) - 2)),
                    help="runs in parallel (each needs ~1-2 GB of RAM)")
    ap.add_argument("--plot", action="store_true", help="tilt / falls / progress against speed")
    ap.add_argument("--record-args", default="",
                    help='extra record_go2.py arguments for every run, e.g. "--guard brake"')
    ap.add_argument("--label", default="",
                    help="name for runs with --record-args (kept apart in the logs and the table)")
    ap.add_argument("--name", default="summary",
                    help="name of the summary files (several evaluations can share one --tag "
                         "and reuse each other's runs)")
    a = ap.parse_args()

    logdir = ROOT / "evals" / a.tag
    logdir.mkdir(parents=True, exist_ok=True)
    jobs = list(itertools.product(a.policies, a.speeds, a.masses, a.wz_max, range(a.terrains)))
    print(f"{len(jobs)} runs, {a.workers} in parallel, logs in {logdir}")
    res, t0 = {}, time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        for i, (job, r) in enumerate(ex.map(lambda j: run_one(j, a, logdir), jobs), 1):
            res[job] = r
            mark = "FELL" if r and r["fell"] else ("??" if r is None else "ok")
            print(f"[{i}/{len(jobs)} {time.time() - t0:6.0f} s] {job[0]} v={job[1]} m={job[2]} "
                  f"w={job[3]} terrain {job[4]}: {mark}", flush=True)

    bad = [j for j, r in res.items() if r is None]
    if bad:
        # Usually killed for lack of memory while many runs were in parallel:
        # run them again one at a time.
        print(f"{len(bad)} runs without results: running them again one at a time")
        for j in bad:
            job, r = run_one(j, a, logdir)
            res[job] = r
            print(f"  {job[0]} v={job[1]} m={job[2]} w={job[3]} terrain {job[4]}: "
                  f"{'FELL' if r and r['fell'] else ('??' if r is None else 'ok')}", flush=True)
        bad = [j for j, r in res.items() if r is None]
    if bad:
        print(f"WARNING: {len(bad)} runs without results (see their logs), e.g. {bad[0]}")
    table = []
    for pol, v, mass, wz in itertools.product(a.policies, a.speeds, a.masses, a.wz_max):
        rows = [res[(pol, v, mass, wz, e)] for e in range(a.terrains) if res.get((pol, v, mass, wz, e))]
        if rows:
            fell_at = [e for e in range(a.terrains) if (res.get((pol, v, mass, wz, e)) or {}).get("fell")]
            table.append({"policy": pol + (f" [{a.label}]" if a.label else ""), "speed": v, "payload_kg": mass, "wz_max": wz or "default",
                          **summarise(rows), "fell_on": " ".join(map(str, fell_at))})
    keys = list(table[0].keys())
    with open(logdir / f"{a.name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(table)
    md = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    md += ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in table]
    (logdir / f"{a.name}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nwritten {logdir / (a.name + '.csv')} and {a.name}.md")

    if a.plot and len(a.speeds) > 1:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
        for pol in a.policies:
            rs = [r for r in table if r["policy"] == pol]
            xs = [r["speed"] for r in rs]
            ax[0].plot(xs, [r["tilt_mean_deg"] for r in rs], "o-", label=pol)
            ax[1].plot(xs, [r["falls_per_min"] for r in rs], "o-")
            ax[2].plot(xs, [r["checkpoints_per_min"] for r in rs], "o-")
        for x, t in zip(ax, ["mean back tilt (deg)", "falls per minute", "checkpoints per minute"]):
            x.set_xlabel("commanded speed (m/s)"); x.set_title(t); x.grid(alpha=0.3)
        ax[0].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(logdir / f"{a.name}.png", dpi=150)
        print(f"written {logdir / (a.name + '.png')}")


if __name__ == "__main__":
    main()
