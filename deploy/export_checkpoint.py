"""Find the last training checkpoint without NaN, save it as a policy file and
(optionally) move the NaN checkpoints aside, so training can resume from it.

  python deploy/export_checkpoint.py checks_stairs/checkpoint_go2_full_nature07_run0 \\
         --out policies/policy_go2_full_nature07_good --prune

The checkpoints are the numbered folders that train.py saves at every
evaluation. --template is any policy file of the same network (used to
restore the right structure)."""
import argparse
import os
import shutil

import jax
import numpy as np
from brax.io import model
from orbax import checkpoint as ocp


def finite(tree):
    for leaf in jax.tree_util.tree_leaves(tree):
        a = np.asarray(leaf)
        if np.issubdtype(a.dtype, np.floating) and not np.all(np.isfinite(a)):
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt_dir")
    ap.add_argument("--out", required=True, help="policy file to write (policies/policy_<name>)")
    ap.add_argument("--template", default="policies/policy_go2_climb_nature10_run0")
    ap.add_argument("--prune", action="store_true", help="move the NaN checkpoints to <ckpt_dir>_nan/")
    args = ap.parse_args()
    template = model.load_params(args.template)
    steps = sorted((int(f) for f in os.listdir(args.ckpt_dir) if f.isdigit()), reverse=True)
    good = None
    for s in steps:
        path = os.path.abspath(os.path.join(args.ckpt_dir, str(s)))
        params = ocp.PyTreeCheckpointer().restore(path, item=template)
        ok = finite(params)
        print(f"step {s:>12}: {'OK' if ok else 'NaN'}")
        if ok:
            good = (s, params)
            break
    if good is None:
        raise SystemExit("no checkpoint without NaN")
    model.save_params(args.out, good[1])
    print(f"saved {args.out} from step {good[0]}")
    if args.prune:
        nan_dir = args.ckpt_dir.rstrip("/") + "_nan"
        os.makedirs(nan_dir, exist_ok=True)
        for s in steps:
            if s > good[0]:
                shutil.move(os.path.join(args.ckpt_dir, str(s)), os.path.join(nan_dir, str(s)))
                print(f"moved step {s} to {nan_dir}")


if __name__ == "__main__":
    main()
