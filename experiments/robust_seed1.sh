#!/bin/bash
# Experiment: robust policy, second training seed (about 7 h on an RTX 5070).
#   1. go2_robust, run 1: repetition with another seed, to assess reproducibility
#   2. go2_robust_cc: critic with the true heightmap and without sensor noise
#   3. evaluation of both with the protocol of robust_seed0.sh. The evaluation is
#      deterministic, so the results of go2_robust run 0 are used as reference.
# Usage:  bash experiments/robust_seed1.sh 2>&1 | tee robust_seed1.log
cd "$(dirname "$0")/.." || exit 1
export PYTHONUNBUFFERED=1
echo "=== start $(date) ==="

if [ ! -d checks_stairs/checkpoint_go2_real_nature10_run0 ] || [ ! -d checks_stairs/checkpoint_go2_robust_nature10_run0 ]; then
  echo "missing checks_stairs/checkpoint_go2_real_nature10_run0 or ..._go2_robust_nature10_run0"; exit 1
fi

echo "=== 1/3 go2_robust run1 (seed 1) ==="
METHOD=level_robust TASK=stairs PREFIX=go2_robust RUN=1 FROM=go2_real_nature10_run0 \
  LEVELS="level10 nature10" EXTRA="--discount 0.99 --seed 1" bash experiments/finetune.sh \
  || echo "go2_robust run1 training FAILED"

echo "=== 2/3 go2_robust_cc (clean critic) ==="
METHOD=level_robust_cc TASK=stairs PREFIX=go2_robust_cc FROM=go2_robust_nature10_run0 \
  LEVELS="nature10" EXTRA="--discount 0.99" bash experiments/finetune.sh \
  || echo "go2_robust_cc training FAILED"

echo "=== 3/3 evaluation $(date) ==="
POL=""
for p in go2_robust_nature10_run1 go2_robust_cc_nature10_run0; do
  [ -e "policies/policy_$p" ] && POL="$POL $p" || echo "missing policies/policy_$p, not tested"
done
if [ -n "$POL" ]; then
  E="python deploy/eval_go2.py --policies $POL --speeds 0.4"
  $E --tag night2_stairs --name stairs        --terrain terrains/level10.npy --terrains 56
  $E --tag night2_stairs --name stairs_stress --terrain terrains/level10.npy --terrains 56 --label stress --record-args=--stress
  $E --tag night2_stairs --name stairs_low    --terrain terrains/level10.npy --terrains 56 --label low --record-args="--stress --hm-scale 0.7"
  $E --tag night2_nature --name nature        --terrain terrains/nature10.npy --terrains 100
  $E --tag night2_nature --name nature_stress --terrain terrains/nature10.npy --terrains 100 --label stress --record-args=--stress
fi

echo "=== finished $(date) ==="
for f in stairs stairs_stress stairs_low; do echo "--- $f: new / reference (night_stairs)"; cat evals/night2_stairs/$f.md evals/night_stairs/$f.md 2>/dev/null; done
for f in nature nature_stress; do echo "--- $f: new / reference (night_nature)"; cat evals/night2_nature/$f.md evals/night_nature/$f.md 2>/dev/null; done
