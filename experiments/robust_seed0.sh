#!/bin/bash
# Experiment: robust policy, first training seed (about 5-6 h on an RTX 5070).
#   1. go2_robust: level_robust, continued from go2_real
#   2. go2_real, run 1: repetition with another seed, to assess reproducibility
#   3. evaluation of go2_real (runs 0 and 1) and go2_robust on 10 cm stairs (56
#      trials) and natural terrain (100 trials): ideal conditions, adverse
#      conditions, and adverse conditions with step heights under-estimated (x0.7)
# Usage:  bash experiments/robust_seed0.sh 2>&1 | tee robust_seed0.log
cd "$(dirname "$0")/.." || exit 1
export PYTHONUNBUFFERED=1
echo "=== start $(date) ==="

echo "=== 1/3 go2_robust ==="
METHOD=level_robust TASK=stairs PREFIX=go2_robust FROM=go2_real_nature10_run0 \
  LEVELS="level10 nature10" EXTRA="--discount 0.99" bash experiments/finetune.sh \
  || echo "go2_robust training FAILED"

echo "=== 2/3 go2_real run1 (seed 1) ==="
METHOD=level_real TASK=stairs PREFIX=go2_real RUN=1 FROM=go2_d99_nature10_run0 \
  LEVELS="level10 nature10" EXTRA="--discount 0.99 --seed 1" bash experiments/finetune.sh \
  || echo "go2_real run1 training FAILED"

echo "=== 3/3 evaluation $(date) ==="
POL=""
for p in go2_real_nature10_run0 go2_real_nature10_run1 go2_robust_nature10_run0; do
  [ -e "policies/policy_$p" ] && POL="$POL $p" || echo "missing policies/policy_$p, not tested"
done
E="python deploy/eval_go2.py --policies $POL --speeds 0.4"
$E --tag night_stairs --name stairs        --terrain terrains/level10.npy --terrains 56
$E --tag night_stairs --name stairs_stress --terrain terrains/level10.npy --terrains 56 --label stress --record-args=--stress
$E --tag night_stairs --name stairs_low    --terrain terrains/level10.npy --terrains 56 --label low --record-args="--stress --hm-scale 0.7"
$E --tag night_nature --name nature        --terrain terrains/nature10.npy --terrains 100
$E --tag night_nature --name nature_stress --terrain terrains/nature10.npy --terrains 100 --label stress --record-args=--stress

echo "=== finished $(date) ==="
cat evals/night_stairs/stairs.md evals/night_stairs/stairs_stress.md evals/night_stairs/stairs_low.md \
    evals/night_nature/nature.md evals/night_nature/nature_stress.md
