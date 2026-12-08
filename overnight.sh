#!/bin/bash
# Overnight run (08-09/12/2026), ~5-6 h on the RTX 5070:
#   1. go2_robust: level_real with a wider margin (map lag 0.25 s, +-5 cm,
#      20 % perfect-map episodes, step heights x0.7-1.3), from go2_real
#   2. go2_real run1: the go2_real recipe again with another seed (is the
#      result of go2_real reproducible, or one lucky training?)
#   3. tests of go2_real run0 / run1 and go2_robust: stairs 10 cm (56) and
#      nature10 (100), normal and stress, + stress with the map shown x0.7
# Usage, inside tmux:  bash overnight.sh 2>&1 | tee overnight.log
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
echo "=== overnight start $(date) ==="

echo "=== 1/3 go2_robust ==="
METHOD=level_robust TASK=stairs PREFIX=go2_robust FROM=go2_real_nature10_run0 \
  LEVELS="level10 nature10" EXTRA="--discount 0.99" bash train_full2.sh \
  || echo "!!! go2_robust training FAILED"

echo "=== 2/3 go2_real run1 (seed 1) ==="
METHOD=level_real TASK=stairs PREFIX=go2_real RUN=1 FROM=go2_d99_nature10_run0 \
  LEVELS="level10 nature10" EXTRA="--discount 0.99 --seed 1" bash train_full2.sh \
  || echo "!!! go2_real run1 training FAILED"

echo "=== 3/3 tests $(date) ==="
POL=""
for p in go2_real_nature10_run0 go2_real_nature10_run1 go2_robust_nature10_run0; do
  [ -e "policies/policy_$p" ] && POL="$POL $p" || echo "!!! missing policies/policy_$p, not tested"
done
E="python deploy/eval_go2.py --policies $POL --speeds 0.4"
$E --tag night_stairs --name stairs        --terrain terrains/level10.npy --terrains 56
$E --tag night_stairs --name stairs_stress --terrain terrains/level10.npy --terrains 56 --label stress --record-args=--stress
$E --tag night_stairs --name stairs_low    --terrain terrains/level10.npy --terrains 56 --label low --record-args="--stress --hm-scale 0.7"
$E --tag night_nature --name nature        --terrain terrains/nature10.npy --terrains 100
$E --tag night_nature --name nature_stress --terrain terrains/nature10.npy --terrains 100 --label stress --record-args=--stress

echo "=== overnight finished $(date) ==="
cat evals/night_stairs/stairs.md evals/night_stairs/stairs_stress.md evals/night_stairs/stairs_low.md \
    evals/night_nature/nature.md evals/night_nature/nature_stress.md
