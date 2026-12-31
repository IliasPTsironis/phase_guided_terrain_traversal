#!/bin/bash
# Curriculum training of the level-back GO2 policy (level03 -> 07 -> 10 -> 13).
# Usage (from any folder):  bash experiments/train_level.sh [steps_per_level]
cd "$(dirname "$0")/.." || exit 1
set -o pipefail
STEPS="${1:-200_000_000}"
LEVELS=("level03" "level07" "level10" "level13")
prev=""
for level in "${LEVELS[@]}"; do
    name="go2_level_${level}_run0"
    echo "=== $name  ($(date)) ==="
    rm -rf "checks_stairs/checkpoint_${name}"
    extra=()
    [[ -n "$prev" ]] && extra=(--checkpoint_folder "checks_stairs/checkpoint_${prev}")
    python3 -m training.train --robot go2 --method level --num_envs 4096 --batch_size 1024 --num_minibatches 32 --index "$name" \
        --terrain_file "terrains/${level}.npy" --num_timesteps "$STEPS" \
        "${extra[@]}" 2>&1 | tee "logs_${name}.txt" || exit 1
    prev="$name"
done
echo "=== finished $(date) ==="
