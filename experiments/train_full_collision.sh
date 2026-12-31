#!/bin/bash
# Fine-tuning of the climbing policy with the FULL collision model (body,
# thighs and calves collide with the steps too), on the natural rough terrain.
# Starts from the go2_climb_nature10_run0 checkpoint (it walks well when only
# the feet collide, but rests its calves on the step edges with full collisions).
# Usage (from any folder):  bash experiments/train_full_collision.sh [steps_per_level]
cd "$(dirname "$0")/.." || exit 1
set -o pipefail
export PYTHONUNBUFFERED=1          # print the progress right away (also through tee)
STEPS="${1:-200_000_000}"
LEVELS=("nature07" "nature10")
prev="go2_climb_nature10_run0"
for level in "${LEVELS[@]}"; do
    name="go2_full_${level}_run0"
    echo "=== $name  ($(date)) ==="
    rm -rf "checks_stairs/checkpoint_${name}"
    python3 -m training.train --robot go2 --method level_climb --task_name stairs_full \
        --num_envs 4096 --batch_size 1024 --num_minibatches 32 --index "$name" \
        --terrain_file "terrains/${level}.npy" --num_timesteps "$STEPS" \
        --checkpoint_folder "checks_stairs/checkpoint_${prev}" 2>&1 | tee "logs_${name}.txt" || exit 1
    prev="$name"
done
echo "=== finished $(date) ==="
