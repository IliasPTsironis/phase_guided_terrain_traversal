#!/bin/bash
# Training from random weights through the whole curriculum: stairs of increasing
# height, then natural terrain. Used to examine whether the policies inherit an
# instability from the first training stages.
#   METHOD=level_safe_sigma PREFIX=go2_scratch bash experiments/train_from_scratch.sh
# The first stage starts from random weights, every next one from the
# previous stage. Defaults of training.sh (lr 3e-4, 200 M steps per stage).
cd "$(dirname "$0")/.." || exit 1
set -o pipefail
export PYTHONUNBUFFERED=1
STEPS="${STEPS:-200_000_000}"
LR="${LR:-3e-4}"
read -ra LEVELS <<< "${LEVELS:-level03 level07 level10 nature07 nature10}"
METHOD="${METHOD:-level_safe_sigma}"
PREFIX="${PREFIX:-go2_scratch}"
TASK="${TASK:-stairs}"                  # stairs: feet only (as in the final policies)
prev=""
for level in "${LEVELS[@]}"; do
    name="${PREFIX}_${level}_run0"
    echo "=== $name from ${prev:-scratch}  $METHOD  $TASK  lr $LR  ($(date)) ==="
    rm -rf "checks_stairs/checkpoint_${name}"
    ckpt=()
    [[ -n "$prev" ]] && ckpt=(--checkpoint_folder "checks_stairs/checkpoint_${prev}")
    python3 -m training.train --robot go2 --method "$METHOD" --task_name "$TASK" \
        --num_envs 4096 --batch_size 1024 --num_minibatches 32 --index "$name" --learning_rate "$LR" \
        --terrain_file "terrains/${level}.npy" --num_timesteps "$STEPS" \
        "${ckpt[@]}" 2>&1 | tee "logs_${name}.txt" || exit 1
    prev="$name"
done
echo "=== finished $(date) ==="
