#!/bin/bash
# Continue training from an existing checkpoint, one stage per terrain.
#   METHOD=level_real TASK=stairs PREFIX=go2_real FROM=go2_d99_nature10_run0 \
#     LEVELS="level10 nature10" EXTRA="--discount 0.99" bash experiments/finetune.sh
# FROM    starting checkpoint (checks_stairs/checkpoint_<FROM>)
# METHOD  configuration in go2/robot_config.py
# TASK    stairs: only the feet collide, stairs_full: full collision model
# LEVELS  terrains, in training order
# RUN     index of the run, for repeated trainings with another seed
# EXTRA   further arguments of training/train.py
# A checkpoint with the same output name is replaced.
cd "$(dirname "$0")/.." || exit 1
set -o pipefail
export PYTHONUNBUFFERED=1
STEPS="${STEPS:-200_000_000}"
LR="${LR:-1e-4}"
read -ra LEVELS <<< "${LEVELS:-nature07 nature10}"
METHOD="${METHOD:-level_climb}"
PREFIX="${PREFIX:-go2_full2}"
TASK="${TASK:-stairs_full}"
read -ra EXTRA <<< "${EXTRA:-}"
prev="${FROM:?set FROM=<checkpoint name>, e.g. FROM=go2_full_nature07_run0}"
for level in "${LEVELS[@]}"; do
    name="${PREFIX}_${level}_run${RUN:-0}"
    echo "=== $name from $prev  $METHOD  $TASK  lr $LR  ${EXTRA[*]}  ($(date)) ==="
    rm -rf "checks_stairs/checkpoint_${name}"
    python3 -m training.train --robot go2 --method "$METHOD" --task_name "$TASK" \
        --num_envs 4096 --batch_size 1024 --num_minibatches 32 --index "$name" --learning_rate "$LR" \
        --terrain_file "terrains/${level}.npy" --num_timesteps "$STEPS" \
        --checkpoint_folder "checks_stairs/checkpoint_${prev}" "${EXTRA[@]}" 2>&1 | tee "logs_${name}.txt" || exit 1
    prev="$name"
done
echo "=== finished $(date) ==="
