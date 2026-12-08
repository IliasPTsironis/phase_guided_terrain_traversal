#!/bin/bash
# Resume the full-collision training after a NaN, with a smaller learning rate
# and the NaN guard of robots/joystick_base.py.
#   FROM=go2_full_nature07_run0 LEVELS="nature07 nature10" bash train_full2.sh
#   FROM=go2_full_nature10_run0 LEVELS="nature10" bash train_full2.sh
# FROM is the checkpoint folder (checks_stairs/checkpoint_<FROM>) to start
# from: first clean it with deploy/export_checkpoint.py --prune.
set -o pipefail
export PYTHONUNBUFFERED=1
STEPS="${STEPS:-200_000_000}"
LR="${LR:-1e-4}"
read -ra LEVELS <<< "${LEVELS:-nature07 nature10}"
METHOD="${METHOD:-level_climb}"       # level_full: + minimum trunk height, level_fast: faster commands
PREFIX="${PREFIX:-go2_full2}"
TASK="${TASK:-stairs_full}"
read -ra EXTRA <<< "${EXTRA:-}"            # more train.py arguments, e.g. EXTRA="--discount 0.99"               # stairs_full: full collision model, stairs: feet only
prev="${FROM:?set FROM=<checkpoint name>, e.g. FROM=go2_full_nature07_run0}"
for level in "${LEVELS[@]}"; do
    name="${PREFIX}_${level}_run${RUN:-0}"   # RUN=1 with EXTRA="--seed 1": a second run of the same recipe
    echo "=== $name from $prev  $METHOD  $TASK  lr $LR  ${EXTRA[*]}  ($(date)) ==="
    rm -rf "checks_stairs/checkpoint_${name}"
    python3 -m training.train --robot go2 --method "$METHOD" --task_name "$TASK" \
        --num_envs 4096 --batch_size 1024 --num_minibatches 32 --index "$name" --learning_rate "$LR" \
        --terrain_file "terrains/${level}.npy" --num_timesteps "$STEPS" \
        --checkpoint_folder "checks_stairs/checkpoint_${prev}" "${EXTRA[@]}" 2>&1 | tee "logs_${name}.txt" || exit 1
    prev="$name"
done
echo "=== finished $(date) ==="
