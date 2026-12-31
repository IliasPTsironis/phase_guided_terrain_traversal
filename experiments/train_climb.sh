#!/bin/bash
# Fine-tuning of the level policy for climbing (level_climb_config), starting
# from the trained go2_level_level13_run0 checkpoint, on the random "natural"
# rough terrain of terrain/nature_terrain.py: steps up to 7 cm, then up to 10 cm.
# The terrains are produced with:
#   python terrain/nature_terrain.py --height 0.07 --seed 1 --out terrains/nature07.npy
#   python terrain/nature_terrain.py --height 0.10 --seed 0 --out terrains/nature10.npy
# Usage (from any folder):  bash experiments/train_climb.sh [steps_per_level]
cd "$(dirname "$0")/.." || exit 1
set -o pipefail
STEPS="${1:-200_000_000}"
LEVELS=("nature07" "nature10")
prev="go2_level_level13_run0"
for level in "${LEVELS[@]}"; do
    name="go2_climb_${level}_run0"
    echo "=== $name  ($(date)) ==="
    rm -rf "checks_stairs/checkpoint_${name}"
    python3 -m training.train --robot go2 --method level_climb --num_envs 4096 --batch_size 1024 --num_minibatches 32 --index "$name" \
        --terrain_file "terrains/${level}.npy" --num_timesteps "$STEPS" \
        --checkpoint_folder "checks_stairs/checkpoint_${prev}" 2>&1 | tee "logs_${name}.txt" || exit 1
    prev="$name"
done
echo "=== finished $(date) ==="
