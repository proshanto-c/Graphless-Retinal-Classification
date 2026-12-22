#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8           # Request 8 CPU cores for dataloading
#SBATCH --mem=32G                   # Request 32GB total memory
#SBATCH --gres=gpu:1                # Request 1 GPU
#SBATCH --time=01:00:00             # Short job to build the shared KD cache once
#SBATCH --job-name=prep_kd_cache
#SBATCH --output=logs/prep_kd_cache_%j.out
#SBATCH --error=logs/prep_kd_cache_%j.err

# ==============================================================================
# ONE-TIME SLURM JOB TO PRE-BUILD SHARED RETFOUND RAW FEATURE KD CACHE
#
# Run this once before submitting submit_optuna_tuning.sh array jobs so
# parallel workers do not race to download/extract RETFound_MAE features.
#
# Usage:
#   sbatch submit_prepare_kd_cache.sh [EXTRA_ARGS...]
# ==============================================================================

# 1. Activate Environment
source ~/miniconda/bin/activate brset-camlc

# 2. Ensure logs directory exists
mkdir -p logs

# 3. Setup Paths
ROOT="${BRSET_ROOT:-/users/sann7128/Graphless-Retinal-Classification/data/BRSET}"

# 4. Pre-build Shared RETFound Raw Feature KD Cache
python tune_optuna.py \
    --root "$ROOT" \
    --image-encoder vit_small_patch16 \
    --image-size 512 \
    --patch-size 16 \
    --teacher-model retfound_mae \
    --teacher-image-size 224 \
    --teacher-spatial-grid 4 \
    --num-workers ${SLURM_CPUS_PER_TASK:-8} \
    --prepare-cache-only \
    "$@"

