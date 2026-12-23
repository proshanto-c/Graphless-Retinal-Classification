#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8           # Request 8 CPU cores for dataloading
#SBATCH --mem=32G                   # Request 32GB total memory
#SBATCH --gres=gpu:1                # Request 1 GPU
#SBATCH --time=23:59:00             # Max time limit (fits standard 24h partitions)
#SBATCH --job-name=multiseed_val
#SBATCH --array=0-9%4               # Core suite: 2 configs x 5 seeds = 10 runs (max 4 concurrent B200s)
#SBATCH --output=logs/multiseed_%A_%a.out
#SBATCH --error=logs/multiseed_%A_%a.err

# ==============================================================================
# SLURM ARRAY SUBMISSION FOR MULTI-SEED 50-EPOCH VALIDATION (OPTUNA-TUNED)
#
# Runs validation-only (no test-set peeking) across 5 seeds: 42 12 3 7 100
# Built-in defaults match merged Optuna winners:
#   - SDPA (Slot 007): 384/6, L3, grid=16, KD=0.5, lr=2.80e-4, bb_lr=8.51e-6
#   - MLP  (Slot 021): 384,   L2,          KD=0.0, lr=3.28e-4, bb_lr=2.06e-5
#
# Usage:
#   sbatch [--array=RANGE] submit_multiseed_validation.sh [SUITE] [EPOCHS] [EXTRA_ARGS...]
#
# Examples:
#   # 1. Core suite (2 tuned configs x 5 seeds = 10 runs, max 4 concurrent B200s):
#   sbatch submit_multiseed_validation.sh core 50
#
#   # 2. All configs including image_only & nopriors ablations (5 x 5 = 25 runs):
#   sbatch --array=0-24%4 submit_multiseed_validation.sh all 50
#
#   # 3. Override W&B mode (e.g. if compute nodes have no internet):
#   sbatch submit_multiseed_validation.sh core 50 --wandb-mode offline
#
#   # 4. Aggregate completed runs into Mean +/- Std & paired seed delta tables:
#   python run_multiseed_validation.py \
#       --root "/users/sann7128/Graphless-Retinal-Classification/data/BRSET" \
#       --suite all --epochs 50 --summarize-only
# ==============================================================================

# 1. Activate Environment
source ~/miniconda/bin/activate brset-camlc

# 2. Ensure logs directory exists
mkdir -p logs

# 3. Setup Suite, Epochs, and Paths
SUITE=${1:-core}                     # Options: 'core' (10 runs), 'ablations' (15), 'all' (25)
EPOCHS=${2:-50}                      # Full cosine schedule, no early stopping
ROOT="${BRSET_ROOT:-/users/sann7128/Graphless-Retinal-Classification/data/BRSET}"
PROJECT="MultiSeed-Graphless-Val"

case "$SUITE" in
    core)
        DEFAULT_SPLITS=10
        ;;
    ablations)
        DEFAULT_SPLITS=15
        ;;
    all)
        DEFAULT_SPLITS=25
        ;;
    *)
        DEFAULT_SPLITS=10
        ;;
esac

SPLIT_TOTAL=${SLURM_ARRAY_TASK_COUNT:-$DEFAULT_SPLITS}

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# 4. Run Multi-Seed Validation Shard
python run_multiseed_validation.py \
    --root "$ROOT" \
    --suite "$SUITE" \
    --epochs $EPOCHS \
    --early-stopping-patience 0 \
    --batch-size 16 \
    --image-size 512 \
    --patch-size 16 \
    --num-workers ${SLURM_CPUS_PER_TASK:-8} \
    --split-total $SPLIT_TOTAL \
    --split-index ${SLURM_ARRAY_TASK_ID:-0} \
    --wandb-project "$PROJECT" \
    --wandb-mode online \
    "${@:3}"

