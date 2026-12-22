#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8           # Request 8 CPU cores for dataloading
#SBATCH --mem=32G                   # Request 32GB total memory
#SBATCH --gres=gpu:1                # Request 1 GPU
#SBATCH --time=23:59:00             # Max time limit (fits standard 24h partitions)
#SBATCH --job-name=optuna_tune
#SBATCH --array=1-8%4               # Shards 1-8 on cluster (max 4 concurrent B200s); run shard 0 locally
#SBATCH --output=logs/optuna_%A_%a.out
#SBATCH --error=logs/optuna_%A_%a.err

# ==============================================================================
# SLURM ARRAY SUBMISSION FOR DISTRIBUTED OPTUNA HPO
#
# Matches the 1 local PC + 4x B200 GPU setup:
#   - 27 total trials across 9 shards = 3 trials per shard
#   - Shard 0 runs on the local Windows PC (3 trials)
#   - Shards 1-8 run on SLURM across max 4 concurrent B200s (24 trials in 2 waves)
#
# Usage:
#   sbatch submit_optuna_tuning.sh [SEED] [ARCH] [EXTRA_ARGS...]
#
# Examples:
#   # 0. Pre-build shared RETFound KD cache once before submitting array jobs:
#   sbatch submit_prepare_kd_cache.sh
#
#   # 1. Run Optuna HPO for each architecture (Seed 42):
#   sbatch submit_optuna_tuning.sh 42 sdpa
#   sbatch submit_optuna_tuning.sh 42 mlp
#   sbatch submit_optuna_tuning.sh 42 q2l
#   sbatch submit_optuna_tuning.sh 42 uvit
#
#   # 2. Matching local Windows PC run (shard 0 = 3 trials):
#   python tune_optuna.py --root "data/BRSET" --architecture sdpa \
#       --total-trials 27 --split-total 9 --split-index 0 --wandb-mode online
#
#   # 3. Override W&B mode (e.g. if compute nodes have no internet):
#   sbatch submit_optuna_tuning.sh 42 sdpa --wandb-mode offline
#
#   # 4. Merge PC and SLURM trial_records/ into one summary:
#   python tune_optuna.py --summarize-only \
#       --merge-dirs "<pc_optuna_dir>" "<slurm_optuna_dir>" --output-dir "<merged_dir>"
# ==============================================================================

# 1. Activate Environment
source ~/miniconda/bin/activate brset-camlc

# 2. Ensure logs directory exists
mkdir -p logs

# 3. Setup Seed, Architecture, and Paths
SEED=${1:-42}
ARCH=${2:-sdpa}                      # Options: 'sdpa' (default), 'mlp', 'q2l', 'uvit'
TOTAL_TRIALS=27                      # 27 total trials / 9 shards = 3 trials per shard
SPLIT_TOTAL=9                        # Shard 0 local + shards 1..8 on SLURM
ROOT="${BRSET_ROOT:-/users/sann7128/Graphless-Retinal-Classification/data/BRSET}"
PROJECT="Optuna-Graphless-Multilabel"

ARCH_LOWER=$(echo "$ARCH" | tr '[:upper:]' '[:lower:]')

case "$ARCH_LOWER" in
    sdpa|graph|patient_graph)
        ARCH_NAME="sdpa"
        ;;
    mlp|late_mlp|late_fusion|late_fusion_mlp)
        ARCH_NAME="late_fusion_mlp"
        ;;
    q2l|query2label)
        ARCH_NAME="query2label"
        ;;
    uvit|unified|unified_vit)
        ARCH_NAME="unified_vit"
        ;;
    *)
        ARCH_NAME="$ARCH_LOWER"
        ;;
esac

STUDY_NAME="optuna_${ARCH_NAME}_img_ctx_s${SEED}"
OUTPUT_DIR="${ROOT}/runs/${STUDY_NAME}"
mkdir -p "$OUTPUT_DIR"

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# 4. Run Distributed Optuna HPO (Shards 1 to 8 on SLURM; Shard 0 locally)
python tune_optuna.py \
    --root "$ROOT" \
    --output-dir "$OUTPUT_DIR" \
    --study-name "$STUDY_NAME" \
    --architecture "$ARCH_NAME" \
    --modality img_ctx \
    --image-encoder vit_small_patch16 \
    --image-size 512 \
    --patch-size 16 \
    --batch-size 16 \
    --epochs 35 \
    --early-stopping-patience 0 \
    --pruner none \
    --total-trials $TOTAL_TRIALS \
    --split-total $SPLIT_TOTAL \
    --split-index ${SLURM_ARRAY_TASK_ID:-0} \
    --storage journal \
    --num-workers ${SLURM_CPUS_PER_TASK:-8} \
    --seed $SEED \
    --wandb-project "$PROJECT" \
    --wandb-mode online \
    "${@:3}"
