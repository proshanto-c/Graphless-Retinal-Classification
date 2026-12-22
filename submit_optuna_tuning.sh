#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=23:59:00
#SBATCH --job-name=optuna_tune
#SBATCH --array=1-8%4
#SBATCH --output=logs/optuna_%A_%a.out
#SBATCH --error=logs/optuna_%A_%a.err

# ==============================================================================
# Distributed Optuna HPO SLURM Array Script (pairs with local Windows PC runs)
#
# Usage:
#   sbatch [--array=RANGE] submit_optuna_tuning.sh [ARCH] [TOTAL_TRIALS] [SPLIT_TOTAL] [SEED] [EXTRA_ARGS...]
#
# Defaults (1 local PC + 4x B200 GPUs):
#   ARCH=sdpa  TOTAL_TRIALS=27  SPLIT_TOTAL=9  SEED=42
#
# Typical PC + SLURM Split Workflow (27 total trials across 9 shards = 3 trials/shard):
#   1. On SLURM, pre-build the shared RETFound KD cache once (prevents parallel HF downloads):
#        python tune_optuna.py --root "$BRSET_ROOT" --prepare-cache-only
#   2. On local PC (runs shard 0 = 3 trials):
#        python tune_optuna.py --root "data/BRSET" --architecture sdpa \
#          --total-trials 27 --split-total 9 --split-index 0 --wandb-mode online
#   3. On SLURM (runs shards 1..8 = 24 trials across 4 concurrent B200s in 2 waves):
#        sbatch --array=1-8%4 submit_optuna_tuning.sh sdpa 27 9 42 --wandb-mode online
#   4. Repeat for equal-budget matched baseline:
#        sbatch --array=1-8%4 submit_optuna_tuning.sh late_fusion_mlp 27 9 42 --wandb-mode online
#   5. After syncing PC/SLURM `trial_records/` folders together, merge into one summary:
#        python tune_optuna.py --summarize-only \
#          --merge-dirs "<pc_optuna_dir>" "<slurm_optuna_dir>" --output-dir "<merged_dir>"
#
# Environment variable overrides:
#   BRSET_ROOT  CONDA_ENV  MODALITY  EPOCHS  PATIENCE  BATCH_SIZE  IMAGE_SIZE  WANDB_MODE  STUDY_NAME
# ==============================================================================

set -euo pipefail

CONDA_ENV="${CONDA_ENV:-brset-camlc}"
BRSET_ROOT="${BRSET_ROOT:-/users/sann7128/ca-mlc-refactor/data/BRSET}"

ARCH="${1:-sdpa}"
TOTAL_TRIALS="${2:-27}"
SPLIT_TOTAL="${3:-9}"
SEED="${4:-42}"
shift $(( $# >= 4 ? 4 : $# ))

MODALITY="${MODALITY:-img_ctx}"
EPOCHS="${EPOCHS:-35}"
PATIENCE="${PATIENCE:-10}"
BATCH_SIZE="${BATCH_SIZE:-16}"
IMAGE_SIZE="${IMAGE_SIZE:-512}"
WANDB_MODE="${WANDB_MODE:-disabled}"
STUDY_NAME="${STUDY_NAME:-optuna_${ARCH}_${MODALITY}_s${SEED}}"
OUTPUT_DIR="${OUTPUT_DIR:-${BRSET_ROOT}/runs/${STUDY_NAME}}"

# Activate Conda environment
if [ -f "$HOME/miniconda/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$HOME/miniconda/bin/activate" "$CONDA_ENV"
elif [ -f "$HOME/miniconda3/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$HOME/miniconda3/bin/activate" "$CONDA_ENV"
fi

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

mkdir -p logs "$OUTPUT_DIR"

echo "==================================================================="
echo "SLURM OPTUNA WORKER: job=${SLURM_JOB_ID:-local} task=${SLURM_ARRAY_TASK_ID:-0}/${SPLIT_TOTAL}"
echo "Arch=${ARCH} | Modality=${MODALITY} | TotalTrials=${TOTAL_TRIALS} | Seed=${SEED}"
echo "Root=${BRSET_ROOT}"
echo "Output=${OUTPUT_DIR}"
echo "==================================================================="

python tune_optuna.py \
    --root "$BRSET_ROOT" \
    --output-dir "$OUTPUT_DIR" \
    --study-name "$STUDY_NAME" \
    --architecture "$ARCH" \
    --modality "$MODALITY" \
    --image-encoder vit_small_patch16 \
    --image-size "$IMAGE_SIZE" \
    --patch-size 16 \
    --batch-size "$BATCH_SIZE" \
    --epochs "$EPOCHS" \
    --early-stopping-patience "$PATIENCE" \
    --total-trials "$TOTAL_TRIALS" \
    --split-total "$SPLIT_TOTAL" \
    --split-index "${SLURM_ARRAY_TASK_ID:-0}" \
    --storage journal \
    --num-workers "${SLURM_CPUS_PER_TASK:-8}" \
    --seed "$SEED" \
    --wandb-mode "$WANDB_MODE" \
    "$@"

