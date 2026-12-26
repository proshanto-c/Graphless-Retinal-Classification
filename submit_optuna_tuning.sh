#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8           # Request 8 CPU cores for dataloading
#SBATCH --mem=32G                   # Request 32GB total memory
#SBATCH --gres=gpu:1                # Request 1 GPU
#SBATCH --time=23:59:00             # Max time limit (fits 3-trial 100-epoch shards comfortably)
#SBATCH --job-name=optuna_v3
#SBATCH --array=0-17%4              # 54 trials across 18 shards (3 trials/shard, max 4 concurrent B200s)
#SBATCH --output=logs/optuna_v3_%A_%a.out
#SBATCH --error=logs/optuna_v3_%A_%a.err

# ==============================================================================
# SLURM ARRAY SUBMISSION FOR DISTRIBUTED OPTUNA HPO v3 (54 TRIALS, 100 EPOCHS)
#
# v3 upgrades (informed by v2 216-trial results & legacy GAT paper):
#   - 100 full epochs (no early stopping, no pruning; best val checkpoint used)
#   - lr_schedule in {cosine, constant}, warmup_epochs in {5, 10}
#   - backbone_lr [5e-7, 5e-5], weight_decay [0.01, 0.20], ema up to 0.998
#   - drop_path_rate in {0.05..0.30}, kd_feat_weight in {0.0, 0.2, 0.5}
#   - Equal-cardinality depth ranges: {3,4,5} (sdpa) vs {1,2,3} (q2l/mlp)
#   - Focused graph_grid_size {8, 16}, prior_init_scale {0.0, 0.25, 0.5},
#     fusion_start_layer {0, 3, 6}, ffn_mult=2 fixed
#   - Anchors seeded with each architecture's exact v2 winner (Slot 0)
#   - Separate study dir optuna_v3_<arch>_img_ctx_ep100_s<seed>
#
# Usage:
#   sbatch [--array=RANGE] submit_optuna_tuning.sh [SEED] [ARCH] [EXTRA_ARGS...]
#
# Examples:
#   # 1. Queue all 4 architectures sequentially across 4x B200s (~88h unattended):
#   J1=$(sbatch --parsable submit_optuna_tuning.sh 42 sdpa)
#   J2=$(sbatch --parsable --dependency=afterany:$J1 submit_optuna_tuning.sh 42 mlp)
#   J3=$(sbatch --parsable --dependency=afterany:$J2 submit_optuna_tuning.sh 42 q2l)
#   J4=$(sbatch --parsable --dependency=afterany:$J3 submit_optuna_tuning.sh 42 uvit)
#
#   # 2. Override W&B mode (e.g. if compute nodes have no internet):
#   sbatch submit_optuna_tuning.sh 42 sdpa --wandb-mode offline
# ==============================================================================

# 1. Activate Environment
source ~/miniconda/bin/activate brset-camlc

# 2. Ensure logs directory exists
mkdir -p logs

# 3. Setup Seed, Architecture, and Paths
SEED=${1:-42}
ARCH=${2:-sdpa}                      # Options: 'sdpa' (default), 'mlp', 'q2l', 'uvit'
TOTAL_TRIALS=54                      # 54 total trials / 18 shards = 3 trials per shard
SPLIT_TOTAL=18
EPOCHS=100                           # Full 100-epoch schedule, no early stopping
ROOT="${BRSET_ROOT:-/users/sann7128/Graphless-Retinal-Classification/data/BRSET}"
PROJECT="Optuna-Graphless-Multilabel-v3"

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

STUDY_NAME="optuna_v3_${ARCH_NAME}_img_ctx_ep${EPOCHS}_s${SEED}"
OUTPUT_DIR="${ROOT}/runs/${STUDY_NAME}"
mkdir -p "$OUTPUT_DIR"

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# 4. Run Distributed Optuna HPO v3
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
    --epochs $EPOCHS \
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
