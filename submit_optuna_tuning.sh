#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8           # Request 8 CPU cores for dataloading
#SBATCH --mem=32G                   # Request 32GB total memory
#SBATCH --gres=gpu:1                # Request 1 GPU
#SBATCH --time=23:59:00             # Max time limit (fits standard 24h partitions)
#SBATCH --job-name=optuna_v2
#SBATCH --array=0-17%4              # 54 trials across 18 shards (3 trials/shard, max 4 concurrent B200s)
#SBATCH --output=logs/optuna_v2_%A_%a.out
#SBATCH --error=logs/optuna_v2_%A_%a.err

# ==============================================================================
# SLURM ARRAY SUBMISSION FOR DISTRIBUTED OPTUNA HPO v2 (54 TRIALS, 50 EPOCHS)
#
# v2 upgrades:
#   - constant_liar=True + per-shard sampler seed (eliminates duplicate trials)
#   - 50 full epochs (no early stopping, no pruning; best val checkpoint used)
#   - Extended backbone_lr [2e-6, 8e-5], dropout [0.10, 0.45], drop_path up to 0.25
#   - graph_grid_size in {4, 8, 16} (sdpa/q2l), ffn_mult in {2, 4} (sdpa/mlp/q2l),
#     prior_init_scale in {0.0, 0.5, 1.0} (sdpa/uvit)
#   - Separate study dir optuna_v2_<arch>_img_ctx_ep50_s<seed> (won't touch v1)
#
# Usage:
#   sbatch [--array=RANGE] submit_optuna_tuning.sh [SEED] [ARCH] [EXTRA_ARGS...]
#
# Examples:
#   # 1. Run all 4 architectures on the 4x B200 cluster (54 unique trials each):
#   sbatch submit_optuna_tuning.sh 42 sdpa
#   sbatch submit_optuna_tuning.sh 42 mlp
#   sbatch submit_optuna_tuning.sh 42 q2l
#   sbatch submit_optuna_tuning.sh 42 uvit
#
#   # 2. Optional: split shard 0 to local Windows PC (3 trials) + 1-17 on SLURM:
#   sbatch --array=1-17%4 submit_optuna_tuning.sh 42 sdpa
#   python tune_optuna.py --root "data/BRSET" --architecture sdpa \
#       --total-trials 54 --split-total 18 --split-index 0 --epochs 50 \
#       --early-stopping-patience 0 --pruner none --wandb-mode online
#
#   # 3. Override W&B mode (e.g. if compute nodes have no internet):
#   sbatch submit_optuna_tuning.sh 42 sdpa --wandb-mode offline
#
#   # 4. Merge PC and SLURM trial_records/ (if split):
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
TOTAL_TRIALS=54                      # 54 total trials / 18 shards = 3 trials per shard
SPLIT_TOTAL=18
EPOCHS=50                            # Full 50-epoch cosine schedule, no early stopping
ROOT="${BRSET_ROOT:-/users/sann7128/Graphless-Retinal-Classification/data/BRSET}"
PROJECT="Optuna-Graphless-Multilabel-v2"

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

STUDY_NAME="optuna_v2_${ARCH_NAME}_img_ctx_ep${EPOCHS}_s${SEED}"
OUTPUT_DIR="${ROOT}/runs/${STUDY_NAME}"
mkdir -p "$OUTPUT_DIR"

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# 4. Run Distributed Optuna HPO v2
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
