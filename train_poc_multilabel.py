#!/usr/bin/env python3
"""
Proof-of-Concept Training & Evaluation Runner for the Fully-Connected SDPA Multilabel Model.

Uses the exact same:
  - Stratified Splits: image_train_12.csv, image_validation_12.csv, image_evaluation_12.csv
  - Patient Context: 25 patient variables (5 base clinical fields + top-20 comorbidities)
  - Targets: All 7 retinal conditions simultaneously (multilabel)
  - Spatial Grid: 512x512 fundus images -> ResNet-50 16x16 = 256 patch tokens
  - Hyperparameters: hidden_dim=512, dropout=0.15, lr=1e-4, num_layers=3, heads=2,
                     epochs=150, batch_size=32, AdamW + LinearLR warmup, BCEWithLogitsLoss
                     with sqrt positive-class weighting and log-prior output bias initialization.

Usage Examples:
  # Default full PoC run on local/cluster BRSET data:
  python train_poc_multilabel.py --root "data/BRSET"

  # Quick 5-epoch smoke run on GPU/CPU:
  python train_poc_multilabel.py --root "data/BRSET" --epochs 5 --num-workers 4

  # Re-evaluate an existing best checkpoint without retraining:
  python train_poc_multilabel.py --root "data/BRSET" --eval-only
"""

import argparse
import math
import os
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

try:
    import wandb
except ImportError:
    wandb = None

from data_functions.BRSETGraphDataset import BRSETGraphDataset
from gnn.patientgraphmodel import (
    LateFusionModel,
    PatientGraphModel,
    Query2LabelModel,
    UnifiedMultimodalGraphTransformer,
)
from utils.data_functions import LetterboxSquareResize, calculate_positive_weights, create_dataloader
from utils.feature_engineering import (
    fit_demographic_specs,
    infer_demographic_columns,
    preprocess_comorbidities,
)
from utils.logger import finish_wandb_run, start_wandb_run
from utils.metrics import (
    apply_temperature_scaling,
    evaluate_multilabel_predictions,
    find_optimal_thresholds,
    fit_temperature_scaling,
)
from utils.train_functions import ModelEMA, graph_epoch
from utils.util_functions import (
    autocast_context,
    make_grad_scaler,
    print_runtime,
    select_device,
    set_seed,
    write_json,
)


MULTILABEL_TARGETS = [
    "increased_cup_disc",
    "drusens",
    "diabetic_retinopathy",
    "macular_edema",
    "scar",
    "amd",
    "myopic_fundus",
]


def parse_args(args: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Proof-of-concept multilabel training & evaluation for the fully-connected SDPA model."
    )
    p.add_argument("--root", type=Path, required=True, help="Dataset root directory.")
    p.add_argument("--prepared-dir", type=Path, default=None, help="Directory containing split manifests (default: <root>/prepared).")
    p.add_argument("--image-dir", type=Path, default=None, help="Directory containing fundus images (defaults to <root>/fundus_photos_<size> or <root>/fundus_photos when image_size > 512, else <root>/fundus_photos_512).")
    p.add_argument("--train-manifest", type=str, default="image_train_12.csv")
    p.add_argument("--validation-manifest", type=str, default="image_validation_12.csv")
    p.add_argument("--test-manifest", type=str, default="image_evaluation_12.csv")
    p.add_argument("--output-dir", type=Path, default=None, help="Output directory for checkpoints & metrics.")
    p.add_argument("--eval-test", action="store_true", help="Evaluate on the held-out test split after training (skipped by default during training unless --eval-test or --eval-only is passed).")
    p.add_argument("--skip-test", action="store_true", help="Force-skip evaluation on the held-out test split even under --eval-only or --eval-test.")
    p.add_argument("--eval-only", action="store_true", help="Skip training and evaluate the saved best checkpoint.")

    # Architecture, SDPA Ablations, Modality & Vision Patchification
    p.add_argument("--architecture", type=str, default="sdpa", choices=["sdpa", "late_fusion_mlp", "query2label", "unified_vit"], help="Multimodal model architecture ('sdpa', matched 'late_fusion_mlp', 'query2label', or 'unified_vit' L-layer multimodal graph transformer).")
    p.add_argument("--fusion-start-layer", type=int, default=0, help="First ViT block where clinical/label tokens enter unified_vit (0 = all layers, e.g. 9 = final 3 blocks).")
    p.add_argument("--label-only-final", action=argparse.BooleanOptionalAction, default=True, help="Query only label tokens in the final SDPA layer (use --no-label-only-final for full N^2 last layer).")
    p.add_argument("--edge-type-bias", action=argparse.BooleanOptionalAction, default=True, help="Enable learnable pairwise node-type attention bias in SDPA layers.")
    p.add_argument("--gaussian-bias", action=argparse.BooleanOptionalAction, default=True, help="Enable 2D Gaussian spatial patch prior in SDPA layers.")
    p.add_argument("--demo-corr", action=argparse.BooleanOptionalAction, default=True, help="Enable clinical variable association matrix prior in SDPA layers.")
    p.add_argument("--label-corr", action=argparse.BooleanOptionalAction, default=True, help="Enable label Pearson correlation matrix prior in SDPA layers.")
    p.add_argument("--modality", type=str, default="img_ctx", choices=["img_ctx", "image_only", "ctx_only"])
    p.add_argument("--image-encoder", type=str, default="conv_stem", choices=["conv_stem", "vit_patchify", "retfound_mae", "vit_small_patch16"])
    p.add_argument("--image-size", type=int, default=None, help="Input spatial size (defaults to 384 for retfound_mae, 512 otherwise).")
    p.add_argument("--patch-size", type=int, default=None, help="Patch grid stride (defaults to 16 for retfound_mae/vit_small_patch16, 32 otherwise).")
    p.add_argument("--graph-grid-size", type=int, default=None, help="Optional pooled patch grid side length fed to sdpa/query2label (e.g. 8 for 8x8=64 or 16 for 16x16=256 nodes). None keeps native image_size/patch_size.")

    # Previous Multilabel Hyperparameters
    p.add_argument("--hidden-dim", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--backbone-lr", type=float, default=None, help="Optional LR for pretrained ViT backbone (defaults to 0.1*lr for retfound_mae, 0.3*lr for vit_small_patch16).")
    p.add_argument("--freeze-backbone", action="store_true", help="Freeze pretrained ViT backbone weights.")
    p.add_argument("--grad-checkpointing", action="store_true", help="Enable gradient checkpointing in pretrained ViT backbone (auto-enabled for retfound_mae when image_size > 224 and vit_small_patch16 when image_size > 512).")
    p.add_argument("--aspect-preserve", action=argparse.BooleanOptionalAction, default=None, help="Preserve aspect ratio via centered black letterbox padding before resizing (auto-enabled when image_size > 512, disabled for <= 512 unless set).")
    p.add_argument("--drop-path-rate", type=float, default=0.0, help="Stochastic depth DropPath rate for pretrained ViT backbones (e.g. 0.1).")
    p.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay (e.g. 0.05 for stronger ViT regularization; 1D norms/biases/pos_embed are exempted).")
    p.add_argument("--fundus-aug", action="store_true", help="Enable pixel-aligned fundus augmentations (ColorJitter, mild GaussianBlur, RandomErasing) compatible with cached spatial KD.")
    p.add_argument("--hflip", action=argparse.BooleanOptionalAction, default=True, help="Enable synchronized horizontal flip (OD<->OS) during training (use --no-hflip to disable).")
    p.add_argument("--ema-decay", type=float, default=0.0, help="Optional EMA decay for model weights (e.g. 0.995; 0 disables).")
    p.add_argument("--max-grad-norm", type=float, default=None, help="Optional gradient norm clip (defaults to 1.0 for pretrained ViT encoders, disabled otherwise).")
    p.add_argument("--num-layers", type=int, default=3)
    p.add_argument("--heads", type=int, default=2)
    p.add_argument("--ffn-mult", type=int, default=2, help="FFN / MLP width multiplier (e.g. 2 or 4) for sdpa, query2label, and late_fusion_mlp.")
    p.add_argument("--prior-init-scale", type=float, default=None, help="Initial per-head scale for structural graph priors (defaults to 1.0 for sdpa, 0.0 for unified_vit).")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch-size", type=int, default=32)

    # Knowledge Distillation & Scheduling
    p.add_argument("--teacher-checkpoint", type=Path, default=None, help="Optional fine-tuned teacher checkpoint (.pt) for knowledge distillation.")
    p.add_argument("--teacher-model", type=str, default=None, choices=["retfound_mae"], help="Optional stock pretrained teacher model (no local checkpoint required) for feature distillation.")
    p.add_argument("--teacher-image-size", type=int, default=224, help="Input resolution for stock pretrained --teacher-model feature extraction (default: 224).")
    p.add_argument("--teacher-spatial-grid", type=int, default=4, help="Pooled spatial grid size for raw teacher feature distillation (default: 4 -> 4x4 regions).")
    p.add_argument("--teacher-cache-path", type=Path, default=None, help="Optional path to save/load precomputed teacher distillation cache.")
    p.add_argument("--kd-alpha", type=float, default=0.5, help="Weight on teacher soft-logit distillation loss vs hard BCE loss (--teacher-checkpoint).")
    p.add_argument("--kd-temp", type=float, default=2.0, help="Distillation temperature for teacher/student logits (--teacher-checkpoint).")
    p.add_argument("--kd-feat-weight", type=float, default=None, help="Feature cosine alignment weight (defaults to 0.5 for --teacher-model, 0.2 for --teacher-checkpoint).")
    p.add_argument("--lr-schedule", type=str, default=None, choices=["linear", "constant", "cosine"], help="LR schedule after warmup ('constant'/'linear' holds peak LR constant after linear warmup; defaults to 'cosine' with KD/vit_small_patch16, else 'linear').")
    p.add_argument("--warmup-epochs", type=int, default=None, help="Number of warmup epochs (defaults to min(5, max(1, epochs//10)) for cosine, else max(1, int(0.1*epochs))).")
    p.add_argument("--early-stopping-patience", type=int, default=0, help="Stop training after this many epochs without Val Macro-AUPRC improvement (0 disables).")

    # Runtime & Evaluation
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--compile", action="store_true", help="Compile model with torch.compile on non-Windows hosts.")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--threshold-step", type=float, default=0.001)
    p.add_argument("--num-workers", type=int, default=8)

    # W&B Logging (disabled by default for standalone PoC runs)
    p.add_argument("--wandb-project", type=str, default="PoC-Graphless-Multilabel")
    p.add_argument("--wandb-run-name", type=str, default=None, help="Optional W&B run name override.")
    p.add_argument("--wandb-entity", type=str, default=None)
    p.add_argument("--wandb-mode", type=str, default="disabled", choices=["online", "offline", "disabled"])

    return p.parse_args(args)


def format_per_label_table(df: pd.DataFrame, title: str) -> str:
    """Formats per-label evaluation metrics into a clean summary table."""
    lines = [
        f"\n--- {title} ---",
        f"{'Label':<24} {'AUPRC':<8} {'AUROC':<8} {'F1':<8} {'Bal_Acc':<9} {'Prec':<8} {'Rec':<8} {'ECE':<8} {'Brier':<8} {'Thresh':<8}",
        "-" * 107,
    ]
    for _, r in df.iterrows():
        lbl = str(r["label"])
        auprc_val = float(r.get("auprc", float("nan")))
        auroc_val = float(r.get("auroc", float("nan")))
        f1_val = float(r.get("f1", float("nan")))
        bal_acc_val = float(r.get("balanced_accuracy", float("nan")))
        prec_val = float(r.get("precision", float("nan")))
        rec_val = float(r.get("recall", float("nan")))
        ece_val = float(r.get("ece", float("nan")))
        brier_val = float(r.get("brier", float("nan")))
        thresh_val = float(r.get("threshold", float("nan")))

        fmt = lambda v: f"{v:.4f}" if not math.isnan(v) else "N/A"
        lines.append(
            f"{lbl:<24} {fmt(auprc_val):<8} {fmt(auroc_val):<8} {fmt(f1_val):<8} "
            f"{fmt(bal_acc_val):<9} {fmt(prec_val):<8} {fmt(rec_val):<8} {fmt(ece_val):<8} {fmt(brier_val):<8} {fmt(thresh_val):<8}"
        )
    lines.append("-" * 107)
    return "\n".join(lines)


def build_per_label_dict(metrics_df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    per_label: Dict[str, Dict[str, Any]] = {}
    for _, r in metrics_df.iterrows():
        lbl = str(r["label"])
        per_label[lbl] = {
            "AUPRC": float(r["auprc"]),
            "AUROC": float(r["auroc"]),
            "F1": float(r["f1"]),
            "Accuracy": float(r["accuracy"]),
            "Balanced_Accuracy": float(r["balanced_accuracy"]),
            "Precision": float(r["precision"]),
            "Recall": float(r["recall"]),
            "ECE": float(r.get("ece", float("nan"))),
            "Brier": float(r.get("brier", float("nan"))),
            "Optimal_Threshold": float(r["threshold"]),
            "TP": int(r["tp"]),
            "TN": int(r["tn"]),
            "FP": int(r["fp"]),
            "FN": int(r["fn"]),
        }
    return per_label


def build_or_load_teacher_cache(
    teacher_ckpt_path: Path,
    cache_path: Path,
    train_frame: pd.DataFrame,
    image_dir: Path,
    demo_columns: Any,
    demo_specs: Any,
    demo_corr_matrix: Optional[torch.Tensor],
    label_corr_matrix: Optional[torch.Tensor],
    use_context_default: bool,
    use_image_default: bool,
    device: torch.device,
    amp_enabled: bool,
    worker_count: int,
    seed: int,
) -> Dict[str, Any]:
    """Precomputes or loads view-aligned (original + hflipped) teacher logits and label embeddings."""
    expected_ids = [str(x) for x in train_frame["image_id"].tolist()]
    if cache_path.exists():
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
        if (
            len(cache.get("logits_orig", [])) == len(train_frame)
            and cache.get("image_ids") == expected_ids
        ):
            print(f"--> Loaded cached teacher distillation targets from {cache_path} ({len(expected_ids)} samples).")
            return cache
        print(f"--> Existing teacher cache {cache_path} did not match current split; recomputing.")

    if not teacher_ckpt_path.exists():
        raise FileNotFoundError(f"Teacher checkpoint not found: {teacher_ckpt_path}")

    print(f"--> Precomputing teacher distillation targets from {teacher_ckpt_path}...")
    ckpt = torch.load(teacher_ckpt_path, map_location=device, weights_only=False)
    t_cfg = ckpt.get("hyperparameters", {})
    t_encoder = t_cfg.get("image_encoder", "retfound_mae")
    t_img_size = int(t_cfg.get("image_size", 384))
    t_patch_size = int(t_cfg.get("patch_size", 16))
    t_use_ctx = bool(t_cfg.get("use_context", use_context_default))
    t_use_img = bool(t_cfg.get("use_image_features", use_image_default))

    if "norm_mean" in t_cfg and "norm_std" in t_cfg:
        t_mean, t_std = t_cfg["norm_mean"], t_cfg["norm_std"]
    elif t_encoder == "retfound_mae":
        t_mean, t_std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    else:
        t_mean, t_std = [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]

    teacher = PatientGraphModel(
        num_labels=len(MULTILABEL_TARGETS),
        demographic_specs=demo_specs,
        hidden_dim=int(t_cfg.get("hidden_dim", 512)),
        num_layers=int(t_cfg.get("num_layers", 3)),
        dropout=float(t_cfg.get("dropout", 0.15)),
        heads=int(t_cfg.get("heads", 2)),
        use_context=t_use_ctx,
        use_image_features=t_use_img,
        image_size=t_img_size,
        patch_size=t_patch_size,
        image_encoder=t_encoder,
        demo_corr_matrix=demo_corr_matrix,
        label_corr_matrix=label_corr_matrix,
        pretrained_encoder=False,
    ).to(device)
    teacher.load_state_dict(ckpt["model_state_dict"], strict=True)
    teacher.eval()

    base_tf = transforms.Compose([
        transforms.Resize((t_img_size, t_img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=t_mean, std=t_std),
    ])

    def _collect(always_flip: bool, label: str) -> tuple[torch.Tensor, torch.Tensor]:
        ds = BRSETGraphDataset(
            data=train_frame,
            image_dir=image_dir,
            target_cols=MULTILABEL_TARGETS,
            demo_cols=demo_columns,
            demo_specs=demo_specs,
            image_size=t_img_size,
            patch_size=t_patch_size,
            prediction_level="image",
            train_frame=train_frame,
            label_corr_matrix=label_corr_matrix,
            demo_corr_matrix=demo_corr_matrix,
            validate_paths=False,
            transform=base_tf if t_use_img else None,
            load_images=t_use_img,
            always_hflip=always_flip,
        )
        loader = create_dataloader(
            dataset=ds,
            batch_size=16,
            shuffle=False,
            num_workers=worker_count,
            pin_memory=(device.type == "cuda"),
            seed=seed,
            is_graph=True,
        )
        logits_chunks, emb_chunks = [], []
        with torch.no_grad():
            for batch in loader:
                batch_dev = {
                    k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()
                }
                with autocast_context(amp_enabled):
                    lg, emb = teacher(batch_dev, return_label_embeddings=True)
                logits_chunks.append(lg.float().cpu())
                emb_chunks.append(emb.half().cpu())
        print(f"    Collected teacher {label} targets ({len(ds)} samples).")
        return torch.cat(logits_chunks, dim=0), torch.cat(emb_chunks, dim=0)

    logits_orig, emb_orig = _collect(False, "orig")
    logits_flip, emb_flip = _collect(True, "flip")

    teacher_epoch = int(ckpt.get("epoch", -1))
    del teacher, ckpt
    if device.type == "cuda":
        torch.cuda.empty_cache()

    cache = {
        "mode": "checkpoint",
        "image_ids": expected_ids,
        "teacher_checkpoint": str(teacher_ckpt_path),
        "teacher_epoch": teacher_epoch,
        "logits_orig": logits_orig,
        "logits_flip": logits_flip,
        "label_emb_orig": emb_orig,
        "label_emb_flip": emb_flip,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, cache_path)
    print(f"--> Saved teacher distillation cache to {cache_path}.")
    return cache


def build_or_load_raw_teacher_cache(
    teacher_model_name: str,
    teacher_img_size: int,
    spatial_grid: int,
    cache_path: Path,
    train_frame: pd.DataFrame,
    image_dir: Path,
    demo_columns: Any,
    demo_specs: Any,
    demo_corr_matrix: Optional[torch.Tensor],
    label_corr_matrix: Optional[torch.Tensor],
    device: torch.device,
    amp_enabled: bool,
    worker_count: int,
    seed: int,
    aspect_preserve: bool = False,
) -> Dict[str, Any]:
    """Precomputes or loads global + pooled spatial patch features from stock pretrained RETFound_MAE."""
    if teacher_img_size % 16 != 0:
        raise ValueError(f"--teacher-image-size ({teacher_img_size}) must be divisible by 16 for {teacher_model_name}.")

    expected_ids = [str(x) for x in train_frame["image_id"].tolist()]
    if cache_path.exists():
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
        if (
            cache.get("mode") == "raw_features"
            and len(cache.get("global_orig", [])) == len(train_frame)
            and cache.get("image_ids") == expected_ids
            and cache.get("teacher_image_size") == teacher_img_size
            and cache.get("spatial_grid") == spatial_grid
            and bool(cache.get("aspect_preserve", False)) == bool(aspect_preserve)
        ):
            print(f"--> Loaded cached raw teacher features from {cache_path} ({len(expected_ids)} samples).")
            return cache
        print(f"--> Existing raw teacher cache {cache_path} did not match config/split; recomputing.")

    import timm

    model_id = "hf-hub:bitfount/RETFound_MAE"
    print(f"--> Extracting raw retinal features from stock {model_id} (img_size={teacher_img_size}, grid={spatial_grid}x{spatial_grid})...")
    create_kwargs = dict(
        pretrained=True,
        num_classes=0,
        global_pool="",
        img_size=teacher_img_size,
        dynamic_img_size=True,
    )
    try:
        backbone = timm.create_model(model_id, **create_kwargs)
    except Exception as exc:
        prev_offline = os.environ.get("HF_HUB_OFFLINE")
        os.environ["HF_HUB_OFFLINE"] = "1"
        try:
            backbone = timm.create_model(model_id, **create_kwargs)
        except Exception:
            raise exc
        finally:
            if prev_offline is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_offline

    backbone = backbone.to(device).eval()
    t_mean, t_std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    t_resize = (
        LetterboxSquareResize(teacher_img_size)
        if aspect_preserve
        else transforms.Resize((teacher_img_size, teacher_img_size))
    )
    orig_tf = transforms.Compose([
        t_resize,
        transforms.ToTensor(),
        transforms.Normalize(mean=t_mean, std=t_std),
    ])
    flip_tf = transforms.Compose([
        t_resize,
        transforms.RandomHorizontalFlip(p=1.0),
        transforms.ToTensor(),
        transforms.Normalize(mean=t_mean, std=t_std),
    ])
    t_bs = 32 if teacher_img_size <= 224 else 16

    def _collect(tf: Any, label: str) -> tuple[torch.Tensor, torch.Tensor]:
        ds = BRSETGraphDataset(
            data=train_frame,
            image_dir=image_dir,
            target_cols=MULTILABEL_TARGETS,
            demo_cols=demo_columns,
            demo_specs=demo_specs,
            image_size=teacher_img_size,
            patch_size=16,
            prediction_level="image",
            train_frame=train_frame,
            label_corr_matrix=label_corr_matrix,
            demo_corr_matrix=demo_corr_matrix,
            validate_paths=False,
            transform=tf,
            load_images=True,
        )
        loader = create_dataloader(
            dataset=ds,
            batch_size=t_bs,
            shuffle=False,
            num_workers=worker_count,
            pin_memory=(device.type == "cuda"),
            seed=seed,
            is_graph=True,
        )
        global_chunks, spatial_chunks = [], []
        with torch.no_grad():
            for batch in loader:
                imgs = batch["raw_images"][:, 0].to(device, non_blocking=True)
                with autocast_context(amp_enabled):
                    feats = backbone.forward_features(imgs)
                patch_tokens = feats[:, backbone.num_prefix_tokens :, :].float()
                g_vec = patch_tokens.mean(dim=1)
                grid_hw = int(round(patch_tokens.shape[1] ** 0.5))
                sp_vec = (
                    F.adaptive_avg_pool2d(
                        patch_tokens.transpose(1, 2).reshape(patch_tokens.shape[0], -1, grid_hw, grid_hw),
                        (spatial_grid, spatial_grid),
                    )
                    .flatten(2)
                    .transpose(1, 2)
                )
                global_chunks.append(g_vec.half().cpu())
                spatial_chunks.append(sp_vec.half().cpu())
        print(f"    Collected stock RETFound {label} features ({len(ds)} samples).")
        return torch.cat(global_chunks, dim=0), torch.cat(spatial_chunks, dim=0)

    global_orig, spatial_orig = _collect(orig_tf, "orig")
    global_flip, spatial_flip = _collect(flip_tf, "flip")
    teacher_dim = int(backbone.embed_dim)

    del backbone
    if device.type == "cuda":
        torch.cuda.empty_cache()

    cache = {
        "mode": "raw_features",
        "teacher_model": teacher_model_name,
        "teacher_dim": teacher_dim,
        "teacher_image_size": teacher_img_size,
        "spatial_grid": spatial_grid,
        "aspect_preserve": bool(aspect_preserve),
        "image_ids": expected_ids,
        "global_orig": global_orig,
        "global_flip": global_flip,
        "spatial_orig": spatial_orig,
        "spatial_flip": spatial_flip,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, cache_path)
    print(f"--> Saved raw teacher feature cache to {cache_path}.")
    return cache


def main() -> None:
    args = parse_args()

    use_context = args.modality in ("ctx_only", "img_ctx")
    use_image_features = args.modality in ("image_only", "img_ctx")

    is_pretrained_vit = args.image_encoder in ("retfound_mae", "vit_small_patch16")
    if args.image_size is None:
        args.image_size = 384 if args.image_encoder == "retfound_mae" else 512
    if args.patch_size is None:
        args.patch_size = 16 if is_pretrained_vit else 32
    if is_pretrained_vit:
        if args.patch_size != 16:
            raise ValueError(f"{args.image_encoder} requires patch_size == 16, got {args.patch_size}.")
        if args.image_size % 16 != 0:
            raise ValueError(f"image_size ({args.image_size}) must be divisible by 16 for {args.image_encoder}.")

    if args.teacher_checkpoint is not None and args.teacher_model is not None:
        raise ValueError("Specify either --teacher-checkpoint or --teacher-model, not both.")
    if args.teacher_model is not None and not use_image_features:
        raise ValueError("--teacher-model feature distillation requires image features (use --modality img_ctx or image_only).")
    if args.fusion_start_layer < 0:
        raise ValueError(f"--fusion-start-layer must be >= 0, got {args.fusion_start_layer}.")
    if args.architecture == "unified_vit" and (not use_image_features or args.image_encoder not in ("vit_small_patch16", "retfound_mae")):
        raise ValueError("--architecture unified_vit requires image features (--modality img_ctx or image_only) and a pretrained ViT encoder ('vit_small_patch16' or 'retfound_mae').")
    if args.graph_grid_size is not None and args.architecture == "unified_vit" and args.graph_grid_size != (args.image_size // args.patch_size):
        raise ValueError(
            f"--graph-grid-size ({args.graph_grid_size}) is not supported for unified_vit "
            f"(expected {args.image_size // args.patch_size} or unset)."
        )
    aspect_preserve = bool(args.aspect_preserve) if args.aspect_preserve is not None else (args.image_size > 512)
    grad_checkpointing = bool(
        args.grad_checkpointing
        or (args.image_encoder == "retfound_mae" and args.image_size > 224)
        or (args.image_encoder == "vit_small_patch16" and args.image_size > 512)
    )
    max_grad_norm = args.max_grad_norm if args.max_grad_norm is not None else (1.0 if is_pretrained_vit else None)
    use_kd = (args.teacher_checkpoint is not None) or (args.teacher_model is not None)
    kd_feat_weight = (
        args.kd_feat_weight
        if args.kd_feat_weight is not None
        else (0.5 if args.teacher_model is not None else 0.2)
    )
    lr_schedule = args.lr_schedule or ("cosine" if (use_kd or args.image_encoder == "vit_small_patch16") else "linear")
    warmup_epochs = (
        max(1, args.warmup_epochs)
        if args.warmup_epochs is not None
        else (min(5, max(1, args.epochs // 10)) if lr_schedule == "cosine" else max(1, int(0.1 * args.epochs)))
    )

    root = args.root.expanduser().resolve()
    prepared_dir = (args.prepared_dir or (root / "prepared")).expanduser().resolve()
    if args.image_dir is not None:
        image_dir = args.image_dir.expanduser().resolve()
    elif args.image_size > 512:
        sized_dir = root / f"fundus_photos_{args.image_size}"
        image_dir = (sized_dir if sized_dir.is_dir() else (root / "fundus_photos")).resolve()
    else:
        image_dir = (root / "fundus_photos_512").resolve()

    lb_suffix = "_lb" if aspect_preserve else ""
    has_reg = (
        args.drop_path_rate > 0.0
        or args.fundus_aug
        or args.ema_decay > 0.0
        or abs(args.weight_decay - 0.01) > 1e-12
    )
    reg_suffix = "_reg" if has_reg else ""
    hflip_suffix = "" if args.hflip else "_nohflip"
    if args.teacher_model is not None:
        kd_suffix = f"_kd_raw_{args.teacher_model}"
    elif args.teacher_checkpoint is not None:
        kd_suffix = "_kd"
    else:
        kd_suffix = ""
    has_graph_priors = args.architecture in ("sdpa", "unified_vit")
    ablation_tags = []
    if (
        use_image_features
        and args.architecture in ("sdpa", "query2label")
        and args.graph_grid_size is not None
        and args.graph_grid_size != (args.image_size // args.patch_size)
    ):
        ablation_tags.append(f"g{args.graph_grid_size}")
    if has_graph_priors:
        if args.architecture == "unified_vit" and args.fusion_start_layer > 0:
            ablation_tags.append(f"f{args.fusion_start_layer}")
        if not args.label_only_final:
            ablation_tags.append("nolof")
        if (
            not args.edge_type_bias
            and not args.gaussian_bias
            and not args.demo_corr
            and not args.label_corr
        ):
            ablation_tags.append("nopriors")
        else:
            if not args.edge_type_bias:
                ablation_tags.append("noetb")
            if not args.gaussian_bias:
                ablation_tags.append("nogb")
            if not args.demo_corr:
                ablation_tags.append("nodc")
            if not args.label_corr:
                ablation_tags.append("nolc")
    ablation_suffix = ("_" + "_".join(ablation_tags)) if ablation_tags else ""
    arch_slug_map = {
        "sdpa": "sdpa",
        "late_fusion_mlp": "late_mlp",
        "query2label": "q2l",
        "unified_vit": "uvit",
    }
    arch_family_map = {
        "sdpa": "fully_connected_sdpa",
        "late_fusion_mlp": "late_fusion_mlp",
        "query2label": "query2label",
        "unified_vit": "unified_multimodal_vit",
    }
    arch_banner_map = {
        "sdpa": "FULLY-CONNECTED SDPA",
        "late_fusion_mlp": "LATE-FUSION MLP",
        "query2label": "QUERY2LABEL CROSS-ATTENTION",
        "unified_vit": "UNIFIED MULTIMODAL GRAPH TRANSFORMER",
    }
    wandb_group_map = {
        "sdpa": "PoC-Multilabel-SDPA",
        "late_fusion_mlp": "PoC-Multilabel-LateMLP",
        "query2label": "PoC-Multilabel-Query2Label",
        "unified_vit": "PoC-Multilabel-UnifiedViT",
    }
    arch_wandb_prefix_map = {
        "sdpa": "",
        "late_fusion_mlp": "late_mlp_",
        "query2label": "q2l_",
        "unified_vit": "uvit_",
    }
    arch_slug = arch_slug_map[args.architecture]
    arch_family_id = arch_family_map[args.architecture]
    arch_banner = arch_banner_map[args.architecture]
    if use_image_features:
        default_run_dir = (
            f"poc_multilabel_{arch_slug}_{args.image_encoder}_img{args.image_size}_p{args.patch_size}{lb_suffix}{kd_suffix}{reg_suffix}{hflip_suffix}{ablation_suffix}_{args.modality}_{args.seed}"
            if is_pretrained_vit
            else f"poc_multilabel_{arch_slug}_{args.image_encoder}_p{args.patch_size}{lb_suffix}{kd_suffix}{reg_suffix}{hflip_suffix}{ablation_suffix}_{args.modality}_{args.seed}"
        )
    else:
        default_run_dir = f"poc_multilabel_{arch_slug}_ctx_only{reg_suffix}{ablation_suffix}_{args.seed}"
    output_dir = (args.output_dir or (root / "runs" / default_run_dir)).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed, args.deterministic)
    device = select_device(args.device)
    amp_enabled = (not args.no_amp) and device.type == "cuda"

    encoder_banner = args.image_encoder.upper() if use_image_features else "TABULAR_ONLY"
    print_runtime(device)
    print("===================================================================")
    print(f" POC MULTILABEL TRAINING: {arch_banner} + {encoder_banner}")
    print("===================================================================")
    print(f"Architecture: {args.architecture} | Modality: {args.modality} (use_image={use_image_features}, use_context={use_context})")
    if has_graph_priors:
        extra_fs = f", fusion_start_layer={args.fusion_start_layer}" if args.architecture == "unified_vit" else ""
        print(
            f"Graph Structure: label_only_final={args.label_only_final}, edge_type_bias={args.edge_type_bias}, "
            f"gaussian_bias={args.gaussian_bias}, demo_corr={args.demo_corr}, label_corr={args.label_corr}{extra_fs}"
        )
    if use_image_features:
        print(f"Image Encoder: {args.image_encoder} | Image: {args.image_size}x{args.image_size} | Patch: {args.patch_size} | AspectPreserve: {aspect_preserve} | GradCkpt: {grad_checkpointing}")
    else:
        print("Image Encoder: disabled (ctx_only tabular mode)")
    print(f"Regularization: drop_path={args.drop_path_rate}, weight_decay={args.weight_decay}, fundus_aug={args.fundus_aug}, hflip={args.hflip}, ema_decay={args.ema_decay}")
    print(f"Hyperparams: hidden_dim={args.hidden_dim}, dropout={args.dropout}, lr={args.lr}, layers={args.num_layers}, heads={args.heads}")
    print(f"Batch size: {args.batch_size} | Epochs={args.epochs} | AMP={amp_enabled}")
    print(f"Prepared dir: {prepared_dir}")
    print(f"Image dir:    {image_dir}")
    print(f"Output dir:   {output_dir}\n")

    # 1. Load & preprocess splits identically to train_final_models.py
    train_frame = pd.read_csv(prepared_dir / args.train_manifest)
    val_frame = pd.read_csv(prepared_dir / args.validation_manifest)

    train_frame, top_comorb = preprocess_comorbidities(train_frame, top_k=20)
    val_frame, _ = preprocess_comorbidities(val_frame, valid_comorb=top_comorb)

    demo_columns = infer_demographic_columns(train_frame, None, MULTILABEL_TARGETS)
    demo_specs = fit_demographic_specs(train_frame, demo_columns)

    print(f"Inferred {len(demo_columns)} patient context variables: {demo_columns}")
    if len(demo_columns) != 25:
        print(f"Warning: Expected 25 patient variables (5 base clinical + 20 comorbidities), found {len(demo_columns)}.")

    test_manifest_path = prepared_dir / args.test_manifest
    run_test_eval = (not args.skip_test) and (args.eval_test or args.eval_only)
    has_test_split = run_test_eval and test_manifest_path.exists()
    if has_test_split:
        test_frame = pd.read_csv(test_manifest_path)
        test_frame, _ = preprocess_comorbidities(test_frame, valid_comorb=top_comorb)
        for col in demo_columns:
            if col not in test_frame.columns:
                test_frame[col] = 0.0
        print(f"Splits loaded -> Train: {len(train_frame)} | Val: {len(val_frame)} | Test: {len(test_frame)}\n")
    else:
        test_frame = None
        print(f"Splits loaded -> Train: {len(train_frame)} | Val: {len(val_frame)} | Test: skipped\n")

    # 2. Transforms & Datasets
    if args.image_encoder == "retfound_mae":
        mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    else:
        mean, std = [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]

    resize_tf = (
        LetterboxSquareResize(args.image_size)
        if aspect_preserve
        else transforms.Resize((args.image_size, args.image_size))
    )
    train_transform_steps = [resize_tf]
    if args.fundus_aug:
        train_transform_steps.extend([
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.02),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))], p=0.2),
        ])
    train_transform_steps.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    if args.fundus_aug:
        train_transform_steps.append(
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.12), ratio=(0.3, 3.3), value=0.0)
        )
    train_transform = transforms.Compose(train_transform_steps)
    val_transform = transforms.Compose([
        resize_tf,
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    dataset_kwargs = {
        "image_dir": image_dir,
        "target_cols": MULTILABEL_TARGETS,
        "demo_cols": demo_columns,
        "demo_specs": demo_specs,
        "image_size": args.image_size,
        "patch_size": args.patch_size,
        "prediction_level": "image",
        "train_frame": train_frame,
        "load_images": use_image_features,
    }

    train_dataset = BRSETGraphDataset(
        data=train_frame,
        validate_paths=False,
        transform=train_transform if use_image_features else None,
        return_sample_meta=use_kd,
        random_hflip=bool(use_image_features and args.hflip),
        **dataset_kwargs,
    )
    val_dataset = BRSETGraphDataset(
        data=val_frame,
        validate_paths=False,
        transform=val_transform if use_image_features else None,
        **dataset_kwargs,
    )
    test_dataset = (
        BRSETGraphDataset(
            data=test_frame,
            validate_paths=False,
            transform=val_transform if use_image_features else None,
            **dataset_kwargs,
        )
        if test_frame is not None
        else None
    )

    train_targets = np.vstack([s["label_vector"] for s in train_dataset.samples])
    pos_weight = calculate_positive_weights(train_targets).to(device)
    pos_counts = np.maximum(train_targets.sum(axis=0), 1.0)
    neg_counts = np.maximum(train_targets.shape[0] - pos_counts, 1.0)
    adaptive_biases = np.log(pos_counts / neg_counts).astype(np.float32)

    total_samples = len(train_dataset.samples)
    print(f"Target Statistics (Multilabel, {len(MULTILABEL_TARGETS)} labels, {total_samples} training samples):")
    for idx, lbl in enumerate(MULTILABEL_TARGETS):
        p_c = int(pos_counts[idx])
        pct = (p_c / max(total_samples, 1)) * 100.0
        print(f"  • {lbl:<24}: {p_c:5d}/{total_samples} ({pct:5.2f}%) | Pos Wt: {pos_weight[idx].item():.2f} | Prior Bias: {adaptive_biases[idx]:.2f}")
    print()

    worker_count = args.num_workers if use_image_features else min(2, args.num_workers)
    kd_teacher_cache = None
    if use_kd and not args.eval_only:
        if args.teacher_model is not None:
            cache_path = (
                args.teacher_cache_path.expanduser().resolve()
                if args.teacher_cache_path is not None
                else (root / "runs" / f"teacher_cache_raw_{args.teacher_model}_img{args.teacher_image_size}_g{args.teacher_spatial_grid}{lb_suffix}.pt")
            )
            kd_teacher_cache = build_or_load_raw_teacher_cache(
                teacher_model_name=args.teacher_model,
                teacher_img_size=args.teacher_image_size,
                spatial_grid=args.teacher_spatial_grid,
                cache_path=cache_path,
                train_frame=train_frame,
                image_dir=image_dir,
                demo_columns=demo_columns,
                demo_specs=demo_specs,
                demo_corr_matrix=train_dataset.demo_corr_matrix,
                label_corr_matrix=train_dataset.label_corr_matrix,
                device=device,
                amp_enabled=amp_enabled,
                worker_count=worker_count,
                seed=args.seed,
                aspect_preserve=aspect_preserve,
            )
        else:
            teacher_ckpt_path = args.teacher_checkpoint.expanduser().resolve()
            cache_path = (
                args.teacher_cache_path.expanduser().resolve()
                if args.teacher_cache_path is not None
                else (teacher_ckpt_path.parent / "teacher_distill_cache_train.pt")
            )
            kd_teacher_cache = build_or_load_teacher_cache(
                teacher_ckpt_path=teacher_ckpt_path,
                cache_path=cache_path,
                train_frame=train_frame,
                image_dir=image_dir,
                demo_columns=demo_columns,
                demo_specs=demo_specs,
                demo_corr_matrix=train_dataset.demo_corr_matrix,
                label_corr_matrix=train_dataset.label_corr_matrix,
                use_context_default=use_context,
                use_image_default=use_image_features,
                device=device,
                amp_enabled=amp_enabled,
                worker_count=worker_count,
                seed=args.seed,
            )

    train_loader = create_dataloader(
        dataset=train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=worker_count,
        pin_memory=(device.type == "cuda"),
        seed=args.seed,
        is_graph=True,
    )
    val_loader = create_dataloader(
        dataset=val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=worker_count,
        pin_memory=(device.type == "cuda"),
        seed=args.seed,
        is_graph=True,
    )
    test_loader = (
        create_dataloader(
            dataset=test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=worker_count,
            pin_memory=(device.type == "cuda"),
            seed=args.seed,
            is_graph=True,
        )
        if test_dataset is not None
        else None
    )

    # 3. Initialize Multimodal Model (Fully-Connected SDPA or Matched Late-Fusion MLP)
    common_model_kwargs = dict(
        num_labels=len(MULTILABEL_TARGETS),
        demographic_specs=demo_specs,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        heads=args.heads,
        initial_biases=adaptive_biases,
        use_context=use_context,
        use_image_features=use_image_features,
        image_size=args.image_size,
        patch_size=args.patch_size,
        image_encoder=args.image_encoder,
        pretrained_encoder=(not args.eval_only),
        freeze_image_backbone=args.freeze_backbone,
        grad_checkpointing=grad_checkpointing,
        drop_path_rate=args.drop_path_rate,
        ffn_mult=args.ffn_mult,
    )
    if args.architecture == "late_fusion_mlp":
        model = LateFusionModel(**common_model_kwargs).to(device)
    elif args.architecture == "query2label":
        model = Query2LabelModel(
            **common_model_kwargs,
            graph_grid_size=args.graph_grid_size,
        ).to(device)
    elif args.architecture == "unified_vit":
        model = UnifiedMultimodalGraphTransformer(
            **common_model_kwargs,
            demo_corr_matrix=train_dataset.demo_corr_matrix,
            label_corr_matrix=train_dataset.label_corr_matrix,
            label_only_final=args.label_only_final,
            use_edge_type_bias=args.edge_type_bias,
            use_gaussian_bias=args.gaussian_bias,
            use_demo_corr=args.demo_corr,
            use_label_corr=args.label_corr,
            fusion_start_layer=args.fusion_start_layer,
            prior_init_scale=(args.prior_init_scale if args.prior_init_scale is not None else 0.0),
        ).to(device)
    else:
        model = PatientGraphModel(
            **common_model_kwargs,
            demo_corr_matrix=train_dataset.demo_corr_matrix,
            label_corr_matrix=train_dataset.label_corr_matrix,
            label_only_final=args.label_only_final,
            use_edge_type_bias=args.edge_type_bias,
            use_gaussian_bias=args.gaussian_bias,
            use_demo_corr=args.demo_corr,
            use_label_corr=args.label_corr,
            graph_grid_size=args.graph_grid_size,
            prior_init_scale=(args.prior_init_scale if args.prior_init_scale is not None else 1.0),
        ).to(device)

    if args.compile and os.name != "nt":
        try:
            model = torch.compile(model)
        except Exception as exc:
            print(f"Skipping torch.compile: {exc}")

    raw_model = getattr(model, "_orig_mod", model)
    total_params = sum(p.numel() for p in raw_model.parameters())
    trainable_params = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
    n_patch_nodes = raw_model.n_patches if use_image_features else 0
    n_demo_nodes = len(demo_specs) if raw_model.has_context else 0
    n_label_nodes = len(MULTILABEL_TARGETS)
    n_total_nodes = n_patch_nodes + n_demo_nodes + n_label_nodes

    print("Model Summary:")
    if args.architecture == "late_fusion_mlp":
        print(
            f"  • Late-Fusion MLP: {n_patch_nodes} patches (mean-pooled) + {n_demo_nodes} patient vars -> {n_label_nodes} outputs"
        )
    elif args.architecture == "query2label":
        grid_note = f" ({raw_model.grid_h}x{raw_model.grid_w} grid)" if use_image_features else ""
        print(
            f"  • Query2Label Decoder: {n_label_nodes} label queries -> {n_patch_nodes} patches{grid_note} + {n_demo_nodes} patient vars memory"
        )
    elif args.architecture == "unified_vit":
        final_note = " (final layer: label-only queries)" if args.label_only_final else ""
        fusion_note = (
            f"fusion_start={raw_model.fusion_start_layer}/{raw_model.depth}"
            if raw_model.fusion_start_layer > 0
            else f"all {raw_model.depth} layers multimodal"
        )
        print(
            f"  • Unified Multimodal Graph Transformer: {raw_model.depth} layers ({fusion_note}) | dim={raw_model.hidden_dim} | heads={raw_model.num_heads} | "
            f"{n_patch_nodes} patches + {n_demo_nodes} patient vars + {n_label_nodes} labels = {n_total_nodes} nodes{final_note}"
        )
    else:
        final_note = " (final layer: label-only queries)" if args.label_only_final else ""
        grid_note = f" ({raw_model.grid_h}x{raw_model.grid_w} grid)" if use_image_features else ""
        print(
            f"  • Fully-Connected SDPA Nodes: {n_patch_nodes} patches{grid_note} + {n_demo_nodes} patient vars + {n_label_nodes} labels = {n_total_nodes} nodes{final_note}"
        )
    print(f"  • Parameters: {total_params:,} total | {trainable_params:,} trainable\n")

    kd_patch_proj = None
    if kd_teacher_cache is not None and kd_teacher_cache.get("mode") == "raw_features":
        patch_tok_dim = int(getattr(raw_model, "patch_token_dim", raw_model.hidden_dim))
        kd_patch_proj = nn.Linear(patch_tok_dim, int(kd_teacher_cache["teacher_dim"])).to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    default_bb_mult = 0.1 if args.image_encoder == "retfound_mae" else 0.3
    backbone_lr = args.backbone_lr if args.backbone_lr is not None else (args.lr * default_bb_mult)
    no_decay_tokens = ("pos_embed", "cls_token", "output_bias", "type_bias", "label_token", "edge_type_bias", "bias_scale")

    def _is_no_decay(name: str, param: torch.Tensor) -> bool:
        return param.ndim <= 1 or name.endswith(".bias") or any(tok in name for tok in no_decay_tokens)

    backbone_lr_group_idx = None
    backbone_mod = getattr(raw_model, "backbone", None)
    if backbone_mod is None and getattr(raw_model, "patch_embed", None) is not None:
        backbone_mod = getattr(raw_model.patch_embed, "backbone", None)
    if is_pretrained_vit and use_image_features and not args.freeze_backbone and backbone_mod is not None:
        backbone_ids = {id(p) for p in backbone_mod.parameters()}
        head_decay, head_no_decay = [], []
        bb_decay, bb_no_decay = [], []
        for name, p in raw_model.named_parameters():
            if not p.requires_grad:
                continue
            target_pair = (bb_decay, bb_no_decay) if id(p) in backbone_ids else (head_decay, head_no_decay)
            (target_pair[1] if _is_no_decay(name, p) else target_pair[0]).append(p)
        if kd_patch_proj is not None:
            for name, p in kd_patch_proj.named_parameters():
                if not p.requires_grad:
                    continue
                (head_no_decay if _is_no_decay(name, p) else head_decay).append(p)
        param_groups = []
        if head_decay:
            param_groups.append({"params": head_decay, "lr": args.lr, "weight_decay": args.weight_decay})
        if head_no_decay:
            param_groups.append({"params": head_no_decay, "lr": args.lr, "weight_decay": 0.0})
        if bb_decay:
            backbone_lr_group_idx = len(param_groups)
            param_groups.append({"params": bb_decay, "lr": backbone_lr, "weight_decay": args.weight_decay})
        if bb_no_decay:
            if backbone_lr_group_idx is None:
                backbone_lr_group_idx = len(param_groups)
            param_groups.append({"params": bb_no_decay, "lr": backbone_lr, "weight_decay": 0.0})
        print(
            f"Optimizer: AdamW differential LR (graph/head={args.lr:.2e}, backbone={backbone_lr:.2e}, "
            f"weight_decay={args.weight_decay}, max_grad_norm={max_grad_norm}, schedule={lr_schedule}, warmup={warmup_epochs})"
        )
    else:
        decay_params, no_decay_params = [], []
        for name, p in raw_model.named_parameters():
            if not p.requires_grad:
                continue
            (no_decay_params if _is_no_decay(name, p) else decay_params).append(p)
        if kd_patch_proj is not None:
            for name, p in kd_patch_proj.named_parameters():
                if not p.requires_grad:
                    continue
                (no_decay_params if _is_no_decay(name, p) else decay_params).append(p)
        param_groups = []
        if decay_params:
            param_groups.append({"params": decay_params, "lr": args.lr, "weight_decay": args.weight_decay})
        if no_decay_params:
            param_groups.append({"params": no_decay_params, "lr": args.lr, "weight_decay": 0.0})
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr)
    model_ema = ModelEMA(raw_model, decay=args.ema_decay) if (args.ema_decay > 0.0 and not args.eval_only) else None
    scaler = make_grad_scaler(amp_enabled)
    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_epochs
    )
    if lr_schedule == "cosine" and args.epochs > warmup_epochs:
        cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=(args.epochs - warmup_epochs), eta_min=1e-6
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[warmup_epochs]
        )
    else:
        scheduler = warmup_scheduler

    pos_embed_kind = (
        f"{args.image_encoder}_pretrained_2d" if is_pretrained_vit else "2d_sincos_learnable"
    )
    run_config = {
        "experiment": f"poc_multilabel_{args.modality}",
        "arch_family": args.architecture,
        "architecture": f"{arch_family_id}_{args.image_encoder}" if use_image_features else f"{arch_family_id}_ctx_only",
        "image_encoder": args.image_encoder if use_image_features else None,
        "patch_pos_embed": pos_embed_kind if use_image_features else None,
        "label_only_final": bool(args.label_only_final) if has_graph_priors else None,
        "fusion_start_layer": int(args.fusion_start_layer) if args.architecture == "unified_vit" else None,
        "use_edge_type_bias": bool(args.edge_type_bias) if has_graph_priors else None,
        "use_gaussian_bias": bool(args.gaussian_bias) if has_graph_priors else None,
        "use_demo_corr": bool(args.demo_corr) if has_graph_priors else None,
        "use_label_corr": bool(args.label_corr) if has_graph_priors else None,
        "target": "multilabel",
        "labels": MULTILABEL_TARGETS,
        "modality": args.modality,
        "use_context": use_context,
        "use_image_features": use_image_features,
        "hidden_dim": int(raw_model.hidden_dim),
        "num_layers": int(getattr(raw_model, "depth", args.num_layers)),
        "heads": int(getattr(raw_model, "num_heads", args.heads)),
        "ffn_mult": int(getattr(raw_model, "ffn_mult", args.ffn_mult)) if args.architecture != "unified_vit" else None,
        "prior_init_scale": float(raw_model.prior_init_scale) if has_graph_priors else None,
        "dropout": args.dropout,
        "learning_rate": args.lr,
        "backbone_lr": backbone_lr if (is_pretrained_vit and use_image_features and not args.freeze_backbone) else None,
        "lr_schedule": lr_schedule,
        "warmup_epochs": warmup_epochs,
        "early_stopping_patience": args.early_stopping_patience,
        "freeze_backbone": bool(args.freeze_backbone),
        "grad_checkpointing": grad_checkpointing,
        "drop_path_rate": args.drop_path_rate,
        "weight_decay": args.weight_decay,
        "fundus_aug": bool(args.fundus_aug),
        "hflip": bool(args.hflip),
        "ema_decay": args.ema_decay,
        "max_grad_norm": max_grad_norm,
        "teacher_checkpoint": str(args.teacher_checkpoint) if args.teacher_checkpoint is not None else None,
        "teacher_model": args.teacher_model,
        "teacher_image_size": args.teacher_image_size if args.teacher_model is not None else None,
        "teacher_spatial_grid": args.teacher_spatial_grid if args.teacher_model is not None else None,
        "kd_alpha": args.kd_alpha if args.teacher_checkpoint is not None else None,
        "kd_temp": args.kd_temp if args.teacher_checkpoint is not None else None,
        "kd_feat_weight": kd_feat_weight if use_kd else None,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "epochs": args.epochs,
        "image_size": args.image_size,
        "patch_size": args.patch_size,
        "graph_grid_size": getattr(raw_model, "graph_grid_size", None) if use_image_features else None,
        "aspect_preserve": aspect_preserve,
        "image_dir": str(image_dir),
        "norm_mean": mean,
        "norm_std": std,
        "n_patches": raw_model.n_patches if use_image_features else 0,
        "n_patient_vars": len(demo_columns),
        "demo_columns": demo_columns,
        "demo_specs": [ds.__dict__ for ds in demo_specs],
        "train_manifest": args.train_manifest,
        "validation_manifest": args.validation_manifest,
        "test_manifest": args.test_manifest,
    }
    write_json(output_dir / "run_config.json", run_config)

    arch_wandb_prefix = arch_wandb_prefix_map[args.architecture]
    if use_image_features:
        default_wandb_name = (
            f"poc_multilabel_{arch_wandb_prefix}{args.image_encoder}_img{args.image_size}_p{args.patch_size}{lb_suffix}{kd_suffix}{reg_suffix}{hflip_suffix}{ablation_suffix}_{args.modality}_seed{args.seed}"
            if is_pretrained_vit
            else f"poc_multilabel_{arch_wandb_prefix}{args.image_encoder}_p{args.patch_size}{lb_suffix}{kd_suffix}{reg_suffix}{hflip_suffix}{ablation_suffix}_{args.modality}_seed{args.seed}"
        )
    else:
        default_wandb_name = f"poc_multilabel_{arch_wandb_prefix}ctx_only{reg_suffix}{ablation_suffix}_seed{args.seed}"
    wandb_run_name = args.wandb_run_name or default_wandb_name
    wandb_run = start_wandb_run(
        project=args.wandb_project,
        run_name=wandb_run_name,
        config=run_config,
        output_dir=output_dir,
        entity=args.wandb_entity,
        group=wandb_group_map[args.architecture],
        tags=["poc", "multilabel", arch_family_id, (args.image_encoder if use_image_features else "tabular_only"), args.modality],
        mode=args.wandb_mode,
    )

    best_auprc_path = output_dir / "checkpoint_best_macro_auprc.pt"
    final_ckpt_path = output_dir / "final_checkpoint.pt"

    # 4. Training Loop (unless --eval-only)
    if args.eval_only:
        if not best_auprc_path.exists():
            raise FileNotFoundError(f"--eval-only specified, but checkpoint was not found at {best_auprc_path}")
        print(f"--> --eval-only enabled: loading {best_auprc_path} without training.")
    else:
        history = []
        best_macro_auprc = -1.0
        best_epoch = 0
        epochs_without_improvement = 0

        for epoch in range(1, args.epochs + 1):
            train_res = graph_epoch(
                model=model,
                loader=train_loader,
                criterion=criterion,
                device=device,
                amp_enabled=amp_enabled,
                label_columns=MULTILABEL_TARGETS,
                optimizer=optimizer,
                scaler=scaler,
                desc=f"[PoC] E{epoch:03d} Train",
                threshold=args.threshold,
                max_grad_norm=max_grad_norm,
                kd_teacher_cache=kd_teacher_cache,
                kd_alpha=args.kd_alpha,
                kd_temp=args.kd_temp,
                kd_feat_weight=kd_feat_weight,
                kd_patch_proj=kd_patch_proj,
                model_ema=model_ema,
            )
            scheduler.step()

            eval_model = model_ema.module if model_ema is not None else model
            val_res = graph_epoch(
                model=eval_model,
                loader=val_loader,
                criterion=criterion,
                device=device,
                amp_enabled=amp_enabled,
                label_columns=MULTILABEL_TARGETS,
                optimizer=None,
                scaler=None,
                desc=f"[PoC] E{epoch:03d} Val",
                threshold=args.threshold,
            )

            best_thresholds, epoch_thresh_df = find_optimal_thresholds(
                targets=val_res["targets"],
                probabilities=val_res["probabilities"],
                label_names=MULTILABEL_TARGETS,
                step=args.threshold_step,
            )
            val_calib_f1 = float(epoch_thresh_df["validation_f1"].mean())
            val_bal_acc = float(epoch_thresh_df["validation_balanced_accuracy"].mean())
            val_auprc = float(val_res["summary"]["macro_auprc"])
            val_auroc = float(val_res["summary"]["macro_auroc"])
            lr_now = float(optimizer.param_groups[0]["lr"])

            is_best = val_auprc > best_macro_auprc
            if is_best:
                best_macro_auprc = val_auprc
                best_epoch = epoch
                epochs_without_improvement = 0
                best_state = (model_ema.module if model_ema is not None else raw_model).state_dict()
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": best_state,
                        "val_loss": float(val_res["loss"]),
                        "macro_auprc": val_auprc,
                        "macro_auroc": val_auroc,
                        "calibrated_f1": val_calib_f1,
                        "balanced_accuracy": val_bal_acc,
                        "optimal_thresholds": best_thresholds.tolist(),
                        "hyperparameters": run_config,
                    },
                    best_auprc_path,
                )
            else:
                epochs_without_improvement += 1

            history.append({
                "epoch": epoch,
                "lr": lr_now,
                "train_loss": float(train_res["loss"]),
                "val_loss": float(val_res["loss"]),
                "val_macro_auprc": val_auprc,
                "val_macro_auroc": val_auroc,
                "val_macro_f1_calibrated": val_calib_f1,
                "val_macro_f1_uncalibrated": float(val_res["summary"]["macro_f1"]),
                "val_balanced_accuracy": val_bal_acc,
                "is_best": bool(is_best),
            })
            pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)

            marker = " *BEST*" if is_best else ""
            print(
                f"Epoch {epoch:03d}/{args.epochs:03d} | "
                f"Train Loss: {train_res['loss']:.4f} | Val Loss: {val_res['loss']:.4f} | "
                f"Val AUPRC: {val_auprc:.4f} | Val AUROC: {val_auroc:.4f} | "
                f"Val Calib F1: {val_calib_f1:.4f} | LR: {lr_now:.2e}{marker}"
            )

            if wandb_run is not None and wandb is not None:
                log_dict = {
                    "epoch": epoch,
                    "train/loss": float(train_res["loss"]),
                    "val/loss": float(val_res["loss"]),
                    "val/macro_auprc": val_auprc,
                    "val/macro_auroc": val_auroc,
                    "val/macro_f1_calibrated": val_calib_f1,
                    "val/macro_f1_uncalibrated": float(val_res["summary"]["macro_f1"]),
                    "val/balanced_accuracy": val_bal_acc,
                    "lr": lr_now,
                }
                if backbone_lr_group_idx is not None:
                    log_dict["train/lr_backbone"] = float(optimizer.param_groups[backbone_lr_group_idx]["lr"])
                for _, row in val_res["metrics_frame"].iterrows():
                    lbl_name = row["label"]
                    log_dict[f"val_label_auprc/{lbl_name}"] = float(row["auprc"])
                    log_dict[f"val_label_auroc/{lbl_name}"] = float(row["auroc"])
                wandb.log(log_dict, step=epoch)

            if args.early_stopping_patience > 0 and epochs_without_improvement >= args.early_stopping_patience:
                print(
                    f"--> Early stopping at epoch {epoch:03d} "
                    f"({epochs_without_improvement} epochs without Val Macro-AUPRC improvement; best={best_macro_auprc:.4f} at epoch {best_epoch})."
                )
                break

        torch.save(
            {
                "epoch": len(history),
                "model_state_dict": raw_model.state_dict(),
                "best_epoch": best_epoch,
                "best_macro_auprc": best_macro_auprc,
                "hyperparameters": run_config,
            },
            final_ckpt_path,
        )

    # 5. Final Validation Evaluation & Calibration from Best Checkpoint
    if best_auprc_path.exists():
        ckpt = torch.load(best_auprc_path, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["model_state_dict"], strict=True)
        best_epoch_num = int(ckpt.get("epoch", args.epochs))
    else:
        best_epoch_num = args.epochs

    final_val_res = graph_epoch(
        model=model,
        loader=val_loader,
        criterion=criterion,
        device=device,
        amp_enabled=amp_enabled,
        label_columns=MULTILABEL_TARGETS,
        optimizer=None,
        scaler=None,
        desc="[PoC] Best Val Eval",
        threshold=args.threshold,
    )

    final_best_thresholds, _ = find_optimal_thresholds(
        targets=final_val_res["targets"],
        probabilities=final_val_res["probabilities"],
        label_names=MULTILABEL_TARGETS,
        step=args.threshold_step,
    )
    val_calib_mf, val_calib_summary, _ = evaluate_multilabel_predictions(
        targets=final_val_res["targets"],
        probabilities=final_val_res["probabilities"],
        label_names=MULTILABEL_TARGETS,
        thresholds=final_best_thresholds,
    )

    # Fit per-label temperature scaling on validation logits
    temperatures = fit_temperature_scaling(final_val_res["logits"], final_val_res["targets"])
    val_temp_probs = apply_temperature_scaling(final_val_res["logits"], temperatures)
    temp_best_thresholds, _ = find_optimal_thresholds(
        targets=final_val_res["targets"],
        probabilities=val_temp_probs,
        label_names=MULTILABEL_TARGETS,
        step=args.threshold_step,
    )
    val_temp_mf, val_temp_summary, _ = evaluate_multilabel_predictions(
        targets=final_val_res["targets"],
        probabilities=val_temp_probs,
        label_names=MULTILABEL_TARGETS,
        thresholds=temp_best_thresholds,
    )
    _, val_temp_05_summary, _ = evaluate_multilabel_predictions(
        targets=final_val_res["targets"],
        probabilities=val_temp_probs,
        label_names=MULTILABEL_TARGETS,
        thresholds=0.5,
    )

    val_results = {
        "target": "multilabel",
        "architecture": arch_family_id,
        "modality": args.modality,
        "labels": MULTILABEL_TARGETS,
        "best_epoch": best_epoch_num,
        "final_val_loss": float(final_val_res["loss"]),
        "final_val_macro_auprc": float(val_calib_summary["macro_auprc"]),
        "final_val_macro_auroc": float(val_calib_summary["macro_auroc"]),
        "final_val_macro_f1_calibrated": float(val_calib_summary["macro_f1"]),
        "final_val_macro_f1_uncalibrated": float(final_val_res["summary"]["macro_f1"]),
        "final_val_macro_accuracy": float(val_calib_summary["macro_accuracy"]),
        "final_val_balanced_accuracy": float(val_calib_summary["macro_balanced_accuracy"]),
        "final_val_macro_ece": float(val_calib_summary["macro_ece"]),
        "final_val_macro_brier": float(val_calib_summary["macro_brier"]),
        "final_val_temp_macro_ece": float(val_temp_summary["macro_ece"]),
        "final_val_temp_macro_brier": float(val_temp_summary["macro_brier"]),
        "final_val_temp_macro_f1_calibrated": float(val_temp_summary["macro_f1"]),
        "final_val_temp_macro_f1_05": float(val_temp_05_summary["macro_f1"]),
        "temperatures": temperatures.tolist(),
        "optimal_thresholds": final_best_thresholds.tolist(),
        "temp_optimal_thresholds": temp_best_thresholds.tolist(),
        "config": run_config,
        "per_label": build_per_label_dict(val_calib_mf),
        "per_label_temp_scaled": build_per_label_dict(val_temp_mf),
    }
    write_json(output_dir / "best_val_eval_results.json", val_results)

    print(
        f"\n[PoC Validation Complete] Best Epoch: {best_epoch_num} | "
        f"Macro AUPRC: {val_results['final_val_macro_auprc']:.4f} | "
        f"Macro AUROC: {val_results['final_val_macro_auroc']:.4f} | "
        f"Calibrated F1: {val_results['final_val_macro_f1_calibrated']:.4f} | "
        f"ECE: {val_results['final_val_macro_ece']:.4f} -> TempScaled ECE: {val_results['final_val_temp_macro_ece']:.4f} | "
        f"Brier: {val_results['final_val_macro_brier']:.4f} -> {val_results['final_val_temp_macro_brier']:.4f}"
    )
    print(format_per_label_table(val_calib_mf, f"Validation Evaluation (Threshold Step {args.threshold_step})"))

    # 6. Held-Out Test Evaluation using Validation-Calibrated Thresholds & Temperature Scaling
    if test_loader is not None:
        print(f"\n--> Running Held-Out Test Evaluation on '{args.test_manifest}'...")
        test_res = graph_epoch(
            model=model,
            loader=test_loader,
            criterion=criterion,
            device=device,
            amp_enabled=amp_enabled,
            label_columns=MULTILABEL_TARGETS,
            optimizer=None,
            scaler=None,
            desc="[PoC] Test Eval",
            threshold=args.threshold,
        )
        test_calib_mf, test_calib_summary, _ = evaluate_multilabel_predictions(
            targets=test_res["targets"],
            probabilities=test_res["probabilities"],
            label_names=MULTILABEL_TARGETS,
            thresholds=final_best_thresholds,
        )
        _, test_uncalib_summary, _ = evaluate_multilabel_predictions(
            targets=test_res["targets"],
            probabilities=test_res["probabilities"],
            label_names=MULTILABEL_TARGETS,
            thresholds=0.5,
        )

        test_temp_probs = apply_temperature_scaling(test_res["logits"], temperatures)
        test_temp_calib_mf, test_temp_calib_summary, _ = evaluate_multilabel_predictions(
            targets=test_res["targets"],
            probabilities=test_temp_probs,
            label_names=MULTILABEL_TARGETS,
            thresholds=temp_best_thresholds,
        )
        _, test_temp_05_summary, _ = evaluate_multilabel_predictions(
            targets=test_res["targets"],
            probabilities=test_temp_probs,
            label_names=MULTILABEL_TARGETS,
            thresholds=0.5,
        )

        test_results = {
            "target": "multilabel",
            "architecture": arch_family_id,
            "modality": args.modality,
            "labels": MULTILABEL_TARGETS,
            "best_epoch": best_epoch_num,
            "test_loss": float(test_res["loss"]),
            "test_macro_auprc": float(test_calib_summary["macro_auprc"]),
            "test_macro_auroc": float(test_calib_summary["macro_auroc"]),
            "test_macro_f1_calibrated": float(test_calib_summary["macro_f1"]),
            "test_micro_f1_calibrated": float(test_calib_summary["micro_f1"]),
            "test_macro_f1_uncalibrated": float(test_uncalib_summary["macro_f1"]),
            "test_macro_accuracy_calibrated": float(test_calib_summary["macro_accuracy"]),
            "test_macro_balanced_accuracy": float(test_calib_summary["macro_balanced_accuracy"]),
            "test_macro_ece": float(test_calib_summary["macro_ece"]),
            "test_macro_brier": float(test_calib_summary["macro_brier"]),
            "test_temp_macro_ece": float(test_temp_calib_summary["macro_ece"]),
            "test_temp_macro_brier": float(test_temp_calib_summary["macro_brier"]),
            "test_temp_macro_f1_calibrated": float(test_temp_calib_summary["macro_f1"]),
            "test_temp_macro_f1_05": float(test_temp_05_summary["macro_f1"]),
            "temperatures": temperatures.tolist(),
            "calibrated_thresholds": final_best_thresholds.tolist(),
            "temp_calibrated_thresholds": temp_best_thresholds.tolist(),
            "per_label": build_per_label_dict(test_calib_mf),
            "per_label_temp_scaled": build_per_label_dict(test_temp_calib_mf),
        }
        write_json(output_dir / "test_evaluation_results.json", test_results)

        print(
            f"[PoC Held-Out Test Complete] Macro AUPRC: {test_results['test_macro_auprc']:.4f} | "
            f"Macro AUROC: {test_results['test_macro_auroc']:.4f} | "
            f"Calibrated F1: {test_results['test_macro_f1_calibrated']:.4f} | "
            f"ECE: {test_results['test_macro_ece']:.4f} -> TempScaled ECE: {test_results['test_temp_macro_ece']:.4f} | "
            f"Brier: {test_results['test_macro_brier']:.4f} -> {test_results['test_temp_macro_brier']:.4f}"
        )
        print(format_per_label_table(test_calib_mf, "Held-Out Test Evaluation (Val-Calibrated Thresholds)"))

    finish_wandb_run(wandb_run)


if __name__ == "__main__":
    main()

