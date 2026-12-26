#!/usr/bin/env python3
"""
Distributed Optuna Hyperparameter Tuner for Multilabel Fundus Models (`train_poc_multilabel.py`).

Designed for equal-budget, strictly validation-only HPO that can be cleanly split across
a local Windows PC and a Linux SLURM cluster array:
  - Uses disjoint global trial slots (`--total-trials`, `--split-total`, `--split-index` / `--split-indices`).
  - Defaults to NFS-safe Optuna `JournalStorage` (with Optuna 4/5 `JournalFileBackend` and Optuna 3 fallback).
  - Uses `filelock.FileLock` when building/reading the shared RETFound raw feature cache so parallel
    SLURM array tasks never race or corrupt the `.pt` cache.
  - Supports cross-machine synchronization via self-contained JSON trial records (`--import-records`)
    and unified cross-machine aggregation (`--summarize-only --merge-dirs`).
  - NEVER touches `image_evaluation_12.csv` (validation-only tuning).

Examples:
  # Local PC runs splits 0 and 1 of 8 (24 total trials = 3 trials/split -> 6 local trials):
  python tune_optuna.py --root "data/BRSET" --architecture sdpa --total-trials 24 --split-total 8 --split-indices 0 1

  # SLURM array runs splits 2..7 via submit_optuna_tuning.sh:
  sbatch --array=2-7 submit_optuna_tuning.sh sdpa 24 8 42

  # Merge PC + SLURM trial records into one unified summary and best_hparams.json:
  python tune_optuna.py --summarize-only --merge-dirs "<pc_dir>" "<slurm_dir>" --output-dir "<merged_dir>"
"""

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

if os.name != "nt":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import filelock
import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
from optuna.distributions import (
    BaseDistribution,
    CategoricalDistribution,
    FloatDistribution,
)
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
from train_poc_multilabel import (
    MULTILABEL_TARGETS,
    build_or_load_raw_teacher_cache,
    build_per_label_dict,
)
from utils.data_functions import (
    LetterboxSquareResize,
    calculate_positive_weights,
    create_dataloader,
)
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
    make_grad_scaler,
    print_runtime,
    select_device,
    set_seed,
    write_json,
)


def parse_args(args: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Distributed Optuna hyperparameter tuning for multilabel fundus models (validation-only)."
    )
    # Data & Paths
    p.add_argument("--root", type=Path, default=None, help="BRSET dataset root directory (required unless --summarize-only).")
    p.add_argument("--prepared-dir", type=Path, default=None, help="Directory with split manifests (default: <root>/prepared).")
    p.add_argument("--image-dir", type=Path, default=None, help="Directory containing fundus images.")
    p.add_argument("--train-manifest", type=str, default="image_train_12.csv")
    p.add_argument("--validation-manifest", type=str, default="image_validation_12.csv")
    p.add_argument("--output-dir", type=Path, default=None, help="Output directory for study storage, records, and summaries.")
    p.add_argument("--teacher-cache-path", type=Path, default=None, help="Shared RETFound raw KD cache path.")

    # Architecture & Fixed Training Controls
    p.add_argument("--architecture", type=str, default="sdpa", choices=["sdpa", "late_fusion_mlp", "query2label", "unified_vit"])
    p.add_argument("--modality", type=str, default="img_ctx", choices=["img_ctx", "image_only", "ctx_only"])
    p.add_argument("--image-encoder", type=str, default="vit_small_patch16", choices=["vit_small_patch16", "retfound_mae", "conv_stem", "vit_patchify"])
    p.add_argument("--image-size", type=int, default=512)
    p.add_argument("--patch-size", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--early-stopping-patience", type=int, default=0)
    p.add_argument("--teacher-model", type=str, default="retfound_mae", choices=["retfound_mae", "none"])
    p.add_argument("--teacher-image-size", type=int, default=224)
    p.add_argument("--teacher-spatial-grid", type=int, default=4)
    p.add_argument("--hflip", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--fundus-aug", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--label-only-final", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--aspect-preserve", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument("--max-grad-norm", type=float, default=None)

    # Distributed Optuna Controls
    p.add_argument("--study-name", type=str, default=None, help="Optuna study name (default: optuna_<arch>_<modality>_s<seed>).")
    p.add_argument("--total-trials", type=int, default=54, help="Total global trial budget across all splits.")
    p.add_argument("--split-total", type=int, default=1, help="Total number of worker shards.")
    p.add_argument("--split-index", type=int, default=None, help="Single shard index to run (e.g. SLURM_ARRAY_TASK_ID).")
    p.add_argument("--split-indices", type=int, nargs="+", default=None, help="Multiple shard indices to run sequentially (e.g. 0 1 on local PC).")
    p.add_argument("--storage", type=str, default="journal", help="'journal' (NFS-safe default), 'sqlite', or an Optuna storage URL.")
    p.add_argument("--sampler", type=str, default="tpe", choices=["tpe", "qmc", "random"])
    p.add_argument("--pruner", type=str, default="none", choices=["median", "none"])
    p.add_argument("--prune-warmup-epochs", type=int, default=6)
    p.add_argument("--save-checkpoints", type=str, default="best_only", choices=["best_only", "all", "none"])
    p.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--prepare-cache-only", action="store_true", help="Pre-build shared RETFound teacher cache with file locking and exit.")
    p.add_argument("--import-records", type=Path, nargs="+", default=None, help="External run dirs containing trial_records/*.json to import into the study before running.")
    p.add_argument("--summarize-only", action="store_true", help="Skip training and aggregate trial records into CSV/Markdown/best_hparams.json.")
    p.add_argument("--merge-dirs", type=Path, nargs="+", default=None, help="Directories containing trial_records/ to merge when summarizing.")

    # Runtime & Logging
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--threshold-step", type=float, default=0.001)
    p.add_argument("--wandb-mode", type=str, default="disabled", choices=["disabled", "offline", "online"])
    p.add_argument("--wandb-project", type=str, default="Optuna-Graphless-Multilabel")
    p.add_argument("--wandb-entity", type=str, default=None)
    return p.parse_args(args)


def _create_optuna_storage(storage_arg: str, output_dir: Path) -> Any:
    """Builds Optuna storage (NFS-safe JournalStorage by default, compatible with Optuna 3/4/5)."""
    lower = storage_arg.lower()
    if lower == "journal":
        journal_path = str(output_dir / "optuna_journal.log")
        try:
            from optuna.storages import JournalStorage
            from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock

            if os.name == "nt":
                return JournalStorage(
                    JournalFileBackend(
                        file_path=journal_path,
                        lock_obj=JournalFileOpenLock(journal_path),
                    )
                )
            return JournalStorage(JournalFileBackend(file_path=journal_path))
        except ImportError:
            from optuna.storages import JournalFileStorage, JournalStorage

            return JournalStorage(JournalFileStorage(journal_path))
    if lower == "sqlite":
        return f"sqlite:///{(output_dir / 'optuna_study.db').as_posix()}"
    return storage_arg


def _build_sampler(name: str, seed: int) -> optuna.samplers.BaseSampler:
    if name == "tpe":
        return optuna.samplers.TPESampler(
            seed=seed,
            multivariate=True,
            constant_liar=True,
            n_startup_trials=8,
        )
    if name == "qmc":
        return optuna.samplers.QMCSampler(seed=seed)
    return optuna.samplers.RandomSampler(seed=seed)


def _build_pruner(name: str, warmup_epochs: int) -> optuna.pruners.BasePruner:
    if name == "median":
        return optuna.pruners.MedianPruner(
            n_startup_trials=4,
            n_warmup_steps=max(1, warmup_epochs),
            interval_steps=1,
        )
    return optuna.pruners.NopPruner()


def _parse_dim_heads(spec: str) -> Tuple[int, int]:
    dim_s, heads_s = spec.lower().split("x")
    return int(dim_s), int(heads_s)


def _num_layers_choices(architecture: str) -> List[int]:
    """Equal-cardinality matched depth ranges: {3,4,5} for sdpa (3-stage graph hops), {1,2,3} for q2l/mlp."""
    if architecture == "sdpa":
        return [3, 4, 5]
    return [1, 2, 3]


def _graph_grid_choices(
    architecture: str,
    use_image_features: bool,
    image_size: int,
    patch_size: int,
    teacher_spatial_grid: int,
    use_kd: bool,
) -> List[int]:
    """Valid decoupled spatial graph grid sizes (side length) for sdpa/query2label."""
    if (not use_image_features) or architecture not in ("sdpa", "query2label"):
        return []
    native = image_size // patch_size
    min_g = max(4, int(teacher_spatial_grid)) if use_kd else 4
    candidates = sorted({g for g in (8, 16) if min_g <= g <= native and image_size % g == 0})
    if not candidates and min_g <= native and image_size % native == 0:
        candidates = [native]
    return candidates


def get_search_distributions(
    architecture: str,
    is_pretrained_vit: bool,
    use_image_features: bool,
    use_kd: bool,
    image_size: int = 512,
    patch_size: int = 16,
    teacher_spatial_grid: int = 4,
) -> Dict[str, BaseDistribution]:
    """Exact Optuna v3 distributions for sampling and safe cross-machine record import."""
    dists: Dict[str, BaseDistribution] = {
        "lr": FloatDistribution(5e-5, 8e-4, log=True),
        "lr_schedule": CategoricalDistribution(["cosine", "constant"]),
        "warmup_epochs": CategoricalDistribution([5, 10]),
        "dropout": FloatDistribution(0.10, 0.45, step=0.05),
        "weight_decay": FloatDistribution(0.01, 0.20, log=True),
        "ema_decay": CategoricalDistribution([0.0, 0.99, 0.995, 0.998]),
    }
    if is_pretrained_vit and use_image_features:
        dists["backbone_lr"] = FloatDistribution(5e-7, 5e-5, log=True)
        dists["drop_path_rate"] = CategoricalDistribution([0.05, 0.1, 0.15, 0.2, 0.25, 0.3])
    if use_kd:
        dists["kd_feat_weight"] = CategoricalDistribution([0.0, 0.2, 0.5])
    if architecture == "unified_vit":
        dists["fusion_start_layer"] = CategoricalDistribution([0, 3, 6])
    else:
        dists["dim_heads"] = CategoricalDistribution(["192x3", "256x4", "384x6"])
        dists["num_layers"] = CategoricalDistribution(_num_layers_choices(architecture))
    if architecture in ("sdpa", "unified_vit"):
        dists["prior_init_scale"] = CategoricalDistribution([0.0, 0.25, 0.5])
    grid_choices = _graph_grid_choices(architecture, use_image_features, image_size, patch_size, teacher_spatial_grid, use_kd)
    if len(grid_choices) > 1:
        dists["graph_grid_size"] = CategoricalDistribution(grid_choices)
    return dists


def sample_hyperparams(
    trial: optuna.trial.BaseTrial,
    architecture: str,
    is_pretrained_vit: bool,
    use_image_features: bool,
    use_kd: bool,
    image_size: int = 512,
    patch_size: int = 16,
    teacher_spatial_grid: int = 4,
) -> Dict[str, Any]:
    """Samples one hyperparameter dict from the equal-budget v3 search space."""
    params: Dict[str, Any] = {
        "lr": float(trial.suggest_float("lr", 5e-5, 8e-4, log=True)),
        "lr_schedule": str(trial.suggest_categorical("lr_schedule", ["cosine", "constant"])),
        "warmup_epochs": int(trial.suggest_categorical("warmup_epochs", [5, 10])),
        "dropout": float(trial.suggest_float("dropout", 0.10, 0.45, step=0.05)),
        "weight_decay": float(trial.suggest_float("weight_decay", 0.01, 0.20, log=True)),
        "ema_decay": float(trial.suggest_categorical("ema_decay", [0.0, 0.99, 0.995, 0.998])),
    }
    if is_pretrained_vit and use_image_features:
        params["backbone_lr"] = float(trial.suggest_float("backbone_lr", 5e-7, 5e-5, log=True))
        params["drop_path_rate"] = float(trial.suggest_categorical("drop_path_rate", [0.05, 0.1, 0.15, 0.2, 0.25, 0.3]))
    else:
        params["backbone_lr"] = None
        params["drop_path_rate"] = 0.0

    if use_kd:
        params["kd_feat_weight"] = float(trial.suggest_categorical("kd_feat_weight", [0.0, 0.2, 0.5]))
    else:
        params["kd_feat_weight"] = 0.0

    if architecture == "unified_vit":
        params["fusion_start_layer"] = int(trial.suggest_categorical("fusion_start_layer", [0, 3, 6]))
        params["dim_heads"] = None
        params["hidden_dim"] = 384
        params["heads"] = 6
        params["num_layers"] = 12
        params["ffn_mult"] = None
    else:
        dh = str(trial.suggest_categorical("dim_heads", ["192x3", "256x4", "384x6"]))
        h_dim, h_heads = _parse_dim_heads(dh)
        params["dim_heads"] = dh
        params["hidden_dim"] = h_dim
        params["heads"] = h_heads
        params["num_layers"] = int(trial.suggest_categorical("num_layers", _num_layers_choices(architecture)))
        params["ffn_mult"] = 2
        params["fusion_start_layer"] = None

    if architecture in ("sdpa", "unified_vit"):
        params["prior_init_scale"] = float(trial.suggest_categorical("prior_init_scale", [0.0, 0.25, 0.5]))
    else:
        params["prior_init_scale"] = None

    grid_choices = _graph_grid_choices(architecture, use_image_features, image_size, patch_size, teacher_spatial_grid, use_kd)
    if len(grid_choices) > 1:
        params["graph_grid_size"] = int(trial.suggest_categorical("graph_grid_size", grid_choices))
    else:
        params["graph_grid_size"] = None
    return params


def get_anchor_configs(
    architecture: str,
    is_pretrained_vit: bool,
    use_image_features: bool,
    use_kd: bool,
    image_size: int = 512,
    patch_size: int = 16,
    teacher_spatial_grid: int = 4,
) -> List[Dict[str, Any]]:
    """Four architecture-aware v2-informed anchor configurations assigned deterministically to slots 0..3."""
    grid_choices = _graph_grid_choices(architecture, use_image_features, image_size, patch_size, teacher_spatial_grid, use_kd)
    v2_winner_by_arch = {
        "sdpa": dict(lr=3.31e-4, backbone_lr=2.69e-6, dropout=0.10, weight_decay=0.141, drop_path_rate=0.2, ema_decay=0.995, kd_feat_weight=0.0, warmup_epochs=5, lr_schedule="cosine", dim_heads="192x3", num_layers=3, fusion_start_layer=0, graph_grid_size=8, prior_init_scale=0.5),
        "late_fusion_mlp": dict(lr=1.53e-4, backbone_lr=4.00e-6, dropout=0.40, weight_decay=0.016, drop_path_rate=0.15, ema_decay=0.99, kd_feat_weight=0.5, warmup_epochs=5, lr_schedule="cosine", dim_heads="384x6", num_layers=1, fusion_start_layer=0, graph_grid_size=16, prior_init_scale=0.0),
        "query2label": dict(lr=5.93e-4, backbone_lr=2.36e-6, dropout=0.10, weight_decay=0.031, drop_path_rate=0.2, ema_decay=0.99, kd_feat_weight=0.0, warmup_epochs=5, lr_schedule="cosine", dim_heads="256x4", num_layers=1, fusion_start_layer=0, graph_grid_size=16, prior_init_scale=0.0),
        "unified_vit": dict(lr=4.71e-4, backbone_lr=5.77e-6, dropout=0.10, weight_decay=0.052, drop_path_rate=0.25, ema_decay=0.0, kd_feat_weight=0.2, warmup_epochs=5, lr_schedule="cosine", dim_heads="384x6", num_layers=1, fusion_start_layer=0, graph_grid_size=16, prior_init_scale=0.0),
    }
    anchor0 = v2_winner_by_arch.get(architecture, v2_winner_by_arch["sdpa"])
    raw_anchors = [
        # Anchor 0: exact v2 winner per architecture (cosine, warmup=5)
        anchor0,
        # Anchor 1: v2 #2 style (16x16 grid, constant LR, warmup=10)
        dict(lr=3.0e-4, backbone_lr=2.0e-6, dropout=0.15, weight_decay=0.04, drop_path_rate=0.2, ema_decay=0.995, kd_feat_weight=0.0, warmup_epochs=10, lr_schedule="constant", dim_heads="384x6", num_layers=(3 if architecture == "sdpa" else 1), fusion_start_layer=0, graph_grid_size=16, prior_init_scale=0.0),
        # Anchor 2: deeper graph (L=4 sdpa / L=2 others) + ema=0.998 + bb_lr=1.0e-6 + cosine
        dict(lr=2.5e-4, backbone_lr=1.0e-6, dropout=0.20, weight_decay=0.08, drop_path_rate=0.25, ema_decay=0.998, kd_feat_weight=0.0, warmup_epochs=10, lr_schedule="cosine", dim_heads="384x6", num_layers=(4 if architecture == "sdpa" else 2), fusion_start_layer=3, graph_grid_size=16, prior_init_scale=0.25),
        # Anchor 3: deepest graph (L=5 sdpa / L=2 others) + constant LR + kd=0.2
        dict(lr=2.0e-4, backbone_lr=1.5e-6, dropout=0.25, weight_decay=0.10, drop_path_rate=0.20, ema_decay=0.995, kd_feat_weight=0.2, warmup_epochs=5, lr_schedule="constant", dim_heads="192x3", num_layers=(5 if architecture == "sdpa" else 2), fusion_start_layer=6, graph_grid_size=8, prior_init_scale=0.25),
    ]
    cleaned: List[Dict[str, Any]] = []
    for a in raw_anchors:
        entry: Dict[str, Any] = {
            "lr": float(a["lr"]),
            "lr_schedule": str(a["lr_schedule"]),
            "warmup_epochs": int(a["warmup_epochs"]),
            "dropout": float(a["dropout"]),
            "weight_decay": float(a["weight_decay"]),
            "ema_decay": float(a["ema_decay"]),
        }
        if is_pretrained_vit and use_image_features:
            entry["backbone_lr"] = float(a["backbone_lr"])
            entry["drop_path_rate"] = float(a["drop_path_rate"])
        if use_kd:
            entry["kd_feat_weight"] = float(a["kd_feat_weight"])
        if architecture == "unified_vit":
            entry["fusion_start_layer"] = int(a["fusion_start_layer"])
        else:
            entry["dim_heads"] = str(a["dim_heads"])
            entry["num_layers"] = int(a["num_layers"])
        if architecture in ("sdpa", "unified_vit"):
            entry["prior_init_scale"] = float(a["prior_init_scale"])
        if len(grid_choices) > 1:
            target_g = int(a["graph_grid_size"])
            entry["graph_grid_size"] = min(grid_choices, key=lambda g: abs(g - target_g))
        cleaned.append(entry)
    return cleaned


def _resolve_split_indices(args: argparse.Namespace) -> List[int]:
    if args.split_total < 1:
        raise ValueError(f"--split-total must be >= 1, got {args.split_total}.")
    if args.split_indices is not None:
        indices = sorted(set(int(i) for i in args.split_indices))
    elif args.split_index is not None:
        indices = [int(args.split_index)]
    else:
        indices = list(range(args.split_total))
    for i in indices:
        if i < 0 or i >= args.split_total:
            raise ValueError(f"Split index {i} out of range [0, {args.split_total - 1}].")
    return indices


def _assigned_slots(total_trials: int, split_total: int, split_indices: Sequence[int]) -> List[int]:
    split_set = set(split_indices)
    return [slot for slot in range(total_trials) if (slot % split_total) in split_set]


def _collect_record_files(dirs: Sequence[Path]) -> List[Path]:
    files: List[Path] = []
    for d in dirs:
        d_res = d.expanduser().resolve()
        rec_dir = d_res / "trial_records"
        target_dir = rec_dir if rec_dir.is_dir() else d_res
        if target_dir.is_dir():
            files.extend(sorted(target_dir.glob("slot_*.json")))
    return files


def import_external_records(
    study: optuna.Study,
    record_dirs: Sequence[Path],
    distributions: Dict[str, BaseDistribution],
) -> int:
    """Idempotently imports JSON trial records from another machine (e.g. PC <-> SLURM) into the study."""
    existing_slots = {
        int(t.user_attrs["slot_id"])
        for t in study.trials
        if "slot_id" in t.user_attrs
    }
    imported = 0
    for fpath in _collect_record_files(record_dirs):
        try:
            rec = json.loads(fpath.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[WARN] Could not read {fpath}: {exc}")
            continue
        slot_id = rec.get("slot_id")
        if slot_id is None or int(slot_id) in existing_slots:
            continue
        state_str = str(rec.get("state", "")).upper()
        if state_str not in ("COMPLETE", "PRUNED"):
            continue
        optuna_params = rec.get("optuna_params") or {}
        if not all(k in optuna_params for k in distributions):
            continue
        try:
            inter = {
                int(k): float(v)
                for k, v in (rec.get("intermediate_values") or {}).items()
                if v is not None and not math.isnan(float(v))
            }
            val = rec.get("val_macro_auprc")
            trial_state = (
                optuna.trial.TrialState.COMPLETE
                if state_str == "COMPLETE"
                else optuna.trial.TrialState.PRUNED
            )
            ft = optuna.trial.create_trial(
                params={k: optuna_params[k] for k in distributions},
                distributions=distributions,
                value=(float(val) if (trial_state == optuna.trial.TrialState.COMPLETE and val is not None) else None),
                intermediate_values=inter,
                state=trial_state,
                user_attrs={"slot_id": int(slot_id), "imported_from": str(fpath)},
            )
            study.add_trial(ft)
            existing_slots.add(int(slot_id))
            imported += 1
        except Exception as exc:
            print(f"[WARN] Skipping incompatible record {fpath}: {exc}")
    if imported > 0:
        print(f"--> Imported {imported} external trial record(s) into study '{study.study_name}'.")
    return imported


def _build_train_command_str(best_rec: Dict[str, Any], is_windows: bool) -> str:
    py = (
        r'& "C:\Users\sann7128\AppData\Local\miniconda3\envs\brset-convnext\python.exe"'
        if is_windows
        else "python"
    )
    sep = " `\n  " if is_windows else " \\\n  "
    hp = best_rec["hyperparameters"]
    parts = [
        f"{py} train_poc_multilabel.py",
        '--root "data/BRSET"',
        f"--architecture {best_rec['architecture']}",
        f"--modality {best_rec['modality']}",
        f"--image-encoder {best_rec['image_encoder']}",
        f"--image-size {best_rec['image_size']}",
        f"--patch-size {best_rec['patch_size']}",
        f"--hidden-dim {hp['hidden_dim']}",
        f"--num-layers {hp['num_layers']}",
        f"--heads {hp['heads']}",
        f"--lr {hp['lr']:.6g}",
        f"--dropout {hp['dropout']:.4g}",
        f"--weight-decay {hp['weight_decay']:.6g}",
        f"--ema-decay {hp['ema_decay']}",
        f"--warmup-epochs {hp['warmup_epochs']}",
        f"--batch-size {best_rec['batch_size']}",
        f"--epochs {best_rec['epochs']}",
    ]
    if hp.get("backbone_lr") is not None:
        parts.append(f"--backbone-lr {hp['backbone_lr']:.6g}")
    if hp.get("drop_path_rate", 0.0) > 0.0:
        parts.append(f"--drop-path-rate {hp['drop_path_rate']}")
    if best_rec.get("fundus_aug"):
        parts.append("--fundus-aug")
    parts.append("--hflip" if best_rec.get("hflip", True) else "--no-hflip")
    if best_rec.get("teacher_model") and hp.get("kd_feat_weight", 0.0) > 0.0:
        parts.append(f"--teacher-model {best_rec['teacher_model']}")
        parts.append(f"--kd-feat-weight {hp['kd_feat_weight']}")
    if best_rec["architecture"] == "unified_vit" and hp.get("fusion_start_layer") is not None:
        parts.append(f"--fusion-start-layer {hp['fusion_start_layer']}")
    if hp.get("lr_schedule") is not None:
        parts.append(f"--lr-schedule {hp['lr_schedule']}")
    if hp.get("ffn_mult") is not None:
        parts.append(f"--ffn-mult {hp['ffn_mult']}")
    if hp.get("prior_init_scale") is not None:
        parts.append(f"--prior-init-scale {hp['prior_init_scale']}")
    if hp.get("graph_grid_size") is not None:
        parts.append(f"--graph-grid-size {hp['graph_grid_size']}")
    parts.append("--eval-test")
    return sep.join(parts)


def summarize_optuna_results(source_dirs: Sequence[Path], out_dir: Path) -> Optional[Dict[str, Any]]:
    """Deduplicates JSON trial records across directories and writes CSV, Markdown, and best_hparams.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    by_slot: Dict[int, Dict[str, Any]] = {}
    for fpath in _collect_record_files(source_dirs):
        try:
            rec = json.loads(fpath.read_text(encoding="utf-8"))
        except Exception:
            continue
        slot_id = int(rec.get("slot_id", -1))
        if slot_id < 0:
            continue
        prev = by_slot.get(slot_id)
        if prev is None:
            by_slot[slot_id] = rec
        else:
            rank = lambda r: (1 if r.get("state") == "COMPLETE" else 0, float(r.get("val_macro_auprc", -1.0) or -1.0))
            if rank(rec) > rank(prev):
                by_slot[slot_id] = rec

    records = list(by_slot.values())
    if not records:
        print(f"No trial records found in {[str(d) for d in source_dirs]}.")
        return None

    def _sort_key(r: Dict[str, Any]) -> Tuple[int, float]:
        is_complete = 1 if r.get("state") == "COMPLETE" else 0
        score = r.get("val_macro_auprc")
        return (is_complete, float(score) if score is not None and not math.isnan(float(score)) else -1.0)

    records.sort(key=_sort_key, reverse=True)
    rows: List[Dict[str, Any]] = []
    md_lines = [
        "| Slot | State | Anchor | BestEp/Ran | Val AUPRC | Val AUROC | Val CalF1 | Val ECE (Raw->TS) | Val Loss | LR | BB LR | Sched | Dim/H | Grid | L | FFN | PInit | Drop | WD | DP | EMA | KD_w | Warmup | Fusion |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in records:
        hp = r.get("hyperparameters", {})
        auprc = r.get("val_macro_auprc")
        auroc = r.get("val_macro_auroc")
        calf1 = r.get("val_macro_f1_calibrated")
        ece = r.get("val_macro_ece")
        ts_ece = r.get("val_temp_macro_ece")
        vloss = r.get("val_loss")
        fmt4 = lambda x: f"{float(x):.4f}" if x is not None and not math.isnan(float(x)) else "N/A"
        fmt_lr = lambda x: f"{float(x):.2e}" if x is not None else "N/A"
        dim_h = f"{hp.get('hidden_dim')}/{hp.get('heads')}"
        sched_s = str(hp.get("lr_schedule", "cosine"))
        g_val = hp.get("graph_grid_size")
        grid_s = f"{g_val}x{g_val}" if g_val is not None else "-"
        ffn_s = str(hp.get("ffn_mult")) if hp.get("ffn_mult") is not None else "-"
        pinit_s = str(hp.get("prior_init_scale")) if hp.get("prior_init_scale") is not None else "-"
        fusion_s = str(hp.get("fusion_start_layer")) if hp.get("fusion_start_layer") is not None else "-"
        ece_s = f"{fmt4(ece)}->{fmt4(ts_ece)}" if ece is not None else "N/A"
        rows.append({
            "slot_id": r["slot_id"],
            "state": r.get("state"),
            "is_anchor": bool(r.get("is_anchor", False)),
            "architecture": r.get("architecture"),
            "modality": r.get("modality"),
            "best_epoch": r.get("best_epoch"),
            "epochs_ran": r.get("epochs_ran"),
            "val_macro_auprc": auprc,
            "val_macro_auroc": auroc,
            "val_macro_f1_calibrated": calf1,
            "val_macro_ece": ece,
            "val_temp_macro_ece": ts_ece,
            "val_macro_brier": r.get("val_macro_brier"),
            "val_temp_macro_brier": r.get("val_temp_macro_brier"),
            "val_loss": vloss,
            "duration_sec": r.get("duration_sec"),
            **{f"hp_{k}": v for k, v in hp.items()},
        })
        md_lines.append(
            f"| {r['slot_id']:03d} | {r.get('state')} | {'Y' if r.get('is_anchor') else '-'} | "
            f"{r.get('best_epoch', '-')}/{r.get('epochs_ran', '-')} | {fmt4(auprc)} | {fmt4(auroc)} | "
            f"{fmt4(calf1)} | {ece_s} | {fmt4(vloss)} | {fmt_lr(hp.get('lr'))} | {fmt_lr(hp.get('backbone_lr'))} | {sched_s} | "
            f"{dim_h} | {grid_s} | {hp.get('num_layers')} | {ffn_s} | {pinit_s} | {hp.get('dropout')} | {float(hp.get('weight_decay', 0.0)):.3f} | "
            f"{hp.get('drop_path_rate')} | {hp.get('ema_decay')} | {hp.get('kd_feat_weight')} | "
            f"{hp.get('warmup_epochs')} | {fusion_s} |"
        )

    pd.DataFrame(rows).to_csv(out_dir / "optuna_summary.csv", index=False)
    n_complete = sum(1 for r in records if r.get("state") == "COMPLETE")
    n_pruned = sum(1 for r in records if r.get("state") == "PRUNED")
    md_text = (
        f"# Optuna Tuning Summary ({n_complete} complete, {n_pruned} pruned, {len(records)} total)\n\n"
        + "\n".join(md_lines)
        + "\n"
    )
    (out_dir / "optuna_summary.md").write_text(md_text, encoding="utf-8")

    best_rec = next((r for r in records if r.get("state") == "COMPLETE"), None)
    if best_rec is not None:
        best_payload = {
            "best_slot_id": best_rec["slot_id"],
            "best_val_macro_auprc": best_rec["val_macro_auprc"],
            "best_val_macro_auroc": best_rec.get("val_macro_auroc"),
            "best_val_macro_f1_calibrated": best_rec.get("val_macro_f1_calibrated"),
            "best_val_macro_ece": best_rec.get("val_macro_ece"),
            "best_val_temp_macro_ece": best_rec.get("val_temp_macro_ece"),
            "best_epoch": best_rec.get("best_epoch"),
            "architecture": best_rec.get("architecture"),
            "modality": best_rec.get("modality"),
            "hyperparameters": best_rec.get("hyperparameters"),
            "command_powershell": _build_train_command_str(best_rec, is_windows=True),
            "command_bash": _build_train_command_str(best_rec, is_windows=False),
        }
        write_json(out_dir / "best_hparams.json", best_payload)
        md_text += (
            f"\n## Best Trial: Slot `{best_rec['slot_id']:03d}` "
            f"(Val Macro AUPRC = `{best_rec['val_macro_auprc']:.4f}`)\n\n"
            f"```powershell\n{best_payload['command_powershell']}\n```\n"
        )
        (out_dir / "optuna_summary.md").write_text(md_text, encoding="utf-8")

    print("\n" + md_text)
    print(f"--> Saved Optuna summaries to {out_dir}")
    return best_rec


def _build_model(
    args: argparse.Namespace,
    hp: Dict[str, Any],
    demo_specs: Any,
    adaptive_biases: np.ndarray,
    train_dataset: BRSETGraphDataset,
    use_context: bool,
    use_image_features: bool,
    grad_checkpointing: bool,
) -> nn.Module:
    common_kwargs = dict(
        num_labels=len(MULTILABEL_TARGETS),
        demographic_specs=demo_specs,
        hidden_dim=int(hp["hidden_dim"]),
        num_layers=int(hp["num_layers"]),
        dropout=float(hp["dropout"]),
        heads=int(hp["heads"]),
        initial_biases=adaptive_biases,
        use_context=use_context,
        use_image_features=use_image_features,
        image_size=args.image_size,
        patch_size=args.patch_size,
        image_encoder=args.image_encoder,
        pretrained_encoder=True,
        freeze_image_backbone=False,
        grad_checkpointing=grad_checkpointing,
        drop_path_rate=float(hp["drop_path_rate"]),
        ffn_mult=int(hp["ffn_mult"]) if hp.get("ffn_mult") is not None else 2,
    )
    if args.architecture == "late_fusion_mlp":
        return LateFusionModel(**common_kwargs)
    if args.architecture == "query2label":
        return Query2LabelModel(
            **common_kwargs,
            graph_grid_size=hp.get("graph_grid_size"),
        )
    if args.architecture == "unified_vit":
        return UnifiedMultimodalGraphTransformer(
            **common_kwargs,
            demo_corr_matrix=train_dataset.demo_corr_matrix,
            label_corr_matrix=train_dataset.label_corr_matrix,
            label_only_final=bool(args.label_only_final),
            fusion_start_layer=int(hp["fusion_start_layer"] or 0),
            prior_init_scale=float(hp["prior_init_scale"]) if hp.get("prior_init_scale") is not None else 0.0,
        )
    return PatientGraphModel(
        **common_kwargs,
        demo_corr_matrix=train_dataset.demo_corr_matrix,
        label_corr_matrix=train_dataset.label_corr_matrix,
        label_only_final=bool(args.label_only_final),
        graph_grid_size=hp.get("graph_grid_size"),
        prior_init_scale=float(hp["prior_init_scale"]) if hp.get("prior_init_scale") is not None else 1.0,
    )


def _build_optimizer(
    model: nn.Module,
    kd_patch_proj: Optional[nn.Module],
    hp: Dict[str, Any],
    is_pretrained_vit: bool,
    use_image_features: bool,
) -> torch.optim.Optimizer:
    lr = float(hp["lr"])
    wd = float(hp["weight_decay"])
    bb_lr = float(hp["backbone_lr"]) if hp.get("backbone_lr") is not None else lr
    no_decay_tokens = ("pos_embed", "cls_token", "output_bias", "type_bias", "label_token", "edge_type_bias", "bias_scale")

    def _is_no_decay(name: str, param: torch.Tensor) -> bool:
        return param.ndim <= 1 or name.endswith(".bias") or any(tok in name for tok in no_decay_tokens)

    backbone_mod = getattr(model, "backbone", None)
    if backbone_mod is None and getattr(model, "patch_embed", None) is not None:
        backbone_mod = getattr(model.patch_embed, "backbone", None)

    if is_pretrained_vit and use_image_features and backbone_mod is not None:
        bb_ids = {id(p) for p in backbone_mod.parameters()}
        head_decay, head_no_decay, bb_decay, bb_no_decay = [], [], [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            pair = (bb_decay, bb_no_decay) if id(p) in bb_ids else (head_decay, head_no_decay)
            (pair[1] if _is_no_decay(name, p) else pair[0]).append(p)
        if kd_patch_proj is not None:
            for name, p in kd_patch_proj.named_parameters():
                if not p.requires_grad:
                    continue
                (head_no_decay if _is_no_decay(name, p) else head_decay).append(p)
        param_groups = []
        if head_decay:
            param_groups.append({"params": head_decay, "lr": lr, "weight_decay": wd})
        if head_no_decay:
            param_groups.append({"params": head_no_decay, "lr": lr, "weight_decay": 0.0})
        if bb_decay:
            param_groups.append({"params": bb_decay, "lr": bb_lr, "weight_decay": wd})
        if bb_no_decay:
            param_groups.append({"params": bb_no_decay, "lr": bb_lr, "weight_decay": 0.0})
        return torch.optim.AdamW(param_groups, lr=lr)

    decay_p, no_decay_p = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay_p if _is_no_decay(name, p) else decay_p).append(p)
    if kd_patch_proj is not None:
        for name, p in kd_patch_proj.named_parameters():
            if not p.requires_grad:
                continue
            (no_decay_p if _is_no_decay(name, p) else decay_p).append(p)
    param_groups = []
    if decay_p:
        param_groups.append({"params": decay_p, "lr": lr, "weight_decay": wd})
    if no_decay_p:
        param_groups.append({"params": no_decay_p, "lr": lr, "weight_decay": 0.0})
    return torch.optim.AdamW(param_groups, lr=lr)


def _current_best_auprc(records_dir: Path) -> float:
    best = -1.0
    if not records_dir.is_dir():
        return best
    for fp in records_dir.glob("slot_*.json"):
        try:
            r = json.loads(fp.read_text(encoding="utf-8"))
            if r.get("state") == "COMPLETE" and r.get("val_macro_auprc") is not None:
                best = max(best, float(r["val_macro_auprc"]))
        except Exception:
            continue
    return best


def run_single_trial(
    slot_id: int,
    is_anchor: bool,
    optuna_trial: Optional[optuna.trial.Trial],
    hp: Dict[str, Any],
    optuna_params: Dict[str, Any],
    args: argparse.Namespace,
    output_dir: Path,
    train_loader: Any,
    val_loader: Any,
    train_dataset: BRSETGraphDataset,
    demo_columns: List[str],
    demo_specs: Any,
    pos_weight: torch.Tensor,
    adaptive_biases: np.ndarray,
    kd_teacher_cache: Optional[Dict[str, Any]],
    image_dir: Path,
    mean: List[float],
    std: List[float],
    aspect_preserve: bool,
    grad_checkpointing: bool,
    is_pretrained_vit: bool,
    use_context: bool,
    use_image_features: bool,
    device: torch.device,
    amp_enabled: bool,
) -> Dict[str, Any]:
    """Trains and validates one Optuna trial strictly on the validation split."""
    t_start = time.perf_counter()
    set_seed(args.seed, args.deterministic)

    max_grad_norm = args.max_grad_norm if args.max_grad_norm is not None else (1.0 if is_pretrained_vit else None)
    eff_kd_weight = float(hp.get("kd_feat_weight", 0.0))
    active_kd_cache = kd_teacher_cache if (kd_teacher_cache is not None and eff_kd_weight > 0.0) else None
    warmup_epochs = min(max(1, int(hp["warmup_epochs"])), max(1, args.epochs - 1)) if args.epochs > 1 else 1
    lr_schedule = str(hp.get("lr_schedule", "cosine"))
    ema_decay = float(hp["ema_decay"])

    print(
        f"\n================ TRIAL SLOT {slot_id:03d} ({'ANCHOR' if is_anchor else 'OPTUNA'}) ================\n"
        f"arch={args.architecture} | mod={args.modality} | lr={hp['lr']:.2e} | bb_lr={hp.get('backbone_lr')} | sched={lr_schedule} | "
        f"dim={hp['hidden_dim']} | heads={hp['heads']} | L={hp['num_layers']} | drop={hp['dropout']} | "
        f"wd={hp['weight_decay']:.4f} | dp={hp['drop_path_rate']} | ema={ema_decay} | kd_w={eff_kd_weight} | "
        f"warmup={warmup_epochs} | fusion_start={hp.get('fusion_start_layer')} | grid={hp.get('graph_grid_size')} | "
        f"ffn_mult={hp.get('ffn_mult')} | prior_init={hp.get('prior_init_scale')}"
    )

    records_dir = output_dir / "trial_records"
    records_dir.mkdir(parents=True, exist_ok=True)
    record_path = records_dir / f"slot_{slot_id:03d}.json"
    prev_best_global = _current_best_auprc(records_dir)

    run_config = {
        "experiment": f"optuna_{args.modality}",
        "arch_family": args.architecture,
        "architecture": f"{args.architecture}_{args.image_encoder}" if use_image_features else f"{args.architecture}_ctx_only",
        "image_encoder": args.image_encoder if use_image_features else None,
        "modality": args.modality,
        "use_context": use_context,
        "use_image_features": use_image_features,
        "hidden_dim": int(hp["hidden_dim"]),
        "num_layers": int(hp["num_layers"]),
        "heads": int(hp["heads"]),
        "ffn_mult": int(hp["ffn_mult"]) if hp.get("ffn_mult") is not None else None,
        "prior_init_scale": float(hp["prior_init_scale"]) if hp.get("prior_init_scale") is not None else None,
        "dropout": float(hp["dropout"]),
        "learning_rate": float(hp["lr"]),
        "backbone_lr": hp.get("backbone_lr"),
        "lr_schedule": lr_schedule,
        "weight_decay": float(hp["weight_decay"]),
        "drop_path_rate": float(hp["drop_path_rate"]),
        "ema_decay": ema_decay,
        "kd_feat_weight": eff_kd_weight,
        "teacher_model": args.teacher_model if active_kd_cache is not None else None,
        "warmup_epochs": warmup_epochs,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "image_size": args.image_size,
        "patch_size": args.patch_size,
        "graph_grid_size": hp.get("graph_grid_size"),
        "aspect_preserve": aspect_preserve,
        "image_dir": str(image_dir),
        "norm_mean": mean,
        "norm_std": std,
        "fundus_aug": bool(args.fundus_aug),
        "hflip": bool(args.hflip),
        "label_only_final": bool(args.label_only_final) if args.architecture in ("sdpa", "unified_vit") else None,
        "fusion_start_layer": int(hp["fusion_start_layer"]) if args.architecture == "unified_vit" else None,
        "use_edge_type_bias": True if args.architecture in ("sdpa", "unified_vit") else None,
        "use_gaussian_bias": True if args.architecture in ("sdpa", "unified_vit") else None,
        "use_demo_corr": True if args.architecture in ("sdpa", "unified_vit") else None,
        "use_label_corr": True if args.architecture in ("sdpa", "unified_vit") else None,
        "n_patches": (args.image_size // args.patch_size) ** 2 if use_image_features else 0,
        "n_patient_vars": len(demo_columns),
        "demo_columns": demo_columns,
        "demo_specs": [ds.__dict__ for ds in demo_specs],
        "labels": MULTILABEL_TARGETS,
        "train_manifest": args.train_manifest,
        "validation_manifest": args.validation_manifest,
        "seed": args.seed,
        "slot_id": slot_id,
    }

    wandb_run = start_wandb_run(
        project=args.wandb_project,
        run_name=f"{args.study_name}_slot{slot_id:03d}",
        config={**run_config, "optuna_params": optuna_params, "is_anchor": is_anchor},
        output_dir=output_dir / "wandb_trials" / f"slot_{slot_id:03d}",
        entity=args.wandb_entity,
        group=args.study_name,
        tags=["optuna", args.architecture, args.modality, "anchor" if is_anchor else "search"],
        mode=args.wandb_mode,
    )

    model: Optional[nn.Module] = None
    kd_patch_proj: Optional[nn.Module] = None
    optimizer: Optional[torch.optim.Optimizer] = None
    model_ema: Optional[ModelEMA] = None
    best_state_cpu: Optional[Dict[str, torch.Tensor]] = None
    best_auprc = -1.0
    best_epoch = 0
    epochs_ran = 0
    pruned = False
    intermediate_values: Dict[int, float] = {}

    try:
        model = _build_model(
            args=args,
            hp=hp,
            demo_specs=demo_specs,
            adaptive_biases=adaptive_biases,
            train_dataset=train_dataset,
            use_context=use_context,
            use_image_features=use_image_features,
            grad_checkpointing=grad_checkpointing,
        ).to(device)

        run_config["hidden_dim"] = int(model.hidden_dim)
        run_config["num_layers"] = int(getattr(model, "depth", hp["num_layers"]))
        run_config["heads"] = int(getattr(model, "num_heads", hp["heads"]))
        run_config["graph_grid_size"] = getattr(model, "graph_grid_size", None) if use_image_features else None
        run_config["n_patches"] = int(model.n_patches) if use_image_features else 0

        if active_kd_cache is not None:
            patch_tok_dim = int(getattr(model, "patch_token_dim", model.hidden_dim))
            kd_patch_proj = nn.Linear(patch_tok_dim, int(active_kd_cache["teacher_dim"])).to(device)

        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = _build_optimizer(model, kd_patch_proj, hp, is_pretrained_vit, use_image_features)
        model_ema = ModelEMA(model, decay=ema_decay) if ema_decay > 0.0 else None
        scaler = make_grad_scaler(amp_enabled)

        warmup_sched = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_epochs
        )
        if lr_schedule == "cosine" and args.epochs > warmup_epochs:
            cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=(args.epochs - warmup_epochs), eta_min=1e-6
            )
            scheduler: Any = torch.optim.lr_scheduler.SequentialLR(
                optimizer, schedulers=[warmup_sched, cosine_sched], milestones=[warmup_epochs]
            )
        else:
            scheduler = warmup_sched

        no_improve = 0
        for epoch in range(1, args.epochs + 1):
            epochs_ran = epoch
            train_res = graph_epoch(
                model=model,
                loader=train_loader,
                criterion=criterion,
                device=device,
                amp_enabled=amp_enabled,
                label_columns=MULTILABEL_TARGETS,
                optimizer=optimizer,
                scaler=scaler,
                desc=f"[S{slot_id:03d}] E{epoch:02d} Tr",
                threshold=args.threshold,
                max_grad_norm=max_grad_norm,
                kd_teacher_cache=active_kd_cache,
                kd_feat_weight=eff_kd_weight,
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
                desc=f"[S{slot_id:03d}] E{epoch:02d} Va",
                threshold=args.threshold,
            )
            val_auprc = float(val_res["summary"]["macro_auprc"])
            val_auroc = float(val_res["summary"]["macro_auroc"])
            val_loss = float(val_res["loss"])
            intermediate_values[epoch] = val_auprc

            is_best = val_auprc > best_auprc
            if is_best:
                best_auprc = val_auprc
                best_epoch = epoch
                no_improve = 0
                best_state_cpu = {k: v.detach().cpu().clone() for k, v in eval_model.state_dict().items()}
            else:
                no_improve += 1

            print(
                f"  [S{slot_id:03d}] Ep {epoch:02d}/{args.epochs:02d} | TrLoss {train_res['loss']:.4f} | "
                f"VaLoss {val_loss:.4f} | VaAUPRC {val_auprc:.4f} | VaAUROC {val_auroc:.4f}"
                + (" *BEST*" if is_best else "")
            )
            if wandb_run is not None and wandb is not None:
                wandb.log({
                    "epoch": epoch,
                    "train/loss": float(train_res["loss"]),
                    "val/loss": val_loss,
                    "val/macro_auprc": val_auprc,
                    "val/macro_auroc": val_auroc,
                    "lr": float(optimizer.param_groups[0]["lr"]),
                }, step=epoch)

            if optuna_trial is not None:
                optuna_trial.report(val_auprc, step=epoch)
                if epoch >= args.prune_warmup_epochs and optuna_trial.should_prune():
                    pruned = True
                    print(f"  --> [S{slot_id:03d}] PRUNED at epoch {epoch:02d} (val_auprc={val_auprc:.4f}, best={best_auprc:.4f})")
                    break

            if args.early_stopping_patience > 0 and no_improve >= args.early_stopping_patience:
                print(f"  --> [S{slot_id:03d}] Early stopped at epoch {epoch:02d} (best={best_auprc:.4f} at ep {best_epoch})")
                break

        record: Dict[str, Any] = {
            "slot_id": slot_id,
            "is_anchor": is_anchor,
            "state": "PRUNED" if pruned else "COMPLETE",
            "architecture": args.architecture,
            "modality": args.modality,
            "image_encoder": args.image_encoder if use_image_features else None,
            "image_size": args.image_size,
            "patch_size": args.patch_size,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "fundus_aug": bool(args.fundus_aug),
            "hflip": bool(args.hflip),
            "teacher_model": args.teacher_model if active_kd_cache is not None else None,
            "best_epoch": best_epoch,
            "epochs_ran": epochs_ran,
            "val_macro_auprc": best_auprc,
            "intermediate_values": {str(k): v for k, v in intermediate_values.items()},
            "optuna_params": optuna_params,
            "hyperparameters": {
                **hp,
                "hidden_dim": int(run_config["hidden_dim"]),
                "num_layers": int(run_config["num_layers"]),
                "heads": int(run_config["heads"]),
            },
            "duration_sec": round(time.perf_counter() - t_start, 2),
        }

        if (not pruned) and best_state_cpu is not None:
            model.load_state_dict(best_state_cpu, strict=True)
            final_val = graph_epoch(
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=device,
                amp_enabled=amp_enabled,
                label_columns=MULTILABEL_TARGETS,
                optimizer=None,
                scaler=None,
                desc=f"[S{slot_id:03d}] Calib",
                threshold=args.threshold,
            )
            best_thr, _ = find_optimal_thresholds(
                targets=final_val["targets"],
                probabilities=final_val["probabilities"],
                label_names=MULTILABEL_TARGETS,
                step=args.threshold_step,
            )
            val_mf, val_sum, _ = evaluate_multilabel_predictions(
                targets=final_val["targets"],
                probabilities=final_val["probabilities"],
                label_names=MULTILABEL_TARGETS,
                thresholds=best_thr,
            )
            temps = fit_temperature_scaling(final_val["logits"], final_val["targets"])
            ts_probs = apply_temperature_scaling(final_val["logits"], temps)
            _, ts_sum, _ = evaluate_multilabel_predictions(
                targets=final_val["targets"],
                probabilities=ts_probs,
                label_names=MULTILABEL_TARGETS,
                thresholds=best_thr,
            )

            record.update({
                "val_loss": float(final_val["loss"]),
                "val_macro_auprc": float(val_sum["macro_auprc"]),
                "val_macro_auroc": float(val_sum["macro_auroc"]),
                "val_macro_f1_calibrated": float(val_sum["macro_f1"]),
                "val_macro_ece": float(val_sum["macro_ece"]),
                "val_macro_brier": float(val_sum["macro_brier"]),
                "val_temp_macro_ece": float(ts_sum["macro_ece"]),
                "val_temp_macro_brier": float(ts_sum["macro_brier"]),
                "temperatures": temps.tolist(),
                "optimal_thresholds": best_thr.tolist(),
                "per_label": build_per_label_dict(val_mf),
            })

            ckpt_payload = {
                "epoch": best_epoch,
                "model_state_dict": best_state_cpu,
                "macro_auprc": float(val_sum["macro_auprc"]),
                "macro_auroc": float(val_sum["macro_auroc"]),
                "hyperparameters": run_config,
            }
            if args.save_checkpoints == "all":
                cdir = output_dir / "checkpoints" / f"slot_{slot_id:03d}"
                cdir.mkdir(parents=True, exist_ok=True)
                torch.save(ckpt_payload, cdir / "checkpoint_best_macro_auprc.pt")
                write_json(cdir / "run_config.json", run_config)
                write_json(cdir / "best_val_eval_results.json", record)
            elif args.save_checkpoints == "best_only" and float(val_sum["macro_auprc"]) > prev_best_global:
                lock_path = str(output_dir / "best_ckpt.lock")
                with filelock.FileLock(lock_path):
                    if float(val_sum["macro_auprc"]) > _current_best_auprc(records_dir):
                        torch.save(ckpt_payload, output_dir / "checkpoint_best_macro_auprc.pt")
                        write_json(output_dir / "run_config.json", run_config)
                        write_json(output_dir / "best_checkpoint_meta.json", {"slot_id": slot_id, "val_macro_auprc": float(val_sum["macro_auprc"])})

        write_json(record_path, record)
        return record
    finally:
        finish_wandb_run(wandb_run)
        del model, kd_patch_proj, optimizer, model_ema, best_state_cpu
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()

    if args.summarize_only:
        source_dirs = args.merge_dirs or ([args.output_dir] if args.output_dir is not None else [])
        if not source_dirs:
            raise ValueError("--summarize-only requires --output-dir or --merge-dirs.")
        out_dir = (args.output_dir or source_dirs[0]).expanduser().resolve()
        summarize_optuna_results(source_dirs, out_dir)
        return

    if args.root is None:
        raise ValueError("--root is required unless --summarize-only is set.")

    root = args.root.expanduser().resolve()
    prepared_dir = (args.prepared_dir or (root / "prepared")).expanduser().resolve()
    if args.image_dir is not None:
        image_dir = args.image_dir.expanduser().resolve()
    elif args.image_size > 512:
        sized = root / f"fundus_photos_{args.image_size}"
        image_dir = (sized if sized.is_dir() else (root / "fundus_photos")).resolve()
    else:
        image_dir = (root / "fundus_photos_512").resolve()

    args.study_name = args.study_name or f"optuna_v3_{args.architecture}_{args.modality}_ep{args.epochs}_s{args.seed}"
    output_dir = (args.output_dir or (root / "runs" / args.study_name)).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    records_dir = output_dir / "trial_records"
    records_dir.mkdir(parents=True, exist_ok=True)

    use_context = args.modality in ("ctx_only", "img_ctx")
    use_image_features = args.modality in ("image_only", "img_ctx")
    is_pretrained_vit = args.image_encoder in ("retfound_mae", "vit_small_patch16")
    use_kd = (args.teacher_model != "none") and use_image_features
    if args.architecture == "unified_vit" and (not use_image_features or args.image_encoder not in ("vit_small_patch16", "retfound_mae")):
        raise ValueError("--architecture unified_vit requires image features and a pretrained ViT encoder.")

    aspect_preserve = bool(args.aspect_preserve) if args.aspect_preserve is not None else (args.image_size > 512)
    grad_checkpointing = bool(
        args.grad_checkpointing
        or (args.image_encoder == "retfound_mae" and args.image_size > 224)
        or (args.image_encoder == "vit_small_patch16" and args.image_size > 512)
    )

    device = select_device(args.device)
    amp_enabled = (not args.no_amp) and device.type == "cuda"
    set_seed(args.seed, args.deterministic)
    print_runtime(device)

    # 1. Load TRAIN + VALIDATION splits ONLY (never test split during tuning)
    train_frame = pd.read_csv(prepared_dir / args.train_manifest)
    val_frame = pd.read_csv(prepared_dir / args.validation_manifest)
    train_frame, top_comorb = preprocess_comorbidities(train_frame, top_k=20)
    val_frame, _ = preprocess_comorbidities(val_frame, valid_comorb=top_comorb)
    demo_columns = infer_demographic_columns(train_frame, None, MULTILABEL_TARGETS)
    demo_specs = fit_demographic_specs(train_frame, demo_columns)

    mean, std = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]) if args.image_encoder == "retfound_mae" else ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    resize_tf = LetterboxSquareResize(args.image_size) if aspect_preserve else transforms.Resize((args.image_size, args.image_size))
    train_steps = [resize_tf]
    if args.fundus_aug:
        train_steps.extend([
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.02),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))], p=0.2),
        ])
    train_steps.extend([transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)])
    if args.fundus_aug:
        train_steps.append(transforms.RandomErasing(p=0.25, scale=(0.02, 0.12), ratio=(0.3, 3.3), value=0.0))
    train_tf = transforms.Compose(train_steps)
    val_tf = transforms.Compose([resize_tf, transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)])

    ds_kwargs = dict(
        image_dir=image_dir,
        target_cols=MULTILABEL_TARGETS,
        demo_cols=demo_columns,
        demo_specs=demo_specs,
        image_size=args.image_size,
        patch_size=args.patch_size,
        prediction_level="image",
        train_frame=train_frame,
        load_images=use_image_features,
        validate_paths=False,
    )
    train_dataset = BRSETGraphDataset(
        data=train_frame,
        transform=train_tf if use_image_features else None,
        return_sample_meta=use_kd,
        random_hflip=bool(use_image_features and args.hflip),
        **ds_kwargs,
    )
    val_dataset = BRSETGraphDataset(
        data=val_frame,
        transform=val_tf if use_image_features else None,
        **ds_kwargs,
    )

    worker_count = args.num_workers if use_image_features else min(2, args.num_workers)
    kd_teacher_cache = None
    if use_kd:
        lb_suffix = "_lb" if aspect_preserve else ""
        teacher_cache_path = (
            args.teacher_cache_path.expanduser().resolve()
            if args.teacher_cache_path is not None
            else (root / "runs" / f"teacher_cache_raw_{args.teacher_model}_img{args.teacher_image_size}_g{args.teacher_spatial_grid}{lb_suffix}.pt")
        )
        lock_path = str(teacher_cache_path) + ".lock"
        with filelock.FileLock(lock_path):
            kd_teacher_cache = build_or_load_raw_teacher_cache(
                teacher_model_name=args.teacher_model,
                teacher_img_size=args.teacher_image_size,
                spatial_grid=args.teacher_spatial_grid,
                cache_path=teacher_cache_path,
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

    if args.prepare_cache_only:
        print("--> --prepare-cache-only completed.")
        return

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

    train_targets = np.vstack([s["label_vector"] for s in train_dataset.samples])
    pos_weight = calculate_positive_weights(train_targets).to(device)
    pos_counts = np.maximum(train_targets.sum(axis=0), 1.0)
    neg_counts = np.maximum(train_targets.shape[0] - pos_counts, 1.0)
    adaptive_biases = np.log(pos_counts / neg_counts).astype(np.float32)

    # 2. Initialize Distributed Optuna Study (per-shard seed + constant_liar avoids parallel duplicates)
    split_indices = _resolve_split_indices(args)
    worker_seed = args.seed + 1009 * split_indices[0]
    storage = _create_optuna_storage(args.storage, output_dir)
    study = optuna.create_study(
        study_name=args.study_name,
        storage=storage,
        direction="maximize",
        sampler=_build_sampler(args.sampler, worker_seed),
        pruner=_build_pruner(args.pruner, args.prune_warmup_epochs),
        load_if_exists=True,
    )
    distributions = get_search_distributions(
        args.architecture,
        is_pretrained_vit,
        use_image_features,
        use_kd,
        image_size=args.image_size,
        patch_size=args.patch_size,
        teacher_spatial_grid=args.teacher_spatial_grid,
    )
    if args.import_records:
        import_external_records(study, args.import_records, distributions)

    slots = _assigned_slots(args.total_trials, args.split_total, split_indices)
    anchors = get_anchor_configs(
        args.architecture,
        is_pretrained_vit,
        use_image_features,
        use_kd,
        image_size=args.image_size,
        patch_size=args.patch_size,
        teacher_spatial_grid=args.teacher_spatial_grid,
    )

    print("===================================================================")
    print(f" OPTUNA HPO STUDY: {args.study_name}")
    print("===================================================================")
    print(f"Arch: {args.architecture} | Modality: {args.modality} | Epochs: {args.epochs} (Patience: {args.early_stopping_patience})")
    print(f"Total Budget: {args.total_trials} | Split Total: {args.split_total} | Assigned Split(s): {split_indices}")
    print(f"Assigned Global Slots: {slots}")
    print(f"Storage: {args.storage} | Sampler: {args.sampler} | Pruner: {args.pruner} | Output: {output_dir}")

    for slot in slots:
        rec_path = records_dir / f"slot_{slot:03d}.json"
        if args.skip_existing and rec_path.exists():
            try:
                existing = json.loads(rec_path.read_text(encoding="utf-8"))
                if existing.get("state") in ("COMPLETE", "PRUNED"):
                    print(f"[SKIP] Slot {slot:03d} already finished ({existing.get('state')}, val_auprc={existing.get('val_macro_auprc')}).")
                    continue
            except Exception:
                pass

        is_anchor = slot < len(anchors)
        if is_anchor:
            optuna_params = dict(anchors[slot])
            fixed = optuna.trial.FixedTrial(optuna_params)
            hp = sample_hyperparams(
                fixed,
                args.architecture,
                is_pretrained_vit,
                use_image_features,
                use_kd,
                image_size=args.image_size,
                patch_size=args.patch_size,
                teacher_spatial_grid=args.teacher_spatial_grid,
            )
            optuna_trial = None
        else:
            optuna_trial = study.ask()
            optuna_trial.set_user_attr("slot_id", slot)
            hp = sample_hyperparams(
                optuna_trial,
                args.architecture,
                is_pretrained_vit,
                use_image_features,
                use_kd,
                image_size=args.image_size,
                patch_size=args.patch_size,
                teacher_spatial_grid=args.teacher_spatial_grid,
            )
            optuna_params = dict(optuna_trial.params)

        rec = run_single_trial(
            slot_id=slot,
            is_anchor=is_anchor,
            optuna_trial=optuna_trial,
            hp=hp,
            optuna_params=optuna_params,
            args=args,
            output_dir=output_dir,
            train_loader=train_loader,
            val_loader=val_loader,
            train_dataset=train_dataset,
            demo_columns=demo_columns,
            demo_specs=demo_specs,
            pos_weight=pos_weight,
            adaptive_biases=adaptive_biases,
            kd_teacher_cache=kd_teacher_cache,
            image_dir=image_dir,
            mean=mean,
            std=std,
            aspect_preserve=aspect_preserve,
            grad_checkpointing=grad_checkpointing,
            is_pretrained_vit=is_pretrained_vit,
            use_context=use_context,
            use_image_features=use_image_features,
            device=device,
            amp_enabled=amp_enabled,
        )

        if is_anchor:
            existing_slots = {int(t.user_attrs["slot_id"]) for t in study.trials if "slot_id" in t.user_attrs}
            if slot not in existing_slots:
                ft = optuna.trial.create_trial(
                    params={k: optuna_params[k] for k in distributions},
                    distributions=distributions,
                    value=float(rec["val_macro_auprc"]),
                    intermediate_values={int(k): float(v) for k, v in rec["intermediate_values"].items()},
                    state=optuna.trial.TrialState.COMPLETE,
                    user_attrs={"slot_id": slot, "is_anchor": True},
                )
                study.add_trial(ft)
        else:
            assert optuna_trial is not None
            if rec["state"] == "PRUNED":
                study.tell(optuna_trial, state=optuna.trial.TrialState.PRUNED)
            else:
                study.tell(optuna_trial, float(rec["val_macro_auprc"]), state=optuna.trial.TrialState.COMPLETE)

    summarize_optuna_results(source_dirs=[output_dir], out_dir=output_dir)


if __name__ == "__main__":
    main()

