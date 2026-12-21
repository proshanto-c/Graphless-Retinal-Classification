#!/usr/bin/env python3
"""
Phase 2 De-Confounding & Ablation Suite Runner + Table Summarizer.

Executes matched experiments in `train_poc_multilabel.py` under identical backbones,
regularization, EMA, synchronized OD<->OS flipping, and RETFound raw KD recipes across:
  - Ladder (`ladder`): Plain ViT -> +Reg/EMA/Aug -> +Sync-HFlip -> +RETFound KD (MLP) -> Query2Label -> SDPA (no priors) -> SDPA (full)
  - Modality (`modality`): `img_ctx` vs `image_only` vs `ctx_only` per architecture
  - Structural Priors (`priors`): Leave-one-out ablation over `edge_type_bias`, `gaussian_bias`, `demo_corr`, `label_corr`

Usage Examples:
  python run_phase2_ablations.py --root "data/BRSET" --suite core
  python run_phase2_ablations.py --root "data/BRSET" --suite all --seeds 42 123 456
  python run_phase2_ablations.py --root "data/BRSET" --suite all --summarize-only
"""

import argparse
import json
import math
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

MULTILABEL_TARGETS = [
    "increased_cup_disc",
    "drusens",
    "diabetic_retinopathy",
    "macular_edema",
    "scar",
    "amd",
    "myopic_fundus",
]


@dataclass(frozen=True)
class ExperimentSpec:
    key: str
    group: str
    description: str
    architecture: str
    modality: str
    use_reg: bool
    use_hflip: bool
    use_kd: bool
    extra_args: Tuple[str, ...] = ()
    override_epochs: Optional[int] = None
    override_warmup: Optional[int] = None
    override_patience: Optional[int] = None
    override_num_layers: Optional[int] = None


ALL_EXPERIMENTS: List[ExperimentSpec] = [
    # --- Ladder (one factor at a time) ---
    ExperimentSpec(
        key="l0_vit_plain",
        group="ladder",
        description="ViT-S LateMLP baseline (no Reg/EMA/Aug, no HFlip, no KD)",
        architecture="late_fusion_mlp",
        modality="img_ctx",
        use_reg=False,
        use_hflip=False,
        use_kd=False,
    ),
    ExperimentSpec(
        key="l1_plus_reg_ema_aug",
        group="ladder",
        description="+ DropPath(0.1), WD(0.05), FundusAug, EMA(0.995)",
        architecture="late_fusion_mlp",
        modality="img_ctx",
        use_reg=True,
        use_hflip=False,
        use_kd=False,
    ),
    ExperimentSpec(
        key="l2_plus_sync_hflip",
        group="ladder",
        description="+ Synchronized OD<->OS Horizontal Flip",
        architecture="late_fusion_mlp",
        modality="img_ctx",
        use_reg=True,
        use_hflip=True,
        use_kd=False,
    ),
    ExperimentSpec(
        key="l3_mlp_full_kd",
        group="ladder",
        description="+ Stock RETFound_MAE Raw KD (Matched LateFusionMLP)",
        architecture="late_fusion_mlp",
        modality="img_ctx",
        use_reg=True,
        use_hflip=True,
        use_kd=True,
    ),
    ExperimentSpec(
        key="l4_q2l_full_kd",
        group="ladder",
        description="Matched Query2Label Cross-Attention Decoder + Full KD Recipe",
        architecture="query2label",
        modality="img_ctx",
        use_reg=True,
        use_hflip=True,
        use_kd=True,
    ),
    ExperimentSpec(
        key="l5_sdpa_nopriors",
        group="ladder",
        description="SDPA Fusion without Structural Edge/Correlation Priors + KD",
        architecture="sdpa",
        modality="img_ctx",
        use_reg=True,
        use_hflip=True,
        use_kd=True,
        extra_args=("--no-edge-type-bias", "--no-gaussian-bias", "--no-demo-corr", "--no-label-corr"),
    ),
    ExperimentSpec(
        key="l6_sdpa_full",
        group="ladder",
        description="Full SDPA Model (Label-Only Final + Structural Priors + KD)",
        architecture="sdpa",
        modality="img_ctx",
        use_reg=True,
        use_hflip=True,
        use_kd=True,
    ),
    # --- Modality Ablations ---
    ExperimentSpec(
        key="m_mlp_img_only",
        group="modality",
        description="LateFusionMLP image_only + Full KD Recipe",
        architecture="late_fusion_mlp",
        modality="image_only",
        use_reg=True,
        use_hflip=True,
        use_kd=True,
    ),
    ExperimentSpec(
        key="m_q2l_img_only",
        group="modality",
        description="Query2Label image_only + Full KD Recipe",
        architecture="query2label",
        modality="image_only",
        use_reg=True,
        use_hflip=True,
        use_kd=True,
    ),
    ExperimentSpec(
        key="m_sdpa_img_only",
        group="modality",
        description="SDPA image_only + Full KD Recipe",
        architecture="sdpa",
        modality="image_only",
        use_reg=True,
        use_hflip=True,
        use_kd=True,
    ),
    ExperimentSpec(
        key="m_mlp_ctx_only",
        group="modality",
        description="LateFusionMLP ctx_only (tabular clinical metadata only)",
        architecture="late_fusion_mlp",
        modality="ctx_only",
        use_reg=False,
        use_hflip=False,
        use_kd=False,
        extra_args=("--drop-path-rate", "0.0", "--weight-decay", "0.05", "--ema-decay", "0.995"),
    ),
    ExperimentSpec(
        key="m_sdpa_ctx_only",
        group="modality",
        description="SDPA ctx_only (tabular clinical metadata only)",
        architecture="sdpa",
        modality="ctx_only",
        use_reg=False,
        use_hflip=False,
        use_kd=False,
        extra_args=("--drop-path-rate", "0.0", "--weight-decay", "0.05", "--ema-decay", "0.995"),
    ),
    # --- Leave-One-Out Structural Priors ---
    ExperimentSpec(
        key="p_no_edge_type",
        group="priors",
        description="SDPA without edge_type_bias",
        architecture="sdpa",
        modality="img_ctx",
        use_reg=True,
        use_hflip=True,
        use_kd=True,
        extra_args=("--no-edge-type-bias",),
    ),
    ExperimentSpec(
        key="p_no_gaussian",
        group="priors",
        description="SDPA without 2D gaussian_bias",
        architecture="sdpa",
        modality="img_ctx",
        use_reg=True,
        use_hflip=True,
        use_kd=True,
        extra_args=("--no-gaussian-bias",),
    ),
    ExperimentSpec(
        key="p_no_demo_corr",
        group="priors",
        description="SDPA without demo_corr prior",
        architecture="sdpa",
        modality="img_ctx",
        use_reg=True,
        use_hflip=True,
        use_kd=True,
        extra_args=("--no-demo-corr",),
    ),
    ExperimentSpec(
        key="p_no_label_corr",
        group="priors",
        description="SDPA without label_corr prior",
        architecture="sdpa",
        modality="img_ctx",
        use_reg=True,
        use_hflip=True,
        use_kd=True,
        extra_args=("--no-label-corr",),
    ),
    # --- Unified 12-Layer Multimodal Graph Transformer ---
    ExperimentSpec(
        key="u_unified_full",
        group="unified",
        description="Unified 12-layer Multimodal Graph Transformer (label-only final + graph priors + KD)",
        architecture="unified_vit",
        modality="img_ctx",
        use_reg=True,
        use_hflip=True,
        use_kd=True,
    ),
    ExperimentSpec(
        key="u_unified_nopriors",
        group="unified",
        description="Unified 12-layer Multimodal Graph Transformer without structural graph priors + KD",
        architecture="unified_vit",
        modality="img_ctx",
        use_reg=True,
        use_hflip=True,
        use_kd=True,
        extra_args=("--no-edge-type-bias", "--no-gaussian-bias", "--no-demo-corr", "--no-label-corr"),
    ),
    ExperimentSpec(
        key="u_unified_img_only",
        group="unified",
        description="Unified 12-layer Multimodal Graph Transformer image_only + Full KD Recipe",
        architecture="unified_vit",
        modality="image_only",
        use_reg=True,
        use_hflip=True,
        use_kd=True,
    ),
    # --- Refinement Suite (Late-Layer Unified Fusion, Lighter SDPA, Tighter 20-Epoch Cosine) ---
    ExperimentSpec(
        key="r1_uvit_late9",
        group="refine",
        description="Unified ViT late fusion (blocks 9-11 multimodal, 50ep schedule)",
        architecture="unified_vit",
        modality="img_ctx",
        use_reg=True,
        use_hflip=True,
        use_kd=True,
        extra_args=("--fusion-start-layer", "9"),
    ),
    ExperimentSpec(
        key="r2_uvit_late9_ep20",
        group="refine",
        description="Unified ViT late fusion (blocks 9-11 multimodal, 20ep cosine/warmup=3)",
        architecture="unified_vit",
        modality="img_ctx",
        use_reg=True,
        use_hflip=True,
        use_kd=True,
        extra_args=("--fusion-start-layer", "9"),
        override_epochs=20,
        override_warmup=3,
        override_patience=0,
    ),
    ExperimentSpec(
        key="r3_sdpa_1l_ep20",
        group="refine",
        description="1-layer SDPA with structural priors (20ep cosine/warmup=3)",
        architecture="sdpa",
        modality="img_ctx",
        use_reg=True,
        use_hflip=True,
        use_kd=True,
        override_num_layers=1,
        override_epochs=20,
        override_warmup=3,
        override_patience=0,
    ),
    ExperimentSpec(
        key="r4_sdpa_2l_ep20",
        group="refine",
        description="2-layer SDPA with structural priors (20ep cosine/warmup=3)",
        architecture="sdpa",
        modality="img_ctx",
        use_reg=True,
        use_hflip=True,
        use_kd=True,
        override_num_layers=2,
        override_epochs=20,
        override_warmup=3,
        override_patience=0,
    ),
    ExperimentSpec(
        key="r5_mlp_ep20",
        group="refine",
        description="Matched LateFusionMLP baseline (20ep cosine/warmup=3)",
        architecture="late_fusion_mlp",
        modality="img_ctx",
        use_reg=True,
        use_hflip=True,
        use_kd=True,
        override_epochs=20,
        override_warmup=3,
        override_patience=0,
    ),
]

SPEC_BY_KEY: Dict[str, ExperimentSpec] = {spec.key: spec for spec in ALL_EXPERIMENTS}

SUITE_MAP: Dict[str, List[str]] = {
    "core": [
        "l3_mlp_full_kd",
        "l4_q2l_full_kd",
        "l5_sdpa_nopriors",
        "l6_sdpa_full",
        "m_mlp_img_only",
        "m_q2l_img_only",
        "m_sdpa_img_only",
    ],
    "ladder": [
        "l0_vit_plain",
        "l1_plus_reg_ema_aug",
        "l2_plus_sync_hflip",
        "l3_mlp_full_kd",
        "l4_q2l_full_kd",
        "l5_sdpa_nopriors",
        "l6_sdpa_full",
    ],
    "modality": [
        "l3_mlp_full_kd",
        "m_mlp_img_only",
        "m_mlp_ctx_only",
        "l4_q2l_full_kd",
        "m_q2l_img_only",
        "l6_sdpa_full",
        "m_sdpa_img_only",
        "m_sdpa_ctx_only",
    ],
    "priors": [
        "l6_sdpa_full",
        "l5_sdpa_nopriors",
        "p_no_edge_type",
        "p_no_gaussian",
        "p_no_demo_corr",
        "p_no_label_corr",
    ],
    "unified": [
        "l3_mlp_full_kd",
        "l6_sdpa_full",
        "u_unified_full",
        "u_unified_nopriors",
        "u_unified_img_only",
    ],
    "refine": [
        "l3_mlp_full_kd",
        "l6_sdpa_full",
        "r1_uvit_late9",
        "r2_uvit_late9_ep20",
        "r3_sdpa_1l_ep20",
        "r4_sdpa_2l_ep20",
        "r5_mlp_ep20",
    ],
    "all": [spec.key for spec in ALL_EXPERIMENTS],
}


def parse_args(args: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run and summarize Phase 2 controlled ablations.")
    p.add_argument("--root", type=Path, required=True, help="BRSET dataset root directory.")
    p.add_argument("--suite", type=str, default="core", choices=list(SUITE_MAP.keys()))
    p.add_argument("--only", nargs="+", default=None, help="Explicit subset of experiment keys to run/summarize.")
    p.add_argument("--seeds", type=int, nargs="+", default=[42], help="Random seeds to run.")
    p.add_argument("--output-root", type=Path, default=None, help="Base folder for Phase 2 outputs (default: <root>/runs/phase2_ablations).")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--early-stopping-patience", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--image-size", type=int, default=512)
    p.add_argument("--hidden-dim", type=int, default=192)
    p.add_argument("--num-layers", type=int, default=3)
    p.add_argument("--heads", type=int, default=3)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--teacher-cache-path", type=Path, default=None, help="Shared RETFound raw KD cache path.")
    p.add_argument("--wandb-mode", type=str, default="disabled", choices=["online", "offline", "disabled"])
    p.add_argument("--wandb-project", type=str, default="PoC-Graphless-Multilabel")
    p.add_argument("--eval-test", action="store_true", help="Also evaluate held-out test split (forward to train_poc_multilabel.py).")
    p.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True, help="Skip runs whose target result JSON already exists.")
    p.add_argument("--dry-run", action="store_true", help="Print planned commands without launching training.")
    p.add_argument("--summarize-only", action="store_true", help="Only aggregate existing results into CSV/Markdown tables.")
    return p.parse_args(args)


def build_command(
    spec: ExperimentSpec,
    seed: int,
    run_dir: Path,
    teacher_cache: Path,
    args: argparse.Namespace,
    eval_only: bool = False,
) -> List[str]:
    script_path = Path(__file__).resolve().parent / "train_poc_multilabel.py"
    root_path = args.root.expanduser().resolve()
    eff_epochs = min(args.epochs, spec.override_epochs) if spec.override_epochs is not None else args.epochs
    eff_patience = (
        spec.override_patience
        if (spec.override_patience is not None and spec.override_epochs is not None and args.epochs >= spec.override_epochs)
        else args.early_stopping_patience
    )
    eff_num_layers = spec.override_num_layers if spec.override_num_layers is not None else args.num_layers
    cmd = [
        sys.executable,
        str(script_path),
        "--root", str(root_path),
        "--output-dir", str(run_dir),
        "--architecture", spec.architecture,
        "--modality", spec.modality,
        "--image-encoder", "vit_small_patch16",
        "--image-size", str(args.image_size),
        "--patch-size", "16",
        "--hidden-dim", str(args.hidden_dim),
        "--num-layers", str(eff_num_layers),
        "--heads", str(args.heads),
        "--batch-size", str(args.batch_size),
        "--epochs", str(eff_epochs),
        "--early-stopping-patience", str(eff_patience),
        "--num-workers", str(args.num_workers),
        "--seed", str(seed),
        "--wandb-mode", args.wandb_mode,
        "--wandb-project", args.wandb_project,
        "--wandb-run-name", f"phase2_{spec.key}_s{seed}",
    ]
    if spec.override_warmup is not None:
        eff_warmup = min(spec.override_warmup, max(1, eff_epochs - 1))
        cmd.extend(["--warmup-epochs", str(eff_warmup)])

    if spec.use_reg:
        cmd.extend(["--drop-path-rate", "0.1", "--weight-decay", "0.05", "--fundus-aug", "--ema-decay", "0.995"])
    elif not spec.extra_args or "--weight-decay" not in spec.extra_args:
        cmd.extend(["--drop-path-rate", "0.0", "--weight-decay", "0.01", "--ema-decay", "0.0"])

    cmd.append("--hflip" if spec.use_hflip else "--no-hflip")

    if spec.use_kd:
        cmd.extend(["--teacher-model", "retfound_mae", "--teacher-cache-path", str(teacher_cache)])

    if spec.extra_args:
        cmd.extend(spec.extra_args)

    if eval_only:
        cmd.append("--eval-only")
    if args.eval_test:
        cmd.append("--eval-test")
    return cmd


def _fmt_mean_std(vals: List[float]) -> str:
    clean = [v for v in vals if v is not None and not math.isnan(v)]
    if not clean:
        return "N/A"
    mean = float(np.mean(clean))
    if len(clean) == 1:
        return f"{mean:.4f}"
    std = float(np.std(clean, ddof=1))
    return f"{mean:.4f} ± {std:.4f}"


def _mean_or_nan(vals: List[float]) -> float:
    clean = [v for v in vals if v is not None and not math.isnan(v)]
    return float(np.mean(clean)) if clean else math.nan


def _std_or_nan(vals: List[float]) -> float:
    clean = [v for v in vals if v is not None and not math.isnan(v)]
    return float(np.std(clean, ddof=1)) if len(clean) > 1 else math.nan


def summarize_phase2_runs(
    output_root: Path,
    specs: Sequence[ExperimentSpec],
    seeds: Sequence[int],
) -> None:
    """Aggregates validation/test metrics and per-label modality deltas into CSV & Markdown tables."""
    summary_rows: List[Dict[str, Any]] = []
    loaded_records: Dict[Tuple[str, int], Dict[str, Any]] = {}

    # Load all available result JSONs first so cross-pair deltas can check ALL_EXPERIMENTS if present
    candidate_keys = list(dict.fromkeys([s.key for s in specs] + ["l3_mlp_full_kd", "l4_q2l_full_kd", "l6_sdpa_full", "m_mlp_img_only", "m_q2l_img_only", "m_sdpa_img_only", "u_unified_full", "u_unified_img_only"]))
    for key in candidate_keys:
        for seed in seeds:
            run_dir = output_root / f"{key}_s{seed}"
            val_path = run_dir / "best_val_eval_results.json"
            test_path = run_dir / "test_evaluation_results.json"
            if val_path.exists():
                val_data = json.loads(val_path.read_text(encoding="utf-8"))
                test_data = json.loads(test_path.read_text(encoding="utf-8")) if test_path.exists() else None
                loaded_records[(key, seed)] = {"val": val_data, "test": test_data}

    baseline_val_auprc = _mean_or_nan([
        float(loaded_records[("l3_mlp_full_kd", seed)]["val"]["final_val_macro_auprc"])
        for seed in seeds
        if ("l3_mlp_full_kd", seed) in loaded_records
    ])

    md_summary_lines = [
        "| Key | Group | Arch | Modality | Seeds | Val AUPRC | dVal vs MLP | Val AUROC | Val CalF1 | Val ECE (Raw->TS) | Val Brier (Raw->TS) | Test AUPRC | Test ECE (Raw->TS) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    for spec in specs:
        found_seeds = [s for s in seeds if (spec.key, s) in loaded_records]
        val_auprcs = [float(loaded_records[(spec.key, s)]["val"]["final_val_macro_auprc"]) for s in found_seeds]
        val_aurocs = [float(loaded_records[(spec.key, s)]["val"]["final_val_macro_auroc"]) for s in found_seeds]
        val_f1s = [float(loaded_records[(spec.key, s)]["val"]["final_val_macro_f1_calibrated"]) for s in found_seeds]
        val_eces = [float(loaded_records[(spec.key, s)]["val"].get("final_val_macro_ece", math.nan)) for s in found_seeds]
        val_ts_eces = [float(loaded_records[(spec.key, s)]["val"].get("final_val_temp_macro_ece", math.nan)) for s in found_seeds]
        val_briers = [float(loaded_records[(spec.key, s)]["val"].get("final_val_macro_brier", math.nan)) for s in found_seeds]
        val_ts_briers = [float(loaded_records[(spec.key, s)]["val"].get("final_val_temp_macro_brier", math.nan)) for s in found_seeds]

        test_recs = [loaded_records[(spec.key, s)]["test"] for s in found_seeds if loaded_records[(spec.key, s)]["test"] is not None]
        test_auprcs = [float(t["test_macro_auprc"]) for t in test_recs]
        test_aurocs = [float(t["test_macro_auroc"]) for t in test_recs]
        test_f1s = [float(t["test_macro_f1_calibrated"]) for t in test_recs]
        test_eces = [float(t.get("test_macro_ece", math.nan)) for t in test_recs]
        test_ts_eces = [float(t.get("test_temp_macro_ece", math.nan)) for t in test_recs]
        test_briers = [float(t.get("test_macro_brier", math.nan)) for t in test_recs]
        test_ts_briers = [float(t.get("test_temp_macro_brier", math.nan)) for t in test_recs]

        val_auprc_mean = _mean_or_nan(val_auprcs)
        delta_vs_mlp = (
            (val_auprc_mean - baseline_val_auprc)
            if (not math.isnan(val_auprc_mean) and not math.isnan(baseline_val_auprc))
            else math.nan
        )

        summary_rows.append({
            "key": spec.key,
            "group": spec.group,
            "description": spec.description,
            "architecture": spec.architecture,
            "modality": spec.modality,
            "n_seeds": len(found_seeds),
            "seeds": ",".join(str(s) for s in found_seeds),
            "val_macro_auprc_mean": val_auprc_mean,
            "val_macro_auprc_std": _std_or_nan(val_auprcs),
            "val_dAUPRC_vs_mlp": delta_vs_mlp,
            "val_macro_auroc_mean": _mean_or_nan(val_aurocs),
            "val_macro_f1_calib_mean": _mean_or_nan(val_f1s),
            "val_ece_mean": _mean_or_nan(val_eces),
            "val_temp_ece_mean": _mean_or_nan(val_ts_eces),
            "val_brier_mean": _mean_or_nan(val_briers),
            "val_temp_brier_mean": _mean_or_nan(val_ts_briers),
            "test_macro_auprc_mean": _mean_or_nan(test_auprcs),
            "test_macro_auprc_std": _std_or_nan(test_auprcs),
            "test_macro_auroc_mean": _mean_or_nan(test_aurocs),
            "test_macro_f1_calib_mean": _mean_or_nan(test_f1s),
            "test_ece_mean": _mean_or_nan(test_eces),
            "test_temp_ece_mean": _mean_or_nan(test_ts_eces),
            "test_brier_mean": _mean_or_nan(test_briers),
            "test_temp_brier_mean": _mean_or_nan(test_ts_briers),
        })

        d_str = f"{delta_vs_mlp:+.4f}" if not math.isnan(delta_vs_mlp) else "N/A"
        val_ece_pair = (
            f"{_mean_or_nan(val_eces):.4f}->{_mean_or_nan(val_ts_eces):.4f}"
            if found_seeds
            else "N/A"
        )
        val_brier_pair = (
            f"{_mean_or_nan(val_briers):.4f}->{_mean_or_nan(val_ts_briers):.4f}"
            if found_seeds
            else "N/A"
        )
        test_ece_pair = (
            f"{_mean_or_nan(test_eces):.4f}->{_mean_or_nan(test_ts_eces):.4f}"
            if test_recs
            else "N/A"
        )
        md_summary_lines.append(
            f"| `{spec.key}` | {spec.group} | {spec.architecture} | {spec.modality} | "
            f"{len(found_seeds)}/{len(seeds)} | {_fmt_mean_std(val_auprcs)} | {d_str} | "
            f"{_fmt_mean_std(val_aurocs)} | {_fmt_mean_std(val_f1s)} | {val_ece_pair} | "
            f"{val_brier_pair} | {_fmt_mean_std(test_auprcs)} | {test_ece_pair} |"
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_root / "phase2_summary.csv", index=False)
    md_summary_text = "# Phase 2 Controlled Ablation Summary\n\n" + "\n".join(md_summary_lines) + "\n"
    (output_root / "phase2_summary.md").write_text(md_summary_text, encoding="utf-8")

    # Per-label Modality Deltas (img_ctx - image_only) across architectures
    modality_pairs = [
        ("unified_vit", "u_unified_full", "u_unified_img_only"),
        ("sdpa", "l6_sdpa_full", "m_sdpa_img_only"),
        ("query2label", "l4_q2l_full_kd", "m_q2l_img_only"),
        ("late_fusion_mlp", "l3_mlp_full_kd", "m_mlp_img_only"),
    ]
    delta_rows: List[Dict[str, Any]] = []
    md_delta_lines = [
        "| Arch | Split | Label | img_ctx AUPRC | img_only AUPRC | dAUPRC (ctx-img) | img_ctx AUROC | img_only AUROC | dAUROC |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for arch_name, ctx_key, img_key in modality_pairs:
        paired_seeds = [
            s for s in seeds if (ctx_key, s) in loaded_records and (img_key, s) in loaded_records
        ]
        if not paired_seeds:
            continue
        for split_name in ("val", "test"):
            split_seeds = [
                s for s in paired_seeds
                if loaded_records[(ctx_key, s)][split_name] is not None
                and loaded_records[(img_key, s)][split_name] is not None
            ]
            if not split_seeds:
                continue
            label_deltas_auprc: List[float] = []
            label_deltas_auroc: List[float] = []
            ctx_macro_auprc_vals: List[float] = []
            img_macro_auprc_vals: List[float] = []
            ctx_macro_auroc_vals: List[float] = []
            img_macro_auroc_vals: List[float] = []

            for lbl in MULTILABEL_TARGETS:
                c_auprcs = [float(loaded_records[(ctx_key, s)][split_name]["per_label"][lbl]["AUPRC"]) for s in split_seeds]
                i_auprcs = [float(loaded_records[(img_key, s)][split_name]["per_label"][lbl]["AUPRC"]) for s in split_seeds]
                c_aurocs = [float(loaded_records[(ctx_key, s)][split_name]["per_label"][lbl]["AUROC"]) for s in split_seeds]
                i_aurocs = [float(loaded_records[(img_key, s)][split_name]["per_label"][lbl]["AUROC"]) for s in split_seeds]

                c_auprc = _mean_or_nan(c_auprcs)
                i_auprc = _mean_or_nan(i_auprcs)
                d_auprc = c_auprc - i_auprc
                c_auroc = _mean_or_nan(c_aurocs)
                i_auroc = _mean_or_nan(i_aurocs)
                d_auroc = c_auroc - i_auroc

                ctx_macro_auprc_vals.append(c_auprc)
                img_macro_auprc_vals.append(i_auprc)
                ctx_macro_auroc_vals.append(c_auroc)
                img_macro_auroc_vals.append(i_auroc)
                label_deltas_auprc.append(d_auprc)
                label_deltas_auroc.append(d_auroc)

                delta_rows.append({
                    "architecture": arch_name,
                    "split": split_name,
                    "label": lbl,
                    "n_seeds": len(split_seeds),
                    "img_ctx_auprc": c_auprc,
                    "image_only_auprc": i_auprc,
                    "delta_auprc": d_auprc,
                    "img_ctx_auroc": c_auroc,
                    "image_only_auroc": i_auroc,
                    "delta_auroc": d_auroc,
                })
                md_delta_lines.append(
                    f"| {arch_name} | {split_name} | `{lbl}` | {c_auprc:.4f} | {i_auprc:.4f} | "
                    f"{d_auprc:+.4f} | {c_auroc:.4f} | {i_auroc:.4f} | {d_auroc:+.4f} |"
                )

            macro_c_auprc = _mean_or_nan(ctx_macro_auprc_vals)
            macro_i_auprc = _mean_or_nan(img_macro_auprc_vals)
            macro_d_auprc = _mean_or_nan(label_deltas_auprc)
            macro_c_auroc = _mean_or_nan(ctx_macro_auroc_vals)
            macro_i_auroc = _mean_or_nan(img_macro_auroc_vals)
            macro_d_auroc = _mean_or_nan(label_deltas_auroc)
            delta_rows.append({
                "architecture": arch_name,
                "split": split_name,
                "label": "MACRO",
                "n_seeds": len(split_seeds),
                "img_ctx_auprc": macro_c_auprc,
                "image_only_auprc": macro_i_auprc,
                "delta_auprc": macro_d_auprc,
                "img_ctx_auroc": macro_c_auroc,
                "image_only_auroc": macro_i_auroc,
                "delta_auroc": macro_d_auroc,
            })
            md_delta_lines.append(
                f"| {arch_name} | {split_name} | **MACRO** | {macro_c_auprc:.4f} | {macro_i_auprc:.4f} | "
                f"{macro_d_auprc:+.4f} | {macro_c_auroc:.4f} | {macro_i_auroc:.4f} | {macro_d_auroc:+.4f} |"
            )

    delta_df = pd.DataFrame(delta_rows)
    delta_df.to_csv(output_root / "phase2_modality_deltas.csv", index=False)
    md_delta_text = "# Phase 2 Per-Label Modality Deltas (img_ctx - image_only)\n\n" + "\n".join(md_delta_lines) + "\n"
    (output_root / "phase2_modality_deltas.md").write_text(md_delta_text, encoding="utf-8")

    print("\n" + md_summary_text)
    if delta_rows:
        print(md_delta_text)
    print(f"--> Saved Phase 2 summary tables to {output_root}")


def main() -> None:
    args = parse_args()
    root = args.root.expanduser().resolve()
    output_root = (args.output_root or (root / "runs" / "phase2_ablations")).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    teacher_cache = (
        args.teacher_cache_path.expanduser().resolve()
        if args.teacher_cache_path is not None
        else (root / "runs" / "teacher_cache_raw_retfound_mae_img224_g4.pt")
    )

    selected_keys = list(args.only) if args.only is not None else SUITE_MAP[args.suite]
    for k in selected_keys:
        if k not in SPEC_BY_KEY:
            raise KeyError(f"Unknown Phase 2 experiment key '{k}'. Valid keys: {list(SPEC_BY_KEY.keys())}")
    selected_specs = [SPEC_BY_KEY[k] for k in selected_keys]

    print("===================================================================")
    print(f" PHASE 2 ABLATION SUITE: {args.suite.upper()} ({len(selected_specs)} configs x {len(args.seeds)} seed(s))")
    print("===================================================================")
    print(f"Output Root:   {output_root}")
    print(f"Teacher Cache: {teacher_cache}")
    print(f"Eval Test:     {args.eval_test} | Skip Existing: {args.skip_existing}\n")

    if not args.summarize_only:
        repo_root = Path(__file__).resolve().parent
        for spec in selected_specs:
            for seed in args.seeds:
                run_dir = output_root / f"{spec.key}_s{seed}"
                val_json = run_dir / "best_val_eval_results.json"
                test_json = run_dir / "test_evaluation_results.json"
                ckpt_path = run_dir / "checkpoint_best_macro_auprc.pt"

                done_target = test_json if args.eval_test else val_json
                if args.skip_existing and done_target.exists():
                    print(f"[SKIP] {spec.key} (seed={seed}) — existing result found at {done_target}")
                    continue

                eval_only = bool(
                    args.skip_existing
                    and args.eval_test
                    and val_json.exists()
                    and ckpt_path.exists()
                    and (not test_json.exists())
                )
                cmd = build_command(
                    spec=spec,
                    seed=seed,
                    run_dir=run_dir,
                    teacher_cache=teacher_cache,
                    args=args,
                    eval_only=eval_only,
                )
                mode_tag = "EVAL-ONLY" if eval_only else "TRAIN"
                print(f"--> [{mode_tag}] {spec.key} (seed={seed}): {spec.description}")
                print("    " + " ".join(cmd))
                if args.dry_run:
                    continue

                proc = subprocess.run(cmd, cwd=str(repo_root))
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"Experiment '{spec.key}' (seed={seed}) failed with exit code {proc.returncode}"
                    )

    if not args.dry_run:
        summarize_phase2_runs(output_root=output_root, specs=selected_specs, seeds=args.seeds)


if __name__ == "__main__":
    main()

