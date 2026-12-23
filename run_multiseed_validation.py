#!/usr/bin/env python3
"""
Multi-Seed Validation Runner & Aggregator for Optuna-Tuned Models.

Runs full-epoch (default: 50 epochs, no early stopping) validation-only multi-seed
training using the winning Optuna hyperparameters (Slot 007 `sdpa` and Slot 021
`late_fusion_mlp`), plus key matched ablations (`image_only`, `nopriors`).

Outputs:
  - <output_dir>/multiseed_summary.csv
  - <output_dir>/multiseed_per_label.csv
  - <output_dir>/multiseed_summary.md

Usage Examples:
  # Dry-run core suite (2 tuned configs x 5 seeds = 10 runs):
  python run_multiseed_validation.py --root "data/BRSET" --suite core --dry-run

  # Run full core suite on SLURM array (0..9):
  python run_multiseed_validation.py --root "$ROOT" --suite core --epochs 50 \
      --split-total 10 --split-index 0 --wandb-mode online

  # Run all suites (5 configs x 5 seeds = 25 runs):
  python run_multiseed_validation.py --root "$ROOT" --suite all --epochs 50

  # Aggregate completed runs into Mean +/- Std & paired seed deltas:
  python run_multiseed_validation.py --root "data/BRSET" --suite all --summarize-only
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

# Built-in exact fallbacks from merged Optuna HPO (seed 42, 27 trials each)
# so SLURM runs work seamlessly even without syncing merged_optuna_* back up.
DEFAULT_SDPA_HPARAMS: Dict[str, Any] = {
    "hidden_dim": 384,
    "heads": 6,
    "num_layers": 3,
    "graph_grid_size": 16,
    "lr": 0.0002804368989491814,
    "backbone_lr": 8.513956125328318e-06,
    "dropout": 0.3,
    "weight_decay": 0.06182093518147339,
    "drop_path_rate": 0.15,
    "ema_decay": 0.995,
    "warmup_epochs": 5,
    "kd_feat_weight": 0.5,
}

DEFAULT_MLP_HPARAMS: Dict[str, Any] = {
    "hidden_dim": 384,
    "heads": 6,
    "num_layers": 2,
    "graph_grid_size": None,
    "lr": 0.00032803000690118377,
    "backbone_lr": 2.058211752866853e-05,
    "dropout": 0.3,
    "weight_decay": 0.010617762663077596,
    "drop_path_rate": 0.2,
    "ema_decay": 0.99,
    "warmup_epochs": 3,
    "kd_feat_weight": 0.0,
}


@dataclass(frozen=True)
class ExpConfig:
    key: str
    suite: str
    description: str
    architecture: str
    modality: str
    hp_family: str  # "sdpa" or "mlp"
    extra_args: Tuple[str, ...] = ()


ALL_CONFIGS: List[ExpConfig] = [
    ExpConfig(
        key="sdpa_tuned_img_ctx",
        suite="core",
        description="Optuna-tuned SDPA (Slot 007: 384/6, L3, grid=16, KD=0.5)",
        architecture="sdpa",
        modality="img_ctx",
        hp_family="sdpa",
    ),
    ExpConfig(
        key="mlp_tuned_img_ctx",
        suite="core",
        description="Optuna-tuned Late-Fusion MLP (Slot 021: 384, L2, KD=0.0)",
        architecture="late_fusion_mlp",
        modality="img_ctx",
        hp_family="mlp",
    ),
    ExpConfig(
        key="sdpa_tuned_image_only",
        suite="ablations",
        description="Tuned SDPA (Slot 007) image_only ablation",
        architecture="sdpa",
        modality="image_only",
        hp_family="sdpa",
    ),
    ExpConfig(
        key="sdpa_tuned_nopriors",
        suite="ablations",
        description="Tuned SDPA (Slot 007) without structural graph priors",
        architecture="sdpa",
        modality="img_ctx",
        hp_family="sdpa",
        extra_args=(
            "--no-edge-type-bias",
            "--no-gaussian-bias",
            "--no-demo-corr",
            "--no-label-corr",
        ),
    ),
    ExpConfig(
        key="mlp_tuned_image_only",
        suite="ablations",
        description="Tuned Late-Fusion MLP (Slot 021) image_only ablation",
        architecture="late_fusion_mlp",
        modality="image_only",
        hp_family="mlp",
    ),
]

PAIRED_DELTAS: List[Tuple[str, str, str]] = [
    ("sdpa_tuned_img_ctx - mlp_tuned_img_ctx", "sdpa_tuned_img_ctx", "mlp_tuned_img_ctx"),
    ("sdpa_tuned_img_ctx - sdpa_tuned_image_only", "sdpa_tuned_img_ctx", "sdpa_tuned_image_only"),
    ("sdpa_tuned_img_ctx - sdpa_tuned_nopriors", "sdpa_tuned_img_ctx", "sdpa_tuned_nopriors"),
    ("mlp_tuned_img_ctx - mlp_tuned_image_only", "mlp_tuned_img_ctx", "mlp_tuned_image_only"),
]


def parse_args(args: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Multi-seed validation runner for Optuna-tuned SDPA and Late-Fusion MLP models."
    )
    p.add_argument("--root", type=Path, required=True, help="BRSET dataset root directory.")
    p.add_argument("--output-dir", type=Path, default=None, help="Output directory (default: <root>/runs/multiseed_val_ep<epochs>).")
    p.add_argument("--sdpa-hparams", type=Path, default=None, help="Optional path to SDPA best_hparams.json (falls back to built-in Slot 007).")
    p.add_argument("--mlp-hparams", type=Path, default=None, help="Optional path to MLP best_hparams.json (falls back to built-in Slot 021).")
    p.add_argument("--suite", type=str, default="core", choices=["core", "ablations", "all"])
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 12, 3, 7, 100])
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--early-stopping-patience", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--image-size", type=int, default=512)
    p.add_argument("--patch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--split-total", type=int, default=1)
    p.add_argument("--split-index", type=int, default=None)
    p.add_argument("--split-indices", type=int, nargs="+", default=None)
    p.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--summarize-only", action="store_true")
    p.add_argument("--eval-test", action="store_true", help="OPT-IN ONLY: evaluate held-out test set (leave off for validation-only runs).")
    p.add_argument("--wandb-project", type=str, default="MultiSeed-Graphless-Val")
    p.add_argument("--wandb-mode", type=str, default="disabled", choices=["disabled", "offline", "online"])
    p.add_argument("--wandb-entity", type=str, default=None)
    return p.parse_args(args)


def _load_hparams(explicit_path: Optional[Path], default_path: Path, fallback: Dict[str, Any], label: str) -> Dict[str, Any]:
    target = explicit_path.expanduser().resolve() if explicit_path is not None else default_path
    if target.exists():
        raw = json.loads(target.read_text(encoding="utf-8"))
        hp = raw.get("hyperparameters", raw)
        merged = {**fallback, **hp}
        print(f"[HP] Loaded {label} hyperparameters from {target}")
        return merged
    if explicit_path is not None:
        raise FileNotFoundError(f"Requested {label} hparams file not found: {target}")
    print(f"[HP] Using built-in {label} hyperparameters (Optuna winner fallback)")
    return dict(fallback)


def _select_configs(suite: str) -> List[ExpConfig]:
    if suite == "core":
        return [c for c in ALL_CONFIGS if c.suite == "core"]
    if suite == "ablations":
        return [c for c in ALL_CONFIGS if c.suite == "ablations"]
    return list(ALL_CONFIGS)


def _resolve_split_indices(args: argparse.Namespace) -> List[int]:
    if args.split_total < 1:
        raise ValueError(f"--split-total must be >= 1, got {args.split_total}.")
    if args.split_indices is not None:
        indices = sorted(set(int(i) for i in args.split_indices))
    elif args.split_index is not None:
        indices = [int(args.split_index)]
    else:
        indices = list(range(args.split_total))
    for idx in indices:
        if idx < 0 or idx >= args.split_total:
            raise ValueError(f"Split index {idx} out of range [0, {args.split_total - 1}].")
    return indices


def build_train_command(
    cfg: ExpConfig,
    seed: int,
    hp: Dict[str, Any],
    args: argparse.Namespace,
    root: Path,
    run_dir: Path,
) -> List[str]:
    cmd = [
        sys.executable,
        "train_poc_multilabel.py",
        "--root", str(root),
        "--output-dir", str(run_dir),
        "--architecture", cfg.architecture,
        "--modality", cfg.modality,
        "--image-encoder", "vit_small_patch16",
        "--image-size", str(args.image_size),
        "--patch-size", str(args.patch_size),
        "--hidden-dim", str(int(hp["hidden_dim"])),
        "--num-layers", str(int(hp["num_layers"])),
        "--heads", str(int(hp["heads"])),
        "--lr", f"{float(hp['lr']):.10g}",
        "--backbone-lr", f"{float(hp['backbone_lr']):.10g}",
        "--dropout", f"{float(hp['dropout']):.6g}",
        "--weight-decay", f"{float(hp['weight_decay']):.10g}",
        "--drop-path-rate", f"{float(hp.get('drop_path_rate', 0.0)):.6g}",
        "--ema-decay", f"{float(hp.get('ema_decay', 0.0)):.6g}",
        "--warmup-epochs", str(int(hp["warmup_epochs"])),
        "--batch-size", str(args.batch_size),
        "--epochs", str(args.epochs),
        "--early-stopping-patience", str(args.early_stopping_patience),
        "--fundus-aug",
        "--hflip",
        "--seed", str(seed),
        "--num-workers", str(args.num_workers),
        "--wandb-project", args.wandb_project,
        "--wandb-run-name", f"{cfg.key}_ep{args.epochs}_s{seed}",
        "--wandb-mode", args.wandb_mode,
    ]
    if args.wandb_entity:
        cmd.extend(["--wandb-entity", args.wandb_entity])
    if cfg.architecture in ("sdpa", "query2label") and hp.get("graph_grid_size") is not None:
        cmd.extend(["--graph-grid-size", str(int(hp["graph_grid_size"]))])
    kd_w = float(hp.get("kd_feat_weight", 0.0) or 0.0)
    if kd_w > 0.0 and cfg.modality in ("img_ctx", "image_only"):
        cmd.extend(["--teacher-model", "retfound_mae", "--kd-feat-weight", f"{kd_w:.6g}"])
    if cfg.extra_args:
        cmd.extend(cfg.extra_args)
    if args.eval_test:
        cmd.append("--eval-test")
    return cmd


def _mean_or_nan(vals: Sequence[float]) -> float:
    clean = [v for v in vals if v is not None and not math.isnan(v)]
    return float(np.mean(clean)) if clean else math.nan


def _std_or_nan(vals: Sequence[float]) -> float:
    clean = [v for v in vals if v is not None and not math.isnan(v)]
    return float(np.std(clean, ddof=1)) if len(clean) >= 2 else (0.0 if len(clean) == 1 else math.nan)


def _fmt_ms(vals: Sequence[float], digits: int = 4) -> str:
    clean = [v for v in vals if v is not None and not math.isnan(v)]
    if not clean:
        return "N/A"
    m = float(np.mean(clean))
    if len(clean) == 1:
        return f"{m:.{digits}f}"
    s = float(np.std(clean, ddof=1))
    return f"{m:.{digits}f} ± {s:.{digits}f}"


def summarize_multiseed_runs(
    output_dir: Path,
    configs: Sequence[ExpConfig],
    seeds: Sequence[int],
) -> None:
    """Aggregates completed multi-seed runs into CSV and Markdown summary tables."""
    output_dir.mkdir(parents=True, exist_ok=True)
    loaded: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for cfg in configs:
        for seed in seeds:
            rdir = output_dir / f"{cfg.key}_s{seed}"
            vp = rdir / "best_val_eval_results.json"
            if vp.exists():
                tp = rdir / "final_eval_results.json"
                loaded[(cfg.key, seed)] = {
                    "val": json.loads(vp.read_text(encoding="utf-8")),
                    "test": json.loads(tp.read_text(encoding="utf-8")) if tp.exists() else None,
                }

    summary_rows: List[Dict[str, Any]] = []
    md_main = [
        "| Config | Arch | Modality | Seeds | Val AUPRC | Val AUROC | Val CalF1 | Val ECE (Raw→TS) | Val Brier (Raw→TS) | Best Ep | Test AUPRC | Test ECE (Raw→TS) |",
        "| --- | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cfg in configs:
        fs = [s for s in seeds if (cfg.key, s) in loaded]
        v_ap = [float(loaded[(cfg.key, s)]["val"]["final_val_macro_auprc"]) for s in fs]
        v_auc = [float(loaded[(cfg.key, s)]["val"]["final_val_macro_auroc"]) for s in fs]
        v_f1 = [float(loaded[(cfg.key, s)]["val"]["final_val_macro_f1_calibrated"]) for s in fs]
        v_ece = [float(loaded[(cfg.key, s)]["val"].get("final_val_macro_ece", math.nan)) for s in fs]
        v_tece = [float(loaded[(cfg.key, s)]["val"].get("final_val_temp_macro_ece", math.nan)) for s in fs]
        v_br = [float(loaded[(cfg.key, s)]["val"].get("final_val_macro_brier", math.nan)) for s in fs]
        v_tbr = [float(loaded[(cfg.key, s)]["val"].get("final_val_temp_macro_brier", math.nan)) for s in fs]
        v_ep = [float(loaded[(cfg.key, s)]["val"].get("best_epoch", math.nan)) for s in fs]

        t_recs = [loaded[(cfg.key, s)]["test"] for s in fs if loaded[(cfg.key, s)]["test"] is not None]
        t_ap = [float(t["test_macro_auprc"]) for t in t_recs]
        t_auc = [float(t["test_macro_auroc"]) for t in t_recs]
        t_f1 = [float(t["test_macro_f1_calibrated"]) for t in t_recs]
        t_ece = [float(t.get("test_macro_ece", math.nan)) for t in t_recs]
        t_tece = [float(t.get("test_temp_macro_ece", math.nan)) for t in t_recs]

        summary_rows.append({
            "config": cfg.key,
            "architecture": cfg.architecture,
            "modality": cfg.modality,
            "n_seeds": len(fs),
            "seeds": ",".join(str(s) for s in fs),
            "val_auprc_mean": _mean_or_nan(v_ap),
            "val_auprc_std": _std_or_nan(v_ap),
            "val_auroc_mean": _mean_or_nan(v_auc),
            "val_auroc_std": _std_or_nan(v_auc),
            "val_calf1_mean": _mean_or_nan(v_f1),
            "val_calf1_std": _std_or_nan(v_f1),
            "val_ece_mean": _mean_or_nan(v_ece),
            "val_temp_ece_mean": _mean_or_nan(v_tece),
            "val_brier_mean": _mean_or_nan(v_br),
            "val_temp_brier_mean": _mean_or_nan(v_tbr),
            "best_epoch_mean": _mean_or_nan(v_ep),
            "test_auprc_mean": _mean_or_nan(t_ap),
            "test_auprc_std": _std_or_nan(t_ap),
            "test_auroc_mean": _mean_or_nan(t_auc),
            "test_calf1_mean": _mean_or_nan(t_f1),
            "test_ece_mean": _mean_or_nan(t_ece),
            "test_temp_ece_mean": _mean_or_nan(t_tece),
        })

        v_ece_s = f"{_mean_or_nan(v_ece):.4f}→{_mean_or_nan(v_tece):.4f}" if fs else "N/A"
        v_br_s = f"{_mean_or_nan(v_br):.4f}→{_mean_or_nan(v_tbr):.4f}" if fs else "N/A"
        t_ece_s = f"{_mean_or_nan(t_ece):.4f}→{_mean_or_nan(t_tece):.4f}" if t_recs else "N/A"
        md_main.append(
            f"| `{cfg.key}` | {cfg.architecture} | {cfg.modality} | {len(fs)}/{len(seeds)} | "
            f"{_fmt_ms(v_ap)} | {_fmt_ms(v_auc)} | {_fmt_ms(v_f1)} | {v_ece_s} | {v_br_s} | "
            f"{_fmt_ms(v_ep, digits=1)} | {_fmt_ms(t_ap)} | {t_ece_s} |"
        )

    pd.DataFrame(summary_rows).to_csv(output_dir / "multiseed_summary.csv", index=False)

    # Paired seed-by-seed deltas
    md_deltas = [
        "| Comparison | Seeds | Δ Val AUPRC (Mean ± Std) | Δ Val AUROC | Δ Val CalF1 | Wins (A > B, AUPRC) |",
        "| --- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for label, key_a, key_b in PAIRED_DELTAS:
        paired = [s for s in seeds if (key_a, s) in loaded and (key_b, s) in loaded]
        if not paired:
            continue
        d_ap = [
            float(loaded[(key_a, s)]["val"]["final_val_macro_auprc"])
            - float(loaded[(key_b, s)]["val"]["final_val_macro_auprc"])
            for s in paired
        ]
        d_auc = [
            float(loaded[(key_a, s)]["val"]["final_val_macro_auroc"])
            - float(loaded[(key_b, s)]["val"]["final_val_macro_auroc"])
            for s in paired
        ]
        d_f1 = [
            float(loaded[(key_a, s)]["val"]["final_val_macro_f1_calibrated"])
            - float(loaded[(key_b, s)]["val"]["final_val_macro_f1_calibrated"])
            for s in paired
        ]
        wins = sum(1 for d in d_ap if d > 0.0)
        d_ap_s = f"{_mean_or_nan(d_ap):+.4f} ± {_std_or_nan(d_ap):.4f}" if len(d_ap) > 1 else f"{d_ap[0]:+.4f}"
        md_deltas.append(
            f"| `{label}` | {len(paired)} | {d_ap_s} | {_mean_or_nan(d_auc):+.4f} | {_mean_or_nan(d_f1):+.4f} | {wins}/{len(paired)} |"
        )

    # Per-label Mean +/- Std AUPRC & F1
    per_label_rows: List[Dict[str, Any]] = []
    md_per_label = [
        "| Config | Label | Seeds | Val AUPRC | Val AUROC | Val F1 |",
        "| --- | --- | :---: | :---: | :---: | :---: |",
    ]
    for cfg in configs:
        fs = [s for s in seeds if (cfg.key, s) in loaded]
        if not fs:
            continue
        for lbl in MULTILABEL_TARGETS:
            l_ap = [float(loaded[(cfg.key, s)]["val"]["per_label"][lbl]["AUPRC"]) for s in fs]
            l_auc = [float(loaded[(cfg.key, s)]["val"]["per_label"][lbl]["AUROC"]) for s in fs]
            l_f1 = [float(loaded[(cfg.key, s)]["val"]["per_label"][lbl]["F1"]) for s in fs]
            per_label_rows.append({
                "config": cfg.key,
                "label": lbl,
                "n_seeds": len(fs),
                "val_auprc_mean": _mean_or_nan(l_ap),
                "val_auprc_std": _std_or_nan(l_ap),
                "val_auroc_mean": _mean_or_nan(l_auc),
                "val_auroc_std": _std_or_nan(l_auc),
                "val_f1_mean": _mean_or_nan(l_f1),
                "val_f1_std": _std_or_nan(l_f1),
            })
            md_per_label.append(
                f"| `{cfg.key}` | `{lbl}` | {len(fs)} | {_fmt_ms(l_ap)} | {_fmt_ms(l_auc)} | {_fmt_ms(l_f1)} |"
            )

    pd.DataFrame(per_label_rows).to_csv(output_dir / "multiseed_per_label.csv", index=False)

    md_text = (
        "# Multi-Seed Validation Summary (Optuna-Tuned Models)\n\n"
        "## 1. Macro Metrics (Mean ± Std)\n\n"
        + "\n".join(md_main)
        + "\n\n## 2. Paired Seed-by-Seed Deltas (Validation)\n\n"
        + ("\n".join(md_deltas) if len(md_deltas) > 2 else "_No paired configs completed yet._")
        + "\n\n## 3. Per-Label Validation Metrics (Mean ± Std)\n\n"
        + ("\n".join(md_per_label) if per_label_rows else "_No completed runs yet._")
        + "\n"
    )
    (output_dir / "multiseed_summary.md").write_text(md_text, encoding="utf-8")
    print("\n" + md_text)
    print(f"--> Saved multi-seed summaries to {output_dir}")


def main() -> None:
    args = parse_args()
    root = args.root.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else (root / "runs" / f"multiseed_val_ep{args.epochs}")
    )
    configs = _select_configs(args.suite)

    if args.summarize_only:
        summarize_multiseed_runs(output_dir=output_dir, configs=configs, seeds=args.seeds)
        return

    sdpa_hp = _load_hparams(
        args.sdpa_hparams,
        root / "runs" / "merged_optuna_sdpa_img_ctx_s42" / "best_hparams.json",
        DEFAULT_SDPA_HPARAMS,
        "SDPA",
    )
    mlp_hp = _load_hparams(
        args.mlp_hparams,
        root / "runs" / "merged_optuna_late_fusion_mlp_img_ctx_s42" / "best_hparams.json",
        DEFAULT_MLP_HPARAMS,
        "MLP",
    )
    hp_map = {"sdpa": sdpa_hp, "mlp": mlp_hp}

    all_jobs: List[Tuple[ExpConfig, int]] = [(cfg, seed) for cfg in configs for seed in args.seeds]
    split_indices = set(_resolve_split_indices(args))
    assigned = [(i, job) for i, job in enumerate(all_jobs) if (i % args.split_total) in split_indices]

    print("===================================================================")
    print(f" MULTI-SEED VALIDATION: suite={args.suite} | epochs={args.epochs} | patience={args.early_stopping_patience}")
    print("===================================================================")
    print(f"Total jobs: {len(all_jobs)} | Assigned to split(s) {sorted(split_indices)}/{args.split_total}: {len(assigned)}")
    print(f"Seeds: {args.seeds} | Output: {output_dir} | Eval test: {args.eval_test}\n")

    for global_idx, (cfg, seed) in assigned:
        run_dir = output_dir / f"{cfg.key}_s{seed}"
        val_done = (run_dir / "best_val_eval_results.json").exists()
        test_done = (run_dir / "final_eval_results.json").exists()
        if args.skip_existing and val_done and (not args.eval_test or test_done):
            print(f"[SKIP] Job {global_idx:02d} ({cfg.key}_s{seed}) already complete.")
            continue
        cmd = build_train_command(cfg, seed, hp_map[cfg.hp_family], args, root, run_dir)
        print(f"[JOB {global_idx:02d}] {cfg.key}_s{seed} — {cfg.description}")
        if args.dry_run:
            print("  CMD:", " ".join(cmd))
        else:
            run_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(cmd, check=True)

    if not args.dry_run:
        summarize_multiseed_runs(output_dir=output_dir, configs=configs, seeds=args.seeds)


if __name__ == "__main__":
    main()

