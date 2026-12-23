#!/usr/bin/env python3
"""
Phase 3B: Cohort-Wide Quantitative Interpretability & Missing-Covariate Faithfulness Benchmark.

Standalone evaluation script supporting all 4 model architectures (`sdpa`, `unified_vit`,
`late_fusion_mlp`, and `query2label`). Evaluates saved best checkpoints strictly (`strict=True`)
across an entire validation or held-out test split without altering training scripts:

  1. Spatial Faithfulness (Insertion / Deletion AUC) using Gaussian-blurred fundus masking:
     compares Attention Rollout & Final-Layer Attention (sdpa/unified_vit) vs.
     Patch Input x Gradient (all image models) vs. Random masking.
  2. Clinical Covariate Faithfulness (when use_context=True):
     compares label -> clinical variable attention against exact leave-one-feature-out
     counterfactual |delta_logit| using per-sample & cohort Spearman rho and Top-k overlap.
  3. Cohort-Wide Modality Split & 7x7 Disease Interaction Aggregation (sdpa/unified_vit).
  4. Missing-Covariate Robustness Curves (0% / 25% / 50% / 75% / 100% random field dropout).

Usage Example:
  python eval_cohort_faithfulness.py `
    --run-dirs data/BRSET/runs/phase2_ablations/l6_sdpa_full_s42 `
               data/BRSET/runs/phase2_ablations/l3_mlp_full_kd_s42 `
    --split validation --device cuda
"""

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from torchvision import transforms

from data_functions.BRSETGraphDataset import BRSETGraphDataset, collate_graph_batch
from gnn.patientgraphmodel import (
    DemographicSpec,
    LateFusionModel,
    PatientGraphModel,
    Query2LabelModel,
    UnifiedMultimodalGraphTransformer,
)
from utils.data_functions import LetterboxSquareResize, create_dataloader
from utils.feature_engineering import fit_demographic_specs, infer_demographic_columns, preprocess_comorbidities
from utils.metrics import evaluate_multilabel_predictions
from utils.util_functions import select_device, set_seed, write_json

MULTILABEL_TARGETS = [
    "increased_cup_disc",
    "drusens",
    "diabetic_retinopathy",
    "macular_edema",
    "scar",
    "amd",
    "myopic_fundus",
]

ATTENTION_ARCHES = {"sdpa", "unified_vit"}


def parse_args(args: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Cohort-wide quantitative interpretability and missing-covariate faithfulness evaluation."
    )
    p.add_argument("--run-dirs", type=Path, nargs="+", required=True, help="One or more run directories containing run_config.json and checkpoint_best_macro_auprc.pt.")
    p.add_argument("--root", type=Path, default=None, help="Optional BRSET root override (auto-inferred from run_config if omitted).")
    p.add_argument("--split", type=str, default="validation", choices=["validation", "test"])
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--spatial-steps", type=int, default=10, help="Number of insertion/deletion masking intervals (steps+1 evaluations).")
    p.add_argument("--spatial-max-per-label", type=int, default=100, help="Max GT positive samples per label for spatial faithfulness (0 = all).")
    p.add_argument("--cov-max-per-label", type=int, default=100, help="Max GT positive samples per label for covariate faithfulness (0 = all).")
    p.add_argument("--blur-sigma", type=float, default=11.0, help="Gaussian blur sigma (pixels) for baseline image masking.")
    p.add_argument("--drop-rates", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0], help="Missing-covariate random dropout fractions.")
    p.add_argument("--skip-spatial", action="store_true")
    p.add_argument("--skip-covariate", action="store_true")
    p.add_argument("--skip-missing", action="store_true")
    p.add_argument("--compare-out-dir", type=Path, default=None, help="Optional output folder for multi-run comparison table.")
    return p.parse_args(args)


def _infer_arch_family(cfg: Dict[str, Any]) -> str:
    fam = cfg.get("arch_family")
    if fam in ("sdpa", "unified_vit", "late_fusion_mlp", "query2label"):
        return str(fam)
    arch_str = str(cfg.get("architecture", "")).lower()
    if "unified" in arch_str:
        return "unified_vit"
    if "late_fusion" in arch_str or "late_mlp" in arch_str:
        return "late_fusion_mlp"
    if "query2label" in arch_str or "q2l" in arch_str:
        return "query2label"
    return "sdpa"


def _rebuild_demo_specs(cfg: Dict[str, Any], train_frame: pd.DataFrame, demo_columns: List[str]) -> List[DemographicSpec]:
    raw_specs = cfg.get("demo_specs")
    if raw_specs:
        return [
            DemographicSpec(
                name=str(s["name"]),
                kind=str(s["kind"]),
                mean=float(s.get("mean", 0.0)),
                std=float(s.get("std", 1.0)),
                vocab=dict(s["vocab"]) if s.get("vocab") is not None else None,
            )
            for s in raw_specs
        ]
    return fit_demographic_specs(train_frame, demo_columns)


def _infer_root(cfg: Dict[str, Any], root_override: Optional[Path]) -> Path:
    if root_override is not None:
        return root_override.expanduser().resolve()
    image_dir = cfg.get("image_dir")
    if image_dir:
        return Path(image_dir).expanduser().resolve().parent
    raise ValueError("Could not infer --root from run_config.json; please pass --root explicitly.")


def load_run_artifacts(
    run_dir: Path,
    split: str,
    root_override: Optional[Path],
    device: torch.device,
) -> Dict[str, Any]:
    """Reconstructs exact dataset, transform, model, and strictly loaded checkpoint."""
    cfg_path = run_dir / "run_config.json"
    ckpt_path = run_dir / "checkpoint_best_macro_auprc.pt"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing run_config.json in {run_dir}")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint_best_macro_auprc.pt in {run_dir}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    arch_family = _infer_arch_family(cfg)
    root = _infer_root(cfg, root_override)
    prepared_dir = root / "prepared"
    image_dir = Path(cfg["image_dir"]) if cfg.get("image_dir") and Path(cfg["image_dir"]).is_dir() else (root / "fundus_photos_512")

    train_frame = pd.read_csv(prepared_dir / cfg.get("train_manifest", "image_train_12.csv"))
    manifest_key = "validation_manifest" if split == "validation" else "test_manifest"
    default_manifest = "image_validation_12.csv" if split == "validation" else "image_evaluation_12.csv"
    eval_frame = pd.read_csv(prepared_dir / cfg.get(manifest_key, default_manifest))

    train_frame, top_comorb = preprocess_comorbidities(train_frame, top_k=20)
    eval_frame, _ = preprocess_comorbidities(eval_frame, valid_comorb=top_comorb)

    demo_columns = list(cfg.get("demo_columns") or infer_demographic_columns(train_frame, None, MULTILABEL_TARGETS))
    for col in demo_columns:
        if col not in eval_frame.columns:
            eval_frame[col] = 0.0
    demo_specs = _rebuild_demo_specs(cfg, train_frame, demo_columns)

    use_context = bool(cfg.get("use_context", True))
    use_image_features = bool(cfg.get("use_image_features", True))
    image_size = int(cfg.get("image_size", 512))
    patch_size = int(cfg.get("patch_size", 16))
    raw_graph_grid = cfg.get("graph_grid_size")
    graph_grid_size = int(raw_graph_grid) if raw_graph_grid is not None else None
    aspect_preserve = bool(cfg.get("aspect_preserve", False))
    image_encoder = cfg.get("image_encoder") or "vit_small_patch16"
    labels = list(cfg.get("labels") or MULTILABEL_TARGETS)

    norm_mean = cfg.get("norm_mean") or ([0.485, 0.456, 0.406] if image_encoder == "retfound_mae" else [0.5, 0.5, 0.5])
    norm_std = cfg.get("norm_std") or ([0.229, 0.224, 0.225] if image_encoder == "retfound_mae" else [0.5, 0.5, 0.5])

    resize_tf = LetterboxSquareResize(image_size) if aspect_preserve else transforms.Resize((image_size, image_size))
    eval_transform = transforms.Compose([
        resize_tf,
        transforms.ToTensor(),
        transforms.Normalize(mean=norm_mean, std=norm_std),
    ])

    dataset = BRSETGraphDataset(
        data=eval_frame,
        image_dir=image_dir,
        target_cols=labels,
        demo_cols=demo_columns,
        demo_specs=demo_specs,
        image_size=image_size,
        patch_size=patch_size,
        prediction_level="image",
        train_frame=train_frame,
        load_images=use_image_features,
        validate_paths=False,
        transform=eval_transform if use_image_features else None,
    )

    ffn_mult = int(cfg.get("ffn_mult") or 2)
    raw_prior_scale = cfg.get("prior_init_scale")
    common_kwargs = dict(
        num_labels=len(labels),
        demographic_specs=demo_specs,
        hidden_dim=int(cfg.get("hidden_dim", 192)),
        num_layers=int(cfg.get("num_layers", 3)),
        dropout=float(cfg.get("dropout", 0.15)),
        heads=int(cfg.get("heads", 3)),
        use_context=use_context,
        use_image_features=use_image_features,
        image_size=image_size,
        patch_size=patch_size,
        image_encoder=image_encoder,
        ffn_mult=ffn_mult,
        pretrained_encoder=False,
        freeze_image_backbone=bool(cfg.get("freeze_backbone", False)),
        grad_checkpointing=False,
        drop_path_rate=float(cfg.get("drop_path_rate", 0.0)),
    )

    if arch_family == "late_fusion_mlp":
        model: nn.Module = LateFusionModel(**common_kwargs)
    elif arch_family == "query2label":
        model = Query2LabelModel(**common_kwargs, graph_grid_size=graph_grid_size)
    elif arch_family == "unified_vit":
        model = UnifiedMultimodalGraphTransformer(
            **common_kwargs,
            demo_corr_matrix=dataset.demo_corr_matrix,
            label_corr_matrix=dataset.label_corr_matrix,
            label_only_final=bool(cfg.get("label_only_final", True)),
            use_edge_type_bias=bool(cfg.get("use_edge_type_bias", True)),
            use_gaussian_bias=bool(cfg.get("use_gaussian_bias", True)),
            use_demo_corr=bool(cfg.get("use_demo_corr", True)),
            use_label_corr=bool(cfg.get("use_label_corr", True)),
            fusion_start_layer=int(cfg.get("fusion_start_layer") or 0),
            prior_init_scale=(float(raw_prior_scale) if raw_prior_scale is not None else 0.0),
        )
    else:
        model = PatientGraphModel(
            **common_kwargs,
            demo_corr_matrix=dataset.demo_corr_matrix,
            label_corr_matrix=dataset.label_corr_matrix,
            label_only_final=bool(cfg.get("label_only_final", False)),
            use_edge_type_bias=bool(cfg.get("use_edge_type_bias", True)),
            use_gaussian_bias=bool(cfg.get("use_gaussian_bias", True)),
            use_demo_corr=bool(cfg.get("use_demo_corr", True)),
            use_label_corr=bool(cfg.get("use_label_corr", True)),
            graph_grid_size=graph_grid_size,
            prior_init_scale=(float(raw_prior_scale) if raw_prior_scale is not None else 1.0),
        )

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model = model.to(device)
    model.eval()

    return {
        "run_dir": run_dir,
        "run_name": run_dir.name,
        "cfg": cfg,
        "arch_family": arch_family,
        "labels": labels,
        "demo_specs": demo_specs,
        "demo_columns": demo_columns,
        "use_context": use_context,
        "use_image_features": use_image_features,
        "image_size": image_size,
        "patch_size": patch_size,
        "dataset": dataset,
        "model": model,
    }


def compute_rollout_batch(attentions: List[torch.Tensor]) -> torch.Tensor:
    """
    Vectorized multi-layer Attention Rollout across a batch.
    attentions: list of [B, heads, Q_l, N] tensors (supports trailing label-only Q_l == n_labels).
    Returns [B, N, N] float32 rollout tensor where trailing n_labels rows hold full-depth rollout.
    """
    bsz = attentions[0].shape[0]
    n = attentions[0].shape[-1]
    eye = torch.eye(n, dtype=torch.float32, device=attentions[0].device).unsqueeze(0)
    rollout = eye.expand(bsz, -1, -1).clone()

    for attn_l in attentions:
        a_mean = attn_l.mean(dim=1).detach().float()  # [B, Q_l, N]
        q_len = a_mean.shape[1]
        if q_len == n:
            a_tilde = 0.5 * eye + 0.5 * a_mean
            a_tilde = a_tilde / a_tilde.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            rollout = torch.bmm(a_tilde, rollout)
        else:
            a_tilde = 0.5 * eye[:, -q_len:, :] + 0.5 * a_mean
            a_tilde = a_tilde / a_tilde.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            rollout_next = rollout.clone()
            rollout_next[:, -q_len:, :] = torch.bmm(a_tilde, rollout)
            rollout = rollout_next
    return rollout


def gaussian_blur_tensor(img: torch.Tensor, sigma: float = 11.0) -> torch.Tensor:
    """Pure-PyTorch separable Gaussian blur on [B, C, H, W] tensors with reflect padding."""
    if sigma <= 0.0:
        return img.clone()
    _, c, h, w = img.shape
    max_odd = min(h, w) - 1
    if max_odd < 3:
        return img.mean(dim=(-2, -1), keepdim=True).expand_as(img).clone()
    if max_odd % 2 == 0:
        max_odd -= 1
    ksize = max(15, (int(round(sigma * 4.0)) * 2) | 1)
    ksize = min(ksize, max_odd)
    if ksize < 3:
        return img.mean(dim=(-2, -1), keepdim=True).expand_as(img).clone()

    radius = ksize // 2
    coords = torch.arange(-radius, radius + 1, device=img.device, dtype=img.dtype)
    kernel_1d = torch.exp(-0.5 * (coords / max(sigma, 1e-6)) ** 2)
    kernel_1d = kernel_1d / kernel_1d.sum()

    k_h = kernel_1d.view(1, 1, 1, ksize).expand(c, 1, 1, ksize)
    k_v = kernel_1d.view(1, 1, ksize, 1).expand(c, 1, ksize, 1)
    x = F.pad(img, (radius, radius, 0, 0), mode="reflect")
    x = F.conv2d(x, k_h, groups=c)
    x = F.pad(x, (0, 0, radius, radius), mode="reflect")
    x = F.conv2d(x, k_v, groups=c)
    return x


def _find_patch_hook_module(model: nn.Module) -> nn.Module:
    if getattr(model, "patch_embed", None) is not None:
        return model.patch_embed
    backbone = getattr(model, "backbone", None)
    if backbone is not None and getattr(backbone, "patch_embed", None) is not None:
        return backbone.patch_embed
    raise ValueError(f"Could not locate patch_embed module on {type(model).__name__}.")


def compute_patch_input_x_grad(
    model: nn.Module,
    single_batch: Dict[str, torch.Tensor],
    target_label_idx: int,
    n_patches: int,
) -> np.ndarray:
    """Computes ReLU(sum_d(act * grad)) Patch Input x Gradient scores of shape [n_patches]."""
    hook_mod = _find_patch_hook_module(model)
    activations: List[torch.Tensor] = []
    gradients: List[torch.Tensor] = []

    def fwd_hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
        activations.append(out.detach())
        out.register_hook(lambda g: gradients.append(g.detach()))

    handle = hook_mod.register_forward_hook(fwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = model(single_batch)
            target_logit = logits[0, target_label_idx]
            target_logit.backward()

        act = activations[0]
        grad = gradients[0]
        if act.ndim == 4:
            # timm PatchEmbed with dynamic_img_size returns [B, H, W, C]
            act = act.reshape(act.shape[0], -1, act.shape[-1])
            grad = grad.reshape(grad.shape[0], -1, grad.shape[-1])
        scores = F.relu((act * grad).sum(dim=-1))[0, :n_patches]
        return scores.detach().cpu().numpy().astype(np.float32)
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)


def _select_positive_indices(targets: np.ndarray, max_per_label: int, seed: int) -> Dict[int, List[int]]:
    rng = np.random.default_rng(seed)
    selected: Dict[int, List[int]] = {}
    for c in range(targets.shape[1]):
        pos = np.flatnonzero(targets[:, c] > 0.5)
        if max_per_label > 0 and pos.size > max_per_label:
            pos = rng.choice(pos, size=max_per_label, replace=False)
        selected[c] = sorted(int(i) for i in pos.tolist())
    return selected


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size < 2 or np.std(a) <= 1e-12 or np.std(b) <= 1e-12:
        return math.nan
    rho = spearmanr(a, b).statistic
    return float(rho) if rho is not None and not math.isnan(rho) else math.nan


def _topk_overlap(a: np.ndarray, b: np.ndarray, k: int) -> float:
    if a.size == 0 or k <= 0:
        return math.nan
    kk = min(k, a.size)
    top_a = set(np.argsort(-a)[:kk].tolist())
    top_b = set(np.argsort(-b)[:kk].tolist())
    return float(len(top_a & top_b) / kk)


def _repeat_single_batch(single_batch: Dict[str, torch.Tensor], reps: int) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for k, v in single_batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.expand(reps, *([-1] * (v.ndim - 1))).contiguous()
        else:
            out[k] = v
    return out


def _single_sample_to_device(dataset: BRSETGraphDataset, idx: int, device: torch.device) -> Dict[str, torch.Tensor]:
    batch_cpu = collate_graph_batch([dataset[idx]])
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch_cpu.items()}


def _build_mask_curves(
    model: nn.Module,
    single_batch: Dict[str, torch.Tensor],
    blurred_img: torch.Tensor,
    order_indices: np.ndarray,
    target_label_idx: int,
    grid_h: int,
    grid_w: int,
    steps: int,
    mode: str,
) -> float:
    """Evaluates insertion or deletion AUC across `steps + 1` fractions in a single batched pass."""
    orig_img = single_batch["raw_images"][0, 0]  # [C, H, W]
    blur_1 = blurred_img[0]  # [C, H, W]
    c, h, w = orig_img.shape
    n_patches = grid_h * grid_w
    ph = h // grid_h
    pw = w // grid_w

    fracs = np.linspace(0.0, 1.0, steps + 1)
    imgs_list: List[torch.Tensor] = []
    for frac in fracs:
        k_top = int(round(float(frac) * n_patches))
        patch_mask = torch.zeros(n_patches, device=orig_img.device, dtype=orig_img.dtype)
        if k_top > 0:
            idx_t = torch.from_numpy(order_indices[:k_top].copy()).to(orig_img.device)
            patch_mask[idx_t] = 1.0
        # Upsample binary patch mask cleanly to pixel grid [1, 1, H, W]
        pix_mask = (
            patch_mask.view(1, 1, grid_h, grid_w)
            .repeat_interleave(ph, dim=2)
            .repeat_interleave(pw, dim=3)
            .squeeze(0)
        )  # [1, H, W]
        if mode == "deletion":
            blended = orig_img * (1.0 - pix_mask) + blur_1 * pix_mask
        else:
            blended = blur_1 * (1.0 - pix_mask) + orig_img * pix_mask
        imgs_list.append(blended)

    stacked_imgs = torch.stack(imgs_list, dim=0).unsqueeze(1)  # [S+1, 1, C, H, W]
    rep_batch = _repeat_single_batch(single_batch, steps + 1)
    rep_batch["raw_images"] = stacked_imgs
    with torch.no_grad():
        logits = model(rep_batch)
        probs = torch.sigmoid(logits[:, target_label_idx]).detach().cpu().numpy().astype(np.float64)

    trapz_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(trapz_fn(probs, fracs))


def evaluate_spatial_faithfulness(
    artifacts: Dict[str, Any],
    pos_indices_by_label: Dict[int, List[int]],
    device: torch.device,
    steps: int,
    blur_sigma: float,
    seed: int,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    model = artifacts["model"]
    dataset = artifacts["dataset"]
    labels = artifacts["labels"]
    is_attn_arch = artifacts["arch_family"] in ATTENTION_ARCHES
    grid_h, grid_w = int(model.grid_h), int(model.grid_w)
    n_patches = int(model.n_patches)

    methods = ["patch_input_x_grad", "random"]
    if is_attn_arch:
        methods = ["attention_rollout", "attention_final"] + methods

    rng = np.random.default_rng(seed)
    rows: List[Dict[str, Any]] = []
    macro_acc: Dict[str, Dict[str, List[float]]] = {
        m: {"ins": [], "del": [], "diff": []} for m in methods
    }

    for c_idx, lbl in enumerate(labels):
        sample_ids = pos_indices_by_label[c_idx]
        if not sample_ids:
            continue
        per_method: Dict[str, Dict[str, List[float]]] = {
            m: {"ins": [], "del": []} for m in methods
        }

        for s_idx in sample_ids:
            single_batch = _single_sample_to_device(dataset, s_idx, device)
            blurred = gaussian_blur_tensor(single_batch["raw_images"][:, 0], sigma=blur_sigma)

            score_maps: Dict[str, np.ndarray] = {}
            if is_attn_arch:
                with torch.no_grad():
                    _, attn_info = model(single_batch, return_attention=True)
                attns = attn_info["attentions"]
                n_p = int(attn_info["n_patches"])
                n_d = int(attn_info["n_demo"])
                n_l = int(attn_info["n_labels"])
                label_start = n_p + n_d
                rollout = compute_rollout_batch(attns)[0]  # [N, N]
                final_a = attns[-1][0].mean(dim=0).detach()  # [Q, N]
                final_q_idx = c_idx if final_a.shape[0] == n_l else (label_start + c_idx)
                score_maps["attention_rollout"] = rollout[label_start + c_idx, :n_p].cpu().numpy()
                score_maps["attention_final"] = final_a[final_q_idx, :n_p].cpu().numpy()

            score_maps["patch_input_x_grad"] = compute_patch_input_x_grad(
                model=model,
                single_batch=single_batch,
                target_label_idx=c_idx,
                n_patches=n_patches,
            )
            score_maps["random"] = rng.random(n_patches, dtype=np.float32)

            for m_name in methods:
                order = np.argsort(-score_maps[m_name])
                del_auc = _build_mask_curves(model, single_batch, blurred, order, c_idx, grid_h, grid_w, steps, "deletion")
                ins_auc = _build_mask_curves(model, single_batch, blurred, order, c_idx, grid_h, grid_w, steps, "insertion")
                per_method[m_name]["del"].append(del_auc)
                per_method[m_name]["ins"].append(ins_auc)

        for m_name in methods:
            ins_m = float(np.mean(per_method[m_name]["ins"]))
            del_m = float(np.mean(per_method[m_name]["del"]))
            diff_m = ins_m - del_m
            macro_acc[m_name]["ins"].append(ins_m)
            macro_acc[m_name]["del"].append(del_m)
            macro_acc[m_name]["diff"].append(diff_m)
            rows.append({
                "label": lbl,
                "method": m_name,
                "n_samples": len(sample_ids),
                "insertion_auc": ins_m,
                "deletion_auc": del_m,
                "ins_minus_del": diff_m,
            })

    summary: Dict[str, Any] = {}
    for m_name in methods:
        ins_vals = macro_acc[m_name]["ins"]
        del_vals = macro_acc[m_name]["del"]
        diff_vals = macro_acc[m_name]["diff"]
        ins_mean = float(np.mean(ins_vals)) if ins_vals else math.nan
        del_mean = float(np.mean(del_vals)) if del_vals else math.nan
        diff_mean = float(np.mean(diff_vals)) if diff_vals else math.nan
        summary[m_name] = {
            "macro_insertion_auc": ins_mean,
            "macro_deletion_auc": del_mean,
            "macro_ins_minus_del": diff_mean,
        }
        rows.append({
            "label": "MACRO",
            "method": m_name,
            "n_samples": sum(len(v) for v in pos_indices_by_label.values()),
            "insertion_auc": ins_mean,
            "deletion_auc": del_mean,
            "ins_minus_del": diff_mean,
        })

    return pd.DataFrame(rows), summary


def evaluate_covariate_faithfulness(
    artifacts: Dict[str, Any],
    pos_indices_by_label: Dict[int, List[int]],
    device: torch.device,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    model = artifacts["model"]
    dataset = artifacts["dataset"]
    labels = artifacts["labels"]
    demo_specs: List[DemographicSpec] = artifacts["demo_specs"]
    n_demo = len(demo_specs)
    is_attn_arch = artifacts["arch_family"] in ATTENTION_ARCHES

    rows: List[Dict[str, Any]] = []
    ranking_rows: List[Dict[str, Any]] = []
    macro_roll_rhos: List[float] = []
    macro_fin_rhos: List[float] = []
    macro_roll_top1: List[float] = []
    macro_roll_top3: List[float] = []
    macro_cohort_roll_rhos: List[float] = []
    macro_cohort_fin_rhos: List[float] = []

    for c_idx, lbl in enumerate(labels):
        sample_ids = pos_indices_by_label[c_idx]
        if not sample_ids:
            continue

        all_abs_delta = []
        all_signed_delta = []
        all_roll_attn = []
        all_fin_attn = []
        per_sample_roll_rho: List[float] = []
        per_sample_fin_rho: List[float] = []
        per_sample_roll_top1: List[float] = []
        per_sample_roll_top3: List[float] = []

        for s_idx in sample_ids:
            single_batch = _single_sample_to_device(dataset, s_idx, device)
            with torch.no_grad():
                if is_attn_arch:
                    full_logits, attn_info = model(single_batch, return_attention=True)
                    n_p = int(attn_info["n_patches"])
                    n_d = int(attn_info["n_demo"])
                    n_l = int(attn_info["n_labels"])
                    label_start = n_p + n_d
                    rollout = compute_rollout_batch(attn_info["attentions"])[0]
                    final_a = attn_info["attentions"][-1][0].mean(dim=0).detach()
                    final_q_idx = c_idx if final_a.shape[0] == n_l else (label_start + c_idx)
                    roll_vec = rollout[label_start + c_idx, n_p:label_start].cpu().numpy()
                    fin_vec = final_a[final_q_idx, n_p:label_start].cpu().numpy()
                else:
                    full_logits = model(single_batch)
                    roll_vec = None
                    fin_vec = None

                full_logit = float(full_logits[0, c_idx].item())

                # Batch all N_d leave-one-feature-out perturbations together
                masked_batch = _repeat_single_batch(single_batch, n_demo)
                num_v = masked_batch["demo_num_value"].clone()
                cat_v = masked_batch["demo_cat_value"].clone()
                miss_v = masked_batch["demo_missing"].clone()
                for d_idx, spec in enumerate(demo_specs):
                    if spec.kind == "numeric":
                        num_v[d_idx, d_idx, 0] = 0.0
                    else:
                        cat_v[d_idx, d_idx] = 0
                    miss_v[d_idx, d_idx, 0] = 1.0
                masked_batch["demo_num_value"] = num_v
                masked_batch["demo_cat_value"] = cat_v
                masked_batch["demo_missing"] = miss_v

                masked_logits = model(masked_batch)[:, c_idx].detach().cpu().numpy()
                signed_delta = full_logit - masked_logits
                abs_delta = np.abs(signed_delta)

            all_signed_delta.append(signed_delta)
            all_abs_delta.append(abs_delta)
            if is_attn_arch and roll_vec is not None and fin_vec is not None:
                all_roll_attn.append(roll_vec)
                all_fin_attn.append(fin_vec)
                r_rho = _safe_spearman(roll_vec, abs_delta)
                f_rho = _safe_spearman(fin_vec, abs_delta)
                if not math.isnan(r_rho):
                    per_sample_roll_rho.append(r_rho)
                if not math.isnan(f_rho):
                    per_sample_fin_rho.append(f_rho)
                per_sample_roll_top1.append(_topk_overlap(roll_vec, abs_delta, 1))
                per_sample_roll_top3.append(_topk_overlap(roll_vec, abs_delta, 3))

        mean_abs_delta = np.mean(np.stack(all_abs_delta, axis=0), axis=0)
        mean_signed_delta = np.mean(np.stack(all_signed_delta, axis=0), axis=0)
        mean_roll = np.mean(np.stack(all_roll_attn, axis=0), axis=0) if all_roll_attn else None
        mean_fin = np.mean(np.stack(all_fin_attn, axis=0), axis=0) if all_fin_attn else None

        cohort_roll_rho = _safe_spearman(mean_roll, mean_abs_delta) if mean_roll is not None else math.nan
        cohort_fin_rho = _safe_spearman(mean_fin, mean_abs_delta) if mean_fin is not None else math.nan
        sample_roll_rho = float(np.mean(per_sample_roll_rho)) if per_sample_roll_rho else math.nan
        sample_fin_rho = float(np.mean(per_sample_fin_rho)) if per_sample_fin_rho else math.nan
        top1_mean = float(np.nanmean(per_sample_roll_top1)) if per_sample_roll_top1 else math.nan
        top3_mean = float(np.nanmean(per_sample_roll_top3)) if per_sample_roll_top3 else math.nan

        for name, v, bucket in (
            ("r", sample_roll_rho, macro_roll_rhos),
            ("f", sample_fin_rho, macro_fin_rhos),
            ("t1", top1_mean, macro_roll_top1),
            ("t3", top3_mean, macro_roll_top3),
            ("cr", cohort_roll_rho, macro_cohort_roll_rhos),
            ("cf", cohort_fin_rho, macro_cohort_fin_rhos),
        ):
            del name
            if not math.isnan(v):
                bucket.append(v)

        rows.append({
            "label": lbl,
            "n_samples": len(sample_ids),
            "mean_abs_delta_logit": float(np.mean(mean_abs_delta)),
            "sample_rollout_spearman": sample_roll_rho,
            "sample_final_spearman": sample_fin_rho,
            "cohort_rollout_spearman": cohort_roll_rho,
            "cohort_final_spearman": cohort_fin_rho,
            "rollout_top1_overlap": top1_mean,
            "rollout_top3_overlap": top3_mean,
        })

        for d_idx, spec in enumerate(demo_specs):
            ranking_rows.append({
                "label": lbl,
                "feature": spec.name,
                "kind": spec.kind,
                "mean_abs_delta_logit": float(mean_abs_delta[d_idx]),
                "mean_signed_delta_logit": float(mean_signed_delta[d_idx]),
                "mean_rollout_attn": float(mean_roll[d_idx]) if mean_roll is not None else math.nan,
                "mean_final_attn": float(mean_fin[d_idx]) if mean_fin is not None else math.nan,
            })

    summary = {
        "macro_sample_rollout_spearman": float(np.mean(macro_roll_rhos)) if macro_roll_rhos else math.nan,
        "macro_sample_final_spearman": float(np.mean(macro_fin_rhos)) if macro_fin_rhos else math.nan,
        "macro_cohort_rollout_spearman": float(np.mean(macro_cohort_roll_rhos)) if macro_cohort_roll_rhos else math.nan,
        "macro_cohort_final_spearman": float(np.mean(macro_cohort_fin_rhos)) if macro_cohort_fin_rhos else math.nan,
        "macro_rollout_top1_overlap": float(np.mean(macro_roll_top1)) if macro_roll_top1 else math.nan,
        "macro_rollout_top3_overlap": float(np.mean(macro_roll_top3)) if macro_roll_top3 else math.nan,
    }
    rows.append({
        "label": "MACRO",
        "n_samples": sum(len(v) for v in pos_indices_by_label.values()),
        "mean_abs_delta_logit": float(np.mean([r["mean_abs_delta_logit"] for r in rows])) if rows else math.nan,
        "sample_rollout_spearman": summary["macro_sample_rollout_spearman"],
        "sample_final_spearman": summary["macro_sample_final_spearman"],
        "cohort_rollout_spearman": summary["macro_cohort_rollout_spearman"],
        "cohort_final_spearman": summary["macro_cohort_final_spearman"],
        "rollout_top1_overlap": summary["macro_rollout_top1_overlap"],
        "rollout_top3_overlap": summary["macro_rollout_top3_overlap"],
    })
    return pd.DataFrame(rows), pd.DataFrame(ranking_rows), summary


def evaluate_cohort_attention_summary(
    artifacts: Dict[str, Any],
    loader: Any,
    device: torch.device,
) -> Dict[str, Any]:
    """Aggregates cohort-wide modality attention mass split & 7x7 disease interaction matrices."""
    model = artifacts["model"]
    labels = artifacts["labels"]
    n_labels = len(labels)

    sum_final_l2l = np.zeros((n_labels, n_labels), dtype=np.float64)
    sum_roll_l2l = np.zeros((n_labels, n_labels), dtype=np.float64)
    overall_mass_sum: Optional[Dict[str, np.ndarray]] = None
    pos_mass_sum: Dict[str, np.ndarray] = {lbl: np.zeros(3, dtype=np.float64) for lbl in labels}
    pos_counts: Dict[str, int] = {lbl: 0 for lbl in labels}
    total_n = 0

    with torch.no_grad():
        for batch in loader:
            batch_dev = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            targets = batch_dev["y"].detach().cpu().numpy()
            _, info = model(batch_dev, return_attention=True)
            attns = info["attentions"]
            n_p = int(info["n_patches"])
            n_d = int(info["n_demo"])
            n_l = int(info["n_labels"])
            label_start = n_p + n_d
            bsz = targets.shape[0]

            rollout = compute_rollout_batch(attns)  # [B, N, N]
            final_a = attns[-1].mean(dim=1).detach()  # [B, Q, N]
            fin_offset = 0 if final_a.shape[1] == n_l else label_start

            fin_l2l = final_a[:, fin_offset:, label_start:].cpu().numpy()
            roll_l2l = rollout[:, label_start:, label_start:].cpu().numpy()
            sum_final_l2l += fin_l2l.sum(axis=0)
            sum_roll_l2l += roll_l2l.sum(axis=0)

            if overall_mass_sum is None:
                overall_mass_sum = {f"layer_{idx}": np.zeros(3, dtype=np.float64) for idx in range(len(attns))}
                overall_mass_sum["rollout"] = np.zeros(3, dtype=np.float64)

            for l_idx, attn_l in enumerate(attns):
                a_m = attn_l.mean(dim=1).detach()
                off = 0 if a_m.shape[1] == n_l else label_start
                lbl_rows = a_m[:, off:, :]  # [B, n_l, N]
                p_m = float(lbl_rows[:, :, :n_p].sum(dim=-1).mean(dim=1).sum().item())
                c_m = float(lbl_rows[:, :, n_p:label_start].sum(dim=-1).mean(dim=1).sum().item()) if n_d > 0 else 0.0
                l_m = float(lbl_rows[:, :, label_start:].sum(dim=-1).mean(dim=1).sum().item())
                overall_mass_sum[f"layer_{l_idx}"] += np.array([p_m, c_m, l_m])

            roll_lbl_rows = rollout[:, label_start:, :]  # [B, n_l, N]
            r_p = roll_lbl_rows[:, :, :n_p].sum(dim=-1).cpu().numpy()
            r_c = roll_lbl_rows[:, :, n_p:label_start].sum(dim=-1).cpu().numpy() if n_d > 0 else np.zeros((bsz, n_l))
            r_l = roll_lbl_rows[:, :, label_start:].sum(dim=-1).cpu().numpy()
            overall_mass_sum["rollout"] += np.array([r_p.mean(axis=1).sum(), r_c.mean(axis=1).sum(), r_l.mean(axis=1).sum()])

            for c_idx, lbl in enumerate(labels):
                mask = targets[:, c_idx] > 0.5
                if np.any(mask):
                    pos_mass_sum[lbl] += np.array([r_p[mask, c_idx].sum(), r_c[mask, c_idx].sum(), r_l[mask, c_idx].sum()])
                    pos_counts[lbl] += int(mask.sum())

            total_n += bsz

    denom = max(total_n, 1)
    overall_avg = {
        k: {"patches": float(v[0] / denom), "context": float(v[1] / denom), "labels": float(v[2] / denom)}
        for k, v in (overall_mass_sum or {}).items()
    }
    per_label_roll = {}
    for lbl in labels:
        cnt = max(pos_counts[lbl], 1)
        v = pos_mass_sum[lbl] / cnt
        per_label_roll[lbl] = {"n_pos": pos_counts[lbl], "patches": float(v[0]), "context": float(v[1]), "labels": float(v[2])}

    return {
        "n_samples": total_n,
        "labels": labels,
        "overall_modality_mass": overall_avg,
        "per_label_positive_rollout_mass": per_label_roll,
        "label_to_label_final_mean": (sum_final_l2l / denom).tolist(),
        "label_to_label_rollout_mean": (sum_roll_l2l / denom).tolist(),
    }


def evaluate_missing_covariate_robustness(
    artifacts: Dict[str, Any],
    loader: Any,
    device: torch.device,
    drop_rates: Sequence[float],
    seed: int,
) -> pd.DataFrame:
    model = artifacts["model"]
    labels = artifacts["labels"]
    n_demo = len(artifacts["demo_specs"])
    rows: List[Dict[str, Any]] = []
    baseline_auprc: Optional[float] = None

    for rate in sorted(float(r) for r in drop_rates):
        rng = np.random.default_rng(seed + int(round(rate * 1000)))
        all_targets = []
        all_probs = []
        with torch.no_grad():
            for batch in loader:
                batch_dev = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                if rate > 0.0 and n_demo > 0:
                    bsz = batch_dev["demo_field_idx"].shape[0]
                    if rate >= 1.0:
                        drop_mask = np.ones((bsz, n_demo), dtype=bool)
                    else:
                        drop_mask = rng.random((bsz, n_demo)) < rate
                    dm_t = torch.from_numpy(drop_mask).to(device)
                    num_v = batch_dev["demo_num_value"].clone()
                    cat_v = batch_dev["demo_cat_value"].clone()
                    miss_v = batch_dev["demo_missing"].clone()
                    num_v[dm_t.unsqueeze(-1)] = 0.0
                    cat_v[dm_t] = 0
                    miss_v[dm_t.unsqueeze(-1)] = 1.0
                    batch_dev["demo_num_value"] = num_v
                    batch_dev["demo_cat_value"] = cat_v
                    batch_dev["demo_missing"] = miss_v

                logits = model(batch_dev)
                all_targets.append(batch_dev["y"].detach().cpu().numpy())
                all_probs.append(torch.sigmoid(logits).detach().cpu().numpy())

        targets = np.concatenate(all_targets, axis=0)
        probs = np.concatenate(all_probs, axis=0)
        mf, summary, _ = evaluate_multilabel_predictions(targets=targets, probabilities=probs, label_names=labels, thresholds=0.5)
        macro_auprc = float(summary["macro_auprc"])
        if baseline_auprc is None and rate == 0.0:
            baseline_auprc = macro_auprc

        row: Dict[str, Any] = {
            "drop_rate": rate,
            "macro_auprc": macro_auprc,
            "delta_auprc_vs_0": (macro_auprc - baseline_auprc) if baseline_auprc is not None else math.nan,
            "macro_auroc": float(summary["macro_auroc"]),
            "macro_ece": float(summary["macro_ece"]),
            "macro_brier": float(summary["macro_brier"]),
        }
        for _, r in mf.iterrows():
            row[f"auprc_{r['label']}"] = float(r["auprc"])
        rows.append(row)

    return pd.DataFrame(rows)


def _fmt(v: Any) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "N/A"
    return f"{float(v):.4f}"


def evaluate_single_run(
    run_dir: Path,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    artifacts = load_run_artifacts(run_dir=run_dir, split=args.split, root_override=args.root, device=device)
    out_dir = run_dir / f"faithfulness_{args.split}"
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = artifacts["dataset"]
    loader = create_dataloader(
        dataset=dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        seed=args.seed,
        is_graph=True,
    )
    all_targets = np.vstack([s["label_vector"] for s in dataset.samples])
    pos_spatial = _select_positive_indices(all_targets, args.spatial_max_per_label, args.seed)
    pos_cov = _select_positive_indices(all_targets, args.cov_max_per_label, args.seed + 17)

    print(f"\n=== Faithfulness Evaluation: {artifacts['run_name']} ({artifacts['arch_family']}, split={args.split}, N={len(dataset)}) ===")
    result_summary: Dict[str, Any] = {
        "run_name": artifacts["run_name"],
        "run_dir": str(run_dir),
        "arch_family": artifacts["arch_family"],
        "modality": artifacts["cfg"].get("modality"),
        "split": args.split,
        "n_eval_samples": len(dataset),
        "spatial": None,
        "covariate": None,
        "missing_robustness": None,
        "cohort_attention_rollout_mass": None,
    }

    md_sections = [
        f"# Cohort Faithfulness Report: `{artifacts['run_name']}`",
        f"- **Architecture:** `{artifacts['arch_family']}` | **Modality:** `{artifacts['cfg'].get('modality')}` | **Split:** `{args.split}` ($N={len(dataset)}$)\n",
    ]

    if (not args.skip_spatial) and artifacts["use_image_features"]:
        spatial_df, spatial_sum = evaluate_spatial_faithfulness(
            artifacts=artifacts,
            pos_indices_by_label=pos_spatial,
            device=device,
            steps=args.spatial_steps,
            blur_sigma=args.blur_sigma,
            seed=args.seed,
        )
        spatial_df.to_csv(out_dir / "spatial_faithfulness.csv", index=False)
        result_summary["spatial"] = spatial_sum
        md_sections.append("## 1. Spatial Faithfulness (Gaussian-Blurred Masking, Macro Average)\n")
        md_sections.append("| Method | Insertion AUC | Deletion AUC | Ins - Del |")
        md_sections.append("| --- | --- | --- | --- |")
        for m_name, vals in spatial_sum.items():
            md_sections.append(
                f"| `{m_name}` | {_fmt(vals['macro_insertion_auc'])} | {_fmt(vals['macro_deletion_auc'])} | {_fmt(vals['macro_ins_minus_del'])} |"
            )
        md_sections.append("")

    if (not args.skip_covariate) and artifacts["use_context"]:
        cov_df, rank_df, cov_sum = evaluate_covariate_faithfulness(
            artifacts=artifacts,
            pos_indices_by_label=pos_cov,
            device=device,
        )
        cov_df.to_csv(out_dir / "covariate_faithfulness.csv", index=False)
        rank_df.to_csv(out_dir / "covariate_feature_ranking.csv", index=False)
        result_summary["covariate"] = cov_sum
        md_sections.append("## 2. Clinical Covariate Attribution Faithfulness (Macro Average)\n")
        md_sections.append(
            f"- **Per-Sample Spearman rho (Rollout / Final):** `{_fmt(cov_sum['macro_sample_rollout_spearman'])}` / `{_fmt(cov_sum['macro_sample_final_spearman'])}`\n"
            f"- **Cohort-Mean Spearman rho (Rollout / Final):** `{_fmt(cov_sum['macro_cohort_rollout_spearman'])}` / `{_fmt(cov_sum['macro_cohort_final_spearman'])}`\n"
            f"- **Top-1 / Top-3 Rollout-Counterfactual Overlap:** `{_fmt(cov_sum['macro_rollout_top1_overlap'])}` / `{_fmt(cov_sum['macro_rollout_top3_overlap'])}`\n"
        )

    if artifacts["arch_family"] in ATTENTION_ARCHES:
        attn_sum = evaluate_cohort_attention_summary(artifacts=artifacts, loader=loader, device=device)
        write_json(out_dir / "modality_and_label_attention.json", attn_sum)
        roll_m = attn_sum["overall_modality_mass"].get("rollout")
        result_summary["cohort_attention_rollout_mass"] = roll_m
        if roll_m:
            md_sections.append("## 3. Cohort-Wide Rollout Modality Attention Mass\n")
            md_sections.append(
                f"- **Patches:** `{roll_m['patches']*100:.2f}%` | **Clinical Context:** `{roll_m['context']*100:.2f}%` | **Labels:** `{roll_m['labels']*100:.2f}%`\n"
            )

    if (not args.skip_missing) and artifacts["use_context"]:
        miss_df = evaluate_missing_covariate_robustness(
            artifacts=artifacts,
            loader=loader,
            device=device,
            drop_rates=args.drop_rates,
            seed=args.seed,
        )
        miss_df.to_csv(out_dir / "missing_covariate_robustness.csv", index=False)
        result_summary["missing_robustness"] = {
            f"{float(r['drop_rate']):.2f}": float(r["macro_auprc"]) for _, r in miss_df.iterrows()
        }
        md_sections.append("## 4. Missing-Covariate Robustness Curve\n")
        md_sections.append("| Drop Rate | Macro AUPRC | dAUPRC vs 0% | Macro AUROC | ECE | Brier |")
        md_sections.append("| --- | --- | --- | --- | --- | --- |")
        for _, r in miss_df.iterrows():
            md_sections.append(
                f"| {int(round(float(r['drop_rate'])*100))}% | {_fmt(r['macro_auprc'])} | {_fmt(r['delta_auprc_vs_0'])} | "
                f"{_fmt(r['macro_auroc'])} | {_fmt(r['macro_ece'])} | {_fmt(r['macro_brier'])} |"
            )
        md_sections.append("")

    write_json(out_dir / "faithfulness_summary.json", result_summary)
    report_text = "\n".join(md_sections) + "\n"
    (out_dir / "faithfulness_report.md").write_text(report_text, encoding="utf-8")
    print(report_text)
    print(f"--> Saved faithfulness artifacts to {out_dir}")
    return result_summary


def write_comparison_table(summaries: List[Dict[str, Any]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    md_lines = [
        "# Cohort Faithfulness Multi-Run Comparison",
        "",
        "| Run | Arch | Spatial Ins-Del (Rollout) | Spatial Ins-Del (IxG) | Spatial Ins-Del (Random) | Cov Spearman (Rollout) | Cov Top-3 | AUPRC (0%->50%->100% Drop) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in summaries:
        sp = s.get("spatial") or {}
        cov = s.get("covariate") or {}
        mr = s.get("missing_robustness") or {}
        roll_diff = (sp.get("attention_rollout") or {}).get("macro_ins_minus_del", math.nan)
        ixg_diff = (sp.get("patch_input_x_grad") or {}).get("macro_ins_minus_del", math.nan)
        rnd_diff = (sp.get("random") or {}).get("macro_ins_minus_del", math.nan)
        cov_rho = cov.get("macro_sample_rollout_spearman", math.nan)
        cov_t3 = cov.get("macro_rollout_top3_overlap", math.nan)
        drop_str = (
            f"{_fmt(mr.get('0.00'))}->{_fmt(mr.get('0.50'))}->{_fmt(mr.get('1.00'))}"
            if mr
            else "N/A"
        )
        rows.append({
            "run_name": s["run_name"],
            "arch_family": s["arch_family"],
            "spatial_ins_del_rollout": roll_diff,
            "spatial_ins_del_ixg": ixg_diff,
            "spatial_ins_del_random": rnd_diff,
            "cov_sample_rollout_spearman": cov_rho,
            "cov_rollout_top3_overlap": cov_t3,
            "miss_auprc_0": mr.get("0.00", math.nan),
            "miss_auprc_50": mr.get("0.50", math.nan),
            "miss_auprc_100": mr.get("1.00", math.nan),
        })
        md_lines.append(
            f"| `{s['run_name']}` | {s['arch_family']} | {_fmt(roll_diff)} | {_fmt(ixg_diff)} | "
            f"{_fmt(rnd_diff)} | {_fmt(cov_rho)} | {_fmt(cov_t3)} | {drop_str} |"
        )
    pd.DataFrame(rows).to_csv(out_dir / "faithfulness_comparison.csv", index=False)
    md_text = "\n".join(md_lines) + "\n"
    (out_dir / "faithfulness_comparison.md").write_text(md_text, encoding="utf-8")
    print("\n" + md_text)
    print(f"--> Saved comparison table to {out_dir}")


def main() -> None:
    args = parse_args()
    set_seed(args.seed, deterministic=False)
    device = select_device(args.device)
    print(f"Running eval_cohort_faithfulness.py on device={device} (split={args.split})")

    resolved_dirs = [d.expanduser().resolve() for d in args.run_dirs]
    summaries = [evaluate_single_run(d, args, device) for d in resolved_dirs]
    if len(summaries) > 1:
        if args.compare_out_dir is not None:
            comp_dir = args.compare_out_dir.expanduser().resolve()
        else:
            comp_dir = Path(os.path.commonpath([str(d) for d in resolved_dirs]))
        write_comparison_table(summaries, comp_dir)


if __name__ == "__main__":
    main()

