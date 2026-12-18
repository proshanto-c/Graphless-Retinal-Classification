import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from typing import Any, Dict, List, Optional
from utils.metrics import evaluate_multilabel_predictions
from utils.util_functions import autocast_context

# Assuming these are imported at the top of your train.py file
# from util_functions import autocast_context
# from metrics import evaluate_multilabel_predictions


class ModelEMA:
    """Exponential Moving Average of model parameters and buffers with step warmup."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.num_updates = 0
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        src_params = dict(model.named_parameters())
        for name, ema_p in self.module.named_parameters():
            src_p = src_params[name]
            if ema_p.dtype.is_floating_point:
                ema_p.mul_(d).add_(src_p.detach(), alpha=1.0 - d)
            else:
                ema_p.copy_(src_p.detach())
        src_bufs = dict(model.named_buffers())
        for name, ema_b in self.module.named_buffers():
            ema_b.copy_(src_bufs[name].detach())


def graph_epoch(
    model: nn.Module,
    loader: Any,
    criterion: nn.Module,
    device: torch.device,
    amp_enabled: bool,
    label_columns: List[str],
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Any = None,
    desc: str = "Processing",
    threshold: float = 0.5,
    accum_steps: int = 1,
    max_grad_norm: Optional[float] = None,
    kd_teacher_cache: Optional[Dict[str, torch.Tensor]] = None,
    kd_alpha: float = 0.5,
    kd_temp: float = 2.0,
    kd_feat_weight: float = 0.2,
    kd_patch_proj: Optional[nn.Module] = None,
    model_ema: Optional[ModelEMA] = None,
) -> Dict[str, Any]:
    """
    Executes a single epoch (training or validation) for the Heterogeneous Graph Neural Network.
    If an optimizer is provided, the model will backpropagate and update weights.
    """
    is_training = optimizer is not None
    model.train(is_training)
    if kd_patch_proj is not None:
        kd_patch_proj.train(is_training)
    
    total_loss = 0.0
    total_examples = 0
    all_targets = []
    all_logits = []
    all_probs = []

    # Wrap the loader in a progress bar
    pbar = tqdm(loader, desc=desc, leave=False)
    
    if is_training and optimizer is not None and (0 % accum_steps == 0):
        optimizer.zero_grad(set_to_none=True)
    
    for i, batch in enumerate(pbar):
        if isinstance(batch, dict):
            batch = {
                k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()
            }
            targets_tensor = batch["y"]
        else:
            batch = batch.to(device)
            targets_tensor = batch.y
        
        with torch.set_grad_enabled(is_training):
            # 1. Forward Pass using modular autocast context
            with autocast_context(amp_enabled):
                if is_training and kd_teacher_cache is not None:
                    kd_mode = kd_teacher_cache.get("mode", "checkpoint")
                    idx = batch["sample_idx"].cpu()
                    flipped = batch["is_flipped"].cpu()
                    if kd_mode == "raw_features":
                        if kd_patch_proj is None:
                            raise ValueError("kd_patch_proj is required for raw_features KD mode.")
                        logits, student_patches = model(batch, return_patch_tokens=True)
                        loss_hard = criterion(logits.float(), targets_tensor.view_as(logits).float())
                        t_global = torch.where(
                            flipped.unsqueeze(-1),
                            kd_teacher_cache["global_flip"][idx],
                            kd_teacher_cache["global_orig"][idx],
                        ).to(device, non_blocking=True).float()
                        t_spatial = torch.where(
                            flipped.view(-1, 1, 1),
                            kd_teacher_cache["spatial_flip"][idx],
                            kd_teacher_cache["spatial_orig"][idx],
                        ).to(device, non_blocking=True).float()
                        s_patches = student_patches.float()
                        s_global = s_patches.mean(dim=1)
                        g_s = int(round(s_patches.shape[1] ** 0.5))
                        g_t = int(kd_teacher_cache["spatial_grid"])
                        s_spatial = F.adaptive_avg_pool2d(
                            s_patches.transpose(1, 2).reshape(s_patches.shape[0], -1, g_s, g_s),
                            (g_t, g_t),
                        ).flatten(2).transpose(1, 2)
                        s_global_proj = kd_patch_proj(s_global).float()
                        s_spatial_proj = kd_patch_proj(s_spatial).float()
                        loss_global = (1.0 - F.cosine_similarity(s_global_proj, t_global, dim=-1)).mean()
                        loss_spatial = (1.0 - F.cosine_similarity(s_spatial_proj, t_spatial, dim=-1)).mean()
                        loss = loss_hard + kd_feat_weight * 0.5 * (loss_global + loss_spatial)
                    else:
                        logits, student_label_emb = model(batch, return_label_embeddings=True)
                        t_logits = torch.where(
                            flipped.unsqueeze(-1),
                            kd_teacher_cache["logits_flip"][idx],
                            kd_teacher_cache["logits_orig"][idx],
                        ).to(device, non_blocking=True).float()
                        loss_hard = criterion(logits.float(), targets_tensor.view_as(logits).float())
                        soft_targets = torch.sigmoid(t_logits / kd_temp)
                        loss_kd_logit = (
                            F.binary_cross_entropy_with_logits(logits.float() / kd_temp, soft_targets)
                            * (kd_temp ** 2)
                        )
                        loss = (1.0 - kd_alpha) * loss_hard + kd_alpha * loss_kd_logit
                        if kd_feat_weight > 0.0:
                            t_emb = torch.where(
                                flipped.view(-1, 1, 1),
                                kd_teacher_cache["label_emb_flip"][idx],
                                kd_teacher_cache["label_emb_orig"][idx],
                            ).to(device, non_blocking=True).float()
                            loss_feat = (
                                1.0 - F.cosine_similarity(student_label_emb.float(), t_emb, dim=-1)
                            ).mean()
                            loss = loss + kd_feat_weight * loss_feat
                else:
                    logits = model(batch)
                    # Reshape targets to match logits dynamically
                    loss = criterion(logits, targets_tensor.view_as(logits).float())
                if is_training and accum_steps > 1:
                    loss_scaled = loss / accum_steps
                else:
                    loss_scaled = loss

            # 2. Backward Pass (Training Only)
            if is_training:
                if scaler is not None and amp_enabled:
                    scaler.scale(loss_scaled).backward()
                    if (i + 1) % accum_steps == 0 or (i + 1) == len(loader):
                        if max_grad_norm is not None:
                            scaler.unscale_(optimizer)
                            clip_params = list(model.parameters()) + (
                                list(kd_patch_proj.parameters()) if kd_patch_proj is not None else []
                            )
                            torch.nn.utils.clip_grad_norm_(clip_params, max_grad_norm)
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                        if model_ema is not None:
                            model_ema.update(getattr(model, "_orig_mod", model))
                else:
                    loss_scaled.backward()
                    if (i + 1) % accum_steps == 0 or (i + 1) == len(loader):
                        if max_grad_norm is not None:
                            clip_params = list(model.parameters()) + (
                                list(kd_patch_proj.parameters()) if kd_patch_proj is not None else []
                            )
                            torch.nn.utils.clip_grad_norm_(clip_params, max_grad_norm)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        if model_ema is not None:
                            model_ema.update(getattr(model, "_orig_mod", model))

        # 3. Batch Tracking
        bs = int(targets_tensor.size(0))
        current_loss = float(loss.item())
        total_loss += current_loss * bs
        total_examples += bs
        
        pbar.set_postfix({"loss": f"{current_loss:.4f}"})
        
        all_targets.append(targets_tensor.detach().cpu().numpy())
        all_logits.append(logits.detach().cpu().numpy())
        all_probs.append(torch.sigmoid(logits).detach().cpu().numpy())

    # 4. Aggregation
    targets = np.concatenate(all_targets, axis=0)
    raw_logits = np.concatenate(all_logits, axis=0)
    probabilities = np.concatenate(all_probs, axis=0)

    # Ensure 2D shapes for metrics calculation
    if targets.ndim == 1 and probabilities.ndim > 1:
        targets = targets.reshape(-1, probabilities.shape[1])

    # 5. Metric Evaluation via modular metrics.py
    metrics_frame, summary, _ = evaluate_multilabel_predictions(
        targets=targets,
        probabilities=probabilities,
        label_names=label_columns,
        thresholds=threshold,
    )

    return {
        "loss": total_loss / max(total_examples, 1),
        "metrics_frame": metrics_frame,
        "summary": summary,
        "targets": targets,
        "logits": raw_logits,
        "probabilities": probabilities,
    }

def image_epoch(
    model: nn.Module,
    loader: Any,
    criterion: nn.Module,
    device: torch.device,
    amp_enabled: bool,
    label_columns: List[str],
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Any = None,
    desc: str = "Processing",
    threshold: float = 0.5
) -> Dict[str, Any]:
    """
    Executes a single epoch (training or validation) for standard image models.
    """
    is_training = optimizer is not None
    model.train(is_training)
    
    total_loss = 0.0
    total_examples = 0
    all_targets = []
    all_logits = []
    all_probs = []

    # Wrap the loader in a progress bar
    pbar = tqdm(loader, desc=desc, leave=False)
    
    for i, batch in enumerate(pbar):
        # image dataset returns dict with "image" and "target"
        images = batch["image"].to(device)
        targets = batch["target"].to(device)
        
        with torch.set_grad_enabled(is_training):
            # 1. Forward Pass
            with autocast_context(amp_enabled):
                if "context" in batch:
                    contexts = batch["context"].to(device)
                    logits = model(images, contexts)
                else:
                    logits = model(images)
                loss = criterion(logits, targets.view_as(logits).float())

            # 2. Backward Pass
            if is_training:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None and amp_enabled:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

        # 3. Batch Tracking
        bs = int(targets.size(0))
        current_loss = float(loss.item())
        total_loss += current_loss * bs
        total_examples += bs
        
        pbar.set_postfix({"loss": f"{current_loss:.4f}"})
        
        all_targets.append(targets.detach().cpu().numpy())
        all_probs.append(torch.sigmoid(logits).detach().cpu().numpy())

    # 4. Aggregation
    targets_np = np.concatenate(all_targets, axis=0)
    probabilities_np = np.concatenate(all_probs, axis=0)
    
    # Ensure 2D shapes for metrics calculation
    if targets_np.ndim == 1 and probabilities_np.ndim > 1:
        targets_np = targets_np.reshape(-1, probabilities_np.shape[1])
        
    # 5. Metric Evaluation
    metrics_frame, summary, _ = evaluate_multilabel_predictions(
        targets=targets_np, 
        probabilities=probabilities_np, 
        label_names=label_columns, 
        thresholds=threshold
    )
    
    return {
        "loss": total_loss / max(total_examples, 1),
        "metrics_frame": metrics_frame,
        "summary": summary,
        "targets": targets_np,
        "probabilities": probabilities_np,
    }