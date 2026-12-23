import math
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DemographicSpec:
    name: str
    kind: str  # numeric or categorical
    mean: float = 0.0
    std: float = 1.0
    vocab: Optional[Dict[str, int]] = None


def _sincos_1d(positions: torch.Tensor, dim: int) -> torch.Tensor:
    """Computes 1D sinusoidal embeddings of shape [M, dim] for position vector [M]."""
    half = dim // 2
    if half > 0:
        freq = 1.0 / (10000.0 ** (torch.arange(half, dtype=torch.float32) / half))
        angles = positions.float().unsqueeze(1) * freq.unsqueeze(0)
        emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)
    else:
        emb = torch.empty((positions.numel(), 0), dtype=torch.float32)
    if emb.shape[1] < dim:
        emb = F.pad(emb, (0, dim - emb.shape[1]))
    return emb


def _build_2d_sincos_pos_embed(grid_h: int, grid_w: int, hidden_dim: int) -> torch.Tensor:
    """Builds 2D sinusoidal positional embeddings [1, grid_h * grid_w, hidden_dim] in row-major order."""
    dim_h = hidden_dim // 2
    dim_w = hidden_dim - dim_h
    coords_y = torch.arange(grid_h).repeat_interleave(grid_w)
    coords_x = torch.arange(grid_w).repeat(grid_h)
    emb_y = _sincos_1d(coords_y, dim_h)
    emb_x = _sincos_1d(coords_x, dim_w)
    return torch.cat([emb_y, emb_x], dim=-1).unsqueeze(0)


def _pool_patch_tokens(
    tokens: torch.Tensor,
    src_h: int,
    src_w: int,
    dst_h: int,
    dst_w: int,
) -> torch.Tensor:
    """Spatially pools patch tokens [N, src_h*src_w, C] to [N, dst_h*dst_w, C]."""
    if (src_h, src_w) == (dst_h, dst_w):
        return tokens
    bsz, _, ch = tokens.shape
    grid = tokens.transpose(1, 2).reshape(bsz, ch, src_h, src_w)
    pooled = F.adaptive_avg_pool2d(grid, (dst_h, dst_w))
    return pooled.flatten(2).transpose(1, 2)


def _resolve_graph_grid(
    image_size: int,
    patch_size: int,
    graph_grid_size: Optional[int],
) -> Tuple[int, int, int, int, Optional[int]]:
    """Validates and resolves (backbone_h, backbone_w, graph_h, graph_w, graph_grid_size)."""
    if image_size % patch_size != 0:
        raise ValueError(
            f"image_size ({image_size}) must be divisible by patch_size ({patch_size})."
        )
    backbone_grid = image_size // patch_size
    if graph_grid_size is None:
        return backbone_grid, backbone_grid, backbone_grid, backbone_grid, None
    g = int(graph_grid_size)
    if g < 1 or g > backbone_grid:
        raise ValueError(
            f"graph_grid_size ({g}) must be in [1, {backbone_grid}] for image_size={image_size}, patch_size={patch_size}."
        )
    if image_size % g != 0:
        raise ValueError(
            f"image_size ({image_size}) must be divisible by graph_grid_size ({g}) for exact spatial patch mapping."
        )
    return backbone_grid, backbone_grid, g, g, g


class ViTPatchEmbed(nn.Module):
    """
    Direct ViT-style non-overlapping patchification and linear projection
    with learnable 2D sinusoidal-initialized positional embeddings on patch tokens.
    """

    def __init__(
        self,
        image_size: int = 512,
        patch_size: int = 32,
        in_channels: int = 3,
        hidden_dim: int = 128,
        graph_grid_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.backbone_grid_h, self.backbone_grid_w, self.grid_h, self.grid_w, self.graph_grid_size = (
            _resolve_graph_grid(image_size, patch_size, graph_grid_size)
        )
        self.image_size = image_size
        self.patch_size = patch_size
        self.n_patches = self.grid_h * self.grid_w

        self.proj = nn.Conv2d(in_channels, hidden_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(hidden_dim)
        self.pos_embed = nn.Parameter(_build_2d_sincos_pos_embed(self.grid_h, self.grid_w, hidden_dim))

    def forward(self, imgs: torch.Tensor) -> torch.Tensor:
        if imgs.shape[-2:] != (self.image_size, self.image_size):
            raise ValueError(
                f"Expected image spatial dims ({self.image_size}, {self.image_size}), "
                f"got {tuple(imgs.shape[-2:])}."
            )
        # [N, C, H, W] -> [N, D, backbone_grid_h, backbone_grid_w] -> [N, n_patches, D]
        x = self.proj(imgs).flatten(2).transpose(1, 2)
        x = _pool_patch_tokens(x, self.backbone_grid_h, self.backbone_grid_w, self.grid_h, self.grid_w)
        return self.norm(x) + self.pos_embed.to(dtype=x.dtype)


class ConvStemPatchEmbed(nn.Module):
    """
    Lightweight convolutional stem (ViT_C / Xiao et al.) replacing a single large
    non-overlapping linear patch projection with a stack of stride-2 3x3 convolutions
    followed by a 1x1 projection, LayerNorm, and 2D sinusoidal positional embeddings.
    """

    def __init__(
        self,
        image_size: int = 512,
        patch_size: int = 32,
        in_channels: int = 3,
        hidden_dim: int = 128,
        graph_grid_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.backbone_grid_h, self.backbone_grid_w, self.grid_h, self.grid_w, self.graph_grid_size = (
            _resolve_graph_grid(image_size, patch_size, graph_grid_size)
        )
        if patch_size < 2 or (patch_size & (patch_size - 1)) != 0:
            raise ValueError(
                f"ConvStemPatchEmbed requires patch_size to be a power of 2 >= 2, got {patch_size}."
            )

        self.image_size = image_size
        self.patch_size = patch_size
        self.n_patches = self.grid_h * self.grid_w

        num_stages = int(math.log2(patch_size))
        channels = [max(32, hidden_dim // (2 ** (num_stages - 1 - i))) for i in range(num_stages)]

        layers = []
        prev_ch = in_channels
        for ch in channels:
            layers.extend([
                nn.Conv2d(prev_ch, ch, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(ch),
                nn.GELU(),
            ])
            prev_ch = ch
        layers.append(nn.Conv2d(prev_ch, hidden_dim, kernel_size=1, stride=1))

        self.stem = nn.Sequential(*layers)
        self.norm = nn.LayerNorm(hidden_dim)
        self.pos_embed = nn.Parameter(_build_2d_sincos_pos_embed(self.grid_h, self.grid_w, hidden_dim))

    def forward(self, imgs: torch.Tensor) -> torch.Tensor:
        if imgs.shape[-2:] != (self.image_size, self.image_size):
            raise ValueError(
                f"Expected image spatial dims ({self.image_size}, {self.image_size}), "
                f"got {tuple(imgs.shape[-2:])}."
            )
        # [N, C, H, W] -> [N, D, backbone_grid_h, backbone_grid_w] -> [N, n_patches, D]
        x = self.stem(imgs).flatten(2).transpose(1, 2)
        x = _pool_patch_tokens(x, self.backbone_grid_h, self.backbone_grid_w, self.grid_h, self.grid_w)
        return self.norm(x) + self.pos_embed.to(dtype=x.dtype)


def _load_timm_vit_backbone(
    model_name: str,
    image_size: int,
    patch_size: int = 16,
    in_channels: int = 3,
    pretrained: bool = True,
    drop_path_rate: float = 0.0,
) -> nn.Module:
    """Loads a timm ViT backbone with HF_HUB_OFFLINE fallback when pretrained weights are cached."""
    if patch_size != 16:
        raise ValueError(f"Pretrained ViT requires patch_size == 16, got {patch_size}.")
    if in_channels != 3:
        raise ValueError(f"Pretrained ViT requires in_channels == 3, got {in_channels}.")
    if image_size % patch_size != 0:
        raise ValueError(
            f"image_size ({image_size}) must be divisible by patch_size ({patch_size})."
        )

    import timm

    create_kwargs = dict(
        pretrained=pretrained,
        num_classes=0,
        global_pool="",
        img_size=image_size,
        dynamic_img_size=True,
        drop_path_rate=drop_path_rate,
    )
    try:
        return timm.create_model(model_name, **create_kwargs)
    except Exception as exc:
        if not pretrained:
            raise
        prev_offline = os.environ.get("HF_HUB_OFFLINE")
        os.environ["HF_HUB_OFFLINE"] = "1"
        try:
            return timm.create_model(model_name, **create_kwargs)
        except Exception:
            raise exc
        finally:
            if prev_offline is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_offline


class PretrainedViTPatchEmbed(nn.Module):
    """
    Pretrained pure-attention ViT patch encoder (e.g., RETFound_MAE or ViT-Small)
    without any convolutional feature-extraction stages. Outputs projected patch
    tokens plus layer-by-layer ViT self-attention extraction for end-to-end interpretability.
    """

    def __init__(
        self,
        image_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        hidden_dim: int = 512,
        model_name: str = "hf-hub:bitfount/RETFound_MAE",
        pretrained: bool = True,
        freeze_backbone: bool = False,
        grad_checkpointing: bool = False,
        drop_path_rate: float = 0.0,
        graph_grid_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.backbone_grid_h, self.backbone_grid_w, self.grid_h, self.grid_w, self.graph_grid_size = (
            _resolve_graph_grid(image_size, patch_size, graph_grid_size)
        )
        self.backbone = _load_timm_vit_backbone(
            model_name=model_name,
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            pretrained=pretrained,
            drop_path_rate=drop_path_rate,
        )
        self.image_size = image_size
        self.patch_size = patch_size
        self.n_patches = self.grid_h * self.grid_w
        self.freeze_backbone = freeze_backbone

        if grad_checkpointing and hasattr(self.backbone, "set_grad_checkpointing"):
            self.backbone.set_grad_checkpointing(True)

        if self.freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
            self.backbone.eval()

        self.proj = nn.Linear(self.backbone.embed_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def train(self, mode: bool = True) -> "PretrainedViTPatchEmbed":
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def forward(self, imgs: torch.Tensor) -> torch.Tensor:
        if imgs.shape[-2:] != (self.image_size, self.image_size):
            raise ValueError(
                f"Expected image spatial dims ({self.image_size}, {self.image_size}), "
                f"got {tuple(imgs.shape[-2:])}."
            )
        if self.freeze_backbone:
            with torch.no_grad():
                feats = self.backbone.forward_features(imgs)
        else:
            feats = self.backbone.forward_features(imgs)
        patch_tokens = feats[:, self.backbone.num_prefix_tokens :, :]
        patch_tokens = _pool_patch_tokens(
            patch_tokens,
            self.backbone_grid_h,
            self.backbone_grid_w,
            self.grid_h,
            self.grid_w,
        )
        return self.norm(self.proj(patch_tokens))

    def forward_with_attention(self, imgs: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        vit_attns: List[torch.Tensor] = []
        handles = []
        prev_fused = []
        for block in self.backbone.blocks:
            prev_fused.append(getattr(block.attn, "fused_attn", False))
            if hasattr(block.attn, "fused_attn"):
                block.attn.fused_attn = False
            handles.append(
                block.attn.attn_drop.register_forward_pre_hook(
                    lambda _mod, inputs: vit_attns.append(inputs[0])
                )
            )
        try:
            patch_out = self.forward(imgs)
        finally:
            for h in handles:
                h.remove()
            for block, prev in zip(self.backbone.blocks, prev_fused):
                if hasattr(block.attn, "fused_attn"):
                    block.attn.fused_attn = prev
        return patch_out, vit_attns


RETFoundPatchEmbed = PretrainedViTPatchEmbed


class DenseGraphAttention(nn.Module):
    """
    Dense Multi-Head Self-Attention over the entire fully-connected multimodal graph
    using PyTorch scaled_dot_product_attention (SDPA).

    Every active node (image patches, demographic variables, and condition labels)
    attends to every other node directly, without intermediate patient/image hubs.
    Learnable per-head edge-type biases parameterize heterogeneous interactions, while
    diagonal block priors incorporate 2D Gaussian spatial decay (patches) and empirical
    Pearson correlations (demographics and labels).
    """

    def __init__(
        self,
        hidden_dim: int,
        heads: int = 2,
        dropout: float = 0.1,
        num_node_types: int = 3,
        use_image_features: bool = True,
        use_context: bool = True,
        ffn_mult: int = 2,
        label_only: bool = False,
        use_edge_type_bias: bool = True,
        use_gaussian_bias: bool = True,
        use_demo_corr: bool = True,
        use_label_corr: bool = True,
        prior_init_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.head_dim = hidden_dim // heads if hidden_dim % heads == 0 else hidden_dim
        self.inner_dim = self.head_dim * heads
        self.dropout = dropout
        self.num_node_types = num_node_types
        self.label_only = label_only
        self.use_edge_type_bias = use_edge_type_bias
        self.use_gaussian_bias = bool(use_gaussian_bias and use_image_features and not label_only)
        self.use_demo_corr = bool(use_demo_corr and use_context and not label_only)
        self.use_label_corr = bool(use_label_corr)
        self.dropout = dropout

        self.q_proj = nn.Linear(hidden_dim, self.inner_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, self.inner_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, self.inner_dim, bias=False)
        self.out_proj = nn.Linear(self.inner_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

        if ffn_mult > 0:
            ffn_dim = hidden_dim * ffn_mult
            self.ffn: Optional[nn.Module] = nn.Sequential(
                nn.Linear(hidden_dim, ffn_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(ffn_dim, hidden_dim),
                nn.Dropout(dropout),
            )
        else:
            self.ffn = None

        # Pairwise heterogeneous edge-type bias:
        # [heads, dst_type, src_type] for full self-attention, or [heads, 1, src_type] when label_only=True
        if self.use_edge_type_bias:
            dst_types = 1 if self.label_only else num_node_types
            self.edge_type_bias: Optional[nn.Parameter] = nn.Parameter(
                torch.zeros(heads, dst_types, num_node_types)
            )
        else:
            self.register_parameter("edge_type_bias", None)

        # Per-head scaling for continuous structural edge priors (disabled components have no Parameter)
        self.patch_bias_scale: Optional[nn.Parameter] = (
            nn.Parameter(torch.full((1, heads, 1, 1), float(prior_init_scale))) if self.use_gaussian_bias else None
        )
        self.demo_bias_scale: Optional[nn.Parameter] = (
            nn.Parameter(torch.full((1, heads, 1, 1), float(prior_init_scale))) if self.use_demo_corr else None
        )
        self.label_bias_scale: Optional[nn.Parameter] = (
            nn.Parameter(torch.full((1, heads, 1, 1), float(prior_init_scale))) if self.use_label_corr else None
        )

    def forward(
        self,
        x: torch.Tensor,
        node_types: torch.Tensor,
        n_patches_total: int,
        n_demo: int,
        n_labels: int,
        patch_gaussian_bias: Optional[torch.Tensor] = None,
        demo_corr_matrix: Optional[torch.Tensor] = None,
        label_corr_matrix: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        x: [B, N, D]
        node_types: [N] long tensor of node type indices in [0, num_node_types - 1]
        key_padding_mask: optional [B, N] bool tensor (True = valid, False = padded)
        If label_only=True, only the trailing `n_labels` label tokens act as queries and are returned [B, n_labels, D].
        """
        b, n, _ = x.shape

        x_q = x[:, -n_labels:, :] if self.label_only else x
        q_len = n_labels if self.label_only else n

        q = self.q_proj(x_q).view(b, q_len, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, n, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, n, self.heads, self.head_dim).transpose(1, 2)

        # Pairwise node-type attention bias: [1, heads, q_len, N] (via broadcast when label_only)
        type_bias: Optional[torch.Tensor] = None
        if self.edge_type_bias is not None:
            if self.label_only:
                type_bias = self.edge_type_bias[:, :, node_types].unsqueeze(0).to(dtype=q.dtype)
            else:
                type_bias = self.edge_type_bias[:, node_types][:, :, node_types].unsqueeze(0).to(dtype=q.dtype)

        # Disjoint diagonal edge-prior blocks constructed without overlapping writes
        has_patch_prior = (
            (not self.label_only)
            and n_patches_total > 0
            and patch_gaussian_bias is not None
            and self.patch_bias_scale is not None
        )
        demo_start = n_patches_total
        demo_end = demo_start + n_demo
        has_demo_prior = (
            (not self.label_only)
            and n_demo > 0
            and demo_corr_matrix is not None
            and self.demo_bias_scale is not None
        )
        has_label_prior = n_labels > 0 and label_corr_matrix is not None and self.label_bias_scale is not None

        edge_prior: Optional[torch.Tensor] = None
        if has_patch_prior or has_demo_prior or has_label_prior:
            edge_prior = torch.zeros((1, self.heads, q_len, n), device=x.device, dtype=q.dtype)
            if has_patch_prior:
                edge_prior[:, :, :n_patches_total, :n_patches_total] = (
                    self.patch_bias_scale * patch_gaussian_bias
                ).to(dtype=q.dtype)
            if has_demo_prior:
                edge_prior[:, :, demo_start:demo_end, demo_start:demo_end] = (
                    self.demo_bias_scale * demo_corr_matrix
                ).to(dtype=q.dtype)
            if has_label_prior:
                if self.label_only:
                    edge_prior[:, :, :, demo_end:] = (
                        self.label_bias_scale * label_corr_matrix
                    ).to(dtype=q.dtype)
                else:
                    edge_prior[:, :, demo_end:, demo_end:] = (
                        self.label_bias_scale * label_corr_matrix
                    ).to(dtype=q.dtype)

        if type_bias is not None and edge_prior is not None:
            attn_mask: Optional[torch.Tensor] = type_bias + edge_prior
        elif type_bias is not None:
            attn_mask = type_bias.expand(-1, -1, q_len, -1)
        elif edge_prior is not None:
            attn_mask = edge_prior
        else:
            attn_mask = None

        if key_padding_mask is not None:
            if attn_mask is None:
                attn_mask = torch.zeros((b, 1, q_len, n), device=x.device, dtype=q.dtype)
            else:
                attn_mask = attn_mask.expand(b, -1, q_len, n)
            attn_mask = attn_mask.masked_fill(~key_padding_mask[:, None, None, :], float("-inf"))

        drop_p = self.dropout if self.training else 0.0
        attn_weights: Optional[torch.Tensor] = None
        if return_attention:
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            if attn_mask is not None:
                scores = scores + attn_mask
            attn_weights = torch.softmax(scores, dim=-1)
            attn_probs = F.dropout(attn_weights, p=drop_p, training=self.training) if drop_p > 0.0 else attn_weights
            attn_out = torch.matmul(attn_probs, v)
        else:
            attn_mask_arg = attn_mask.contiguous() if attn_mask is not None else None
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask_arg, dropout_p=drop_p
            )

        attn_out = attn_out.transpose(1, 2).reshape(b, q_len, self.inner_dim)
        attn_out = F.dropout(self.out_proj(attn_out), p=drop_p, training=self.training)
        x_out = self.norm1(x_q + attn_out)

        if self.ffn is not None:
            x_out = self.norm2(x_out + self.ffn(x_out))

        if (not self.label_only) and key_padding_mask is not None:
            x_out = x_out * key_padding_mask.unsqueeze(-1).to(dtype=x_out.dtype)

        if return_attention:
            assert attn_weights is not None
            return x_out, attn_weights
        return x_out


def build_patch_embed(
    image_encoder: str,
    image_size: int,
    patch_size: int,
    in_channels: int,
    hidden_dim: int,
    pretrained_encoder: bool = True,
    freeze_image_backbone: bool = False,
    grad_checkpointing: bool = False,
    drop_path_rate: float = 0.0,
    retfound_model_name: str = "hf-hub:bitfount/RETFound_MAE",
    vit_small_model_name: str = "vit_small_patch16_384.augreg_in21k_ft_in1k",
    graph_grid_size: Optional[int] = None,
) -> nn.Module:
    """Factory for image patch tokenizers shared between SDPA and baseline models."""
    if image_encoder == "conv_stem":
        return ConvStemPatchEmbed(
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            hidden_dim=hidden_dim,
            graph_grid_size=graph_grid_size,
        )
    if image_encoder == "vit_patchify":
        return ViTPatchEmbed(
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            hidden_dim=hidden_dim,
            graph_grid_size=graph_grid_size,
        )
    if image_encoder == "retfound_mae":
        return PretrainedViTPatchEmbed(
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            hidden_dim=hidden_dim,
            model_name=retfound_model_name,
            pretrained=pretrained_encoder,
            freeze_backbone=freeze_image_backbone,
            grad_checkpointing=grad_checkpointing,
            drop_path_rate=drop_path_rate,
            graph_grid_size=graph_grid_size,
        )
    if image_encoder == "vit_small_patch16":
        return PretrainedViTPatchEmbed(
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            hidden_dim=hidden_dim,
            model_name=vit_small_model_name,
            pretrained=pretrained_encoder,
            freeze_backbone=freeze_image_backbone,
            grad_checkpointing=grad_checkpointing,
            drop_path_rate=drop_path_rate,
            graph_grid_size=graph_grid_size,
        )
    raise ValueError(
        "image_encoder must be 'conv_stem', 'vit_patchify', 'retfound_mae', or 'vit_small_patch16'"
    )


class _BaseMultimodalEncoder(nn.Module):
    """Shared image-patch and tabular clinical feature encoders for multimodal models."""

    def _init_multimodal_encoders(
        self,
        num_labels: int,
        demographic_specs: Sequence[DemographicSpec],
        hidden_dim: int,
        dropout: float,
        initial_biases: Optional[Sequence[float]],
        use_context: bool,
        use_image_features: bool,
        image_size: int,
        patch_size: int,
        in_channels: int,
        image_encoder: str,
        pretrained_encoder: bool,
        freeze_image_backbone: bool,
        grad_checkpointing: bool,
        drop_path_rate: float,
        retfound_model_name: str,
        vit_small_model_name: str,
        build_patch_encoder: bool = True,
        graph_grid_size: Optional[int] = None,
    ) -> None:
        self.use_context = use_context
        self.use_image_features = use_image_features
        self.image_encoder = image_encoder
        self.num_labels = num_labels
        self.hidden_dim = hidden_dim
        self.demographic_specs = list(demographic_specs)
        self.dropout = dropout
        self.has_context = bool(use_context and len(self.demographic_specs) > 0)

        if not self.use_image_features and not self.has_context:
            raise ValueError(
                "At least one active input modality (use_image_features or use_context with specs) is required."
            )

        self.image_size = image_size
        self.patch_size = patch_size
        if self.use_image_features:
            (
                self.backbone_grid_h,
                self.backbone_grid_w,
                self.grid_h,
                self.grid_w,
                self.graph_grid_size,
            ) = _resolve_graph_grid(image_size, patch_size, graph_grid_size)
        else:
            self.backbone_grid_h = image_size // patch_size
            self.backbone_grid_w = image_size // patch_size
            self.grid_h = self.backbone_grid_h
            self.grid_w = self.backbone_grid_w
            self.graph_grid_size = None
        self.n_patches = self.grid_h * self.grid_w

        if self.use_image_features and build_patch_encoder:
            self.patch_embed: Optional[nn.Module] = build_patch_embed(
                image_encoder=image_encoder,
                image_size=image_size,
                patch_size=patch_size,
                in_channels=in_channels,
                hidden_dim=hidden_dim,
                pretrained_encoder=pretrained_encoder,
                freeze_image_backbone=freeze_image_backbone,
                grad_checkpointing=grad_checkpointing,
                drop_path_rate=drop_path_rate,
                retfound_model_name=retfound_model_name,
                vit_small_model_name=vit_small_model_name,
                graph_grid_size=self.graph_grid_size,
            )
        else:
            self.patch_embed = None

        self.cat_field_to_table: Dict[int, int] = {}
        if self.has_context:
            self.demo_field_embed = nn.Embedding(len(self.demographic_specs), hidden_dim)
            self.demo_kind_embed = nn.Embedding(2, hidden_dim)
            self.demo_numeric = nn.Sequential(
                nn.Linear(2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.demo_cat_tables = nn.ModuleList()
            cat_count = 0
            for field_idx, spec in enumerate(self.demographic_specs):
                if spec.kind == "categorical":
                    size = len(spec.vocab or {"__UNK__": 0})
                    self.demo_cat_tables.append(nn.Embedding(size, hidden_dim))
                    self.cat_field_to_table[field_idx] = cat_count
                    cat_count += 1
        else:
            self.demo_field_embed = None
            self.demo_kind_embed = None
            self.demo_numeric = None
            self.demo_cat_tables = None

        if initial_biases is not None:
            bias_tensor = torch.tensor(initial_biases, dtype=torch.float32)
        else:
            bias_tensor = torch.zeros(num_labels, dtype=torch.float32)
        self.output_bias = nn.Parameter(bias_tensor)

    def _encode_demographic_tokens(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        field_idx = batch["demo_field_idx"].long()  # [B, N_d]
        kind = batch["demo_kind"].long()  # [B, N_d]
        num_value = batch["demo_num_value"].float()  # [B, N_d, 1]
        cat_value = batch["demo_cat_value"].long()  # [B, N_d]
        missing = batch["demo_missing"].float()  # [B, N_d, 1]

        base = self.demo_field_embed(field_idx) + self.demo_kind_embed(kind)
        value_embs = []
        for i, spec in enumerate(self.demographic_specs):
            if spec.kind == "numeric":
                num_in = torch.cat([num_value[:, i, :], missing[:, i, :]], dim=-1)
                value_embs.append(self.demo_numeric(num_in))
            else:
                value_embs.append(self.demo_cat_tables[self.cat_field_to_table[i]](cat_value[:, i]))
        return base + torch.stack(value_embs, dim=1)

    def _encode_patch_tokens(
        self,
        raw_images: torch.Tensor,
        image_mask: Optional[torch.Tensor] = None,
        token_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if raw_images.dim() == 4:
            raw_images = raw_images.unsqueeze(1)
        b, m, c, h, w = raw_images.shape

        if image_mask is not None and not image_mask.all():
            valid_imgs = raw_images[image_mask]
            encoded_valid = self.patch_embed(valid_imgs)
            if token_bias is not None:
                encoded_valid = encoded_valid + token_bias
            out = torch.zeros(
                (b, m, self.n_patches, self.hidden_dim),
                device=raw_images.device,
                dtype=encoded_valid.dtype,
            )
            out[image_mask] = encoded_valid
            return out.reshape(b, m * self.n_patches, self.hidden_dim)

        flat_imgs = raw_images.reshape(b * m, c, h, w)
        encoded = self.patch_embed(flat_imgs)
        if token_bias is not None:
            encoded = encoded + token_bias
        return encoded.view(b, m * self.n_patches, self.hidden_dim)


class PatientGraphModel(_BaseMultimodalEncoder):
    """
    Fully-connected multimodal attention model simulating the entire heterogeneous
    graph (patches, demographics, and label prototypes) via dense SDPA without
    intermediate patient or image hub nodes.
    """

    def __init__(
        self,
        num_labels: int,
        demographic_specs: Sequence[DemographicSpec],
        hidden_dim: int = 128,
        num_layers: int = 3,
        dropout: float = 0.1,
        heads: int = 2,
        initial_biases: Optional[Sequence[float]] = None,
        use_context: bool = True,
        use_image_features: bool = True,
        image_size: int = 512,
        patch_size: int = 32,
        in_channels: int = 3,
        image_encoder: str = "conv_stem",
        demo_corr_matrix: Optional[torch.Tensor] = None,
        label_corr_matrix: Optional[torch.Tensor] = None,
        ffn_mult: int = 2,
        pretrained_encoder: bool = True,
        freeze_image_backbone: bool = False,
        grad_checkpointing: bool = False,
        drop_path_rate: float = 0.0,
        retfound_model_name: str = "hf-hub:bitfount/RETFound_MAE",
        vit_small_model_name: str = "vit_small_patch16_384.augreg_in21k_ft_in1k",
        label_only_final: bool = True,
        use_edge_type_bias: bool = True,
        use_gaussian_bias: bool = True,
        use_demo_corr: bool = True,
        use_label_corr: bool = True,
        graph_grid_size: Optional[int] = None,
        prior_init_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self._init_multimodal_encoders(
            num_labels=num_labels,
            demographic_specs=demographic_specs,
            hidden_dim=hidden_dim,
            dropout=dropout,
            initial_biases=initial_biases,
            use_context=use_context,
            use_image_features=use_image_features,
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            image_encoder=image_encoder,
            pretrained_encoder=pretrained_encoder,
            freeze_image_backbone=freeze_image_backbone,
            grad_checkpointing=grad_checkpointing,
            drop_path_rate=drop_path_rate,
            retfound_model_name=retfound_model_name,
            vit_small_model_name=vit_small_model_name,
            graph_grid_size=graph_grid_size,
        )
        self.label_only_final = label_only_final
        self.use_edge_type_bias = use_edge_type_bias
        self.use_gaussian_bias = use_gaussian_bias
        self.use_demo_corr = use_demo_corr
        self.use_label_corr = use_label_corr
        self.ffn_mult = int(ffn_mult)
        self.prior_init_scale = float(prior_init_scale)

        # Fixed ordering of active node types
        active_types = []
        if self.use_image_features:
            active_types.append("patch")
        if self.has_context:
            active_types.append("demographic")
        active_types.append("label")
        self.node_type_to_id = {name: idx for idx, name in enumerate(active_types)}

        # --- Static Edge-Prior Buffers ---
        if self.use_image_features:
            coords_y = torch.arange(self.grid_h).repeat_interleave(self.grid_w)
            coords_x = torch.arange(self.grid_w).repeat(self.grid_h)
            dist_sq = (coords_y.unsqueeze(1) - coords_y.unsqueeze(0)) ** 2 + (
                coords_x.unsqueeze(1) - coords_x.unsqueeze(0)
            ) ** 2
            sigma_sq = (self.grid_w / 2.0) ** 2
            gaussian_bias = torch.exp(-dist_sq.float() / sigma_sq).unsqueeze(0).unsqueeze(0)
            self.register_buffer("gaussian_bias", gaussian_bias)
        else:
            self.register_buffer("gaussian_bias", None)

        if self.has_context:
            n_demo = len(self.demographic_specs)
            if demo_corr_matrix is not None:
                demo_corr = torch.nan_to_num(demo_corr_matrix.detach().clone().float(), nan=0.0)
            else:
                demo_corr = torch.eye(n_demo, dtype=torch.float32)
            self.register_buffer("demo_corr_matrix", demo_corr.view(1, 1, n_demo, n_demo))
        else:
            self.register_buffer("demo_corr_matrix", None)

        if label_corr_matrix is not None:
            label_corr = torch.nan_to_num(label_corr_matrix.detach().clone().float(), nan=0.0)
        else:
            label_corr = torch.eye(num_labels, dtype=torch.float32)
        self.register_buffer("label_corr_matrix", label_corr.view(1, 1, num_labels, num_labels))

        # --- Label Prototypes & Node-Type Embeddings ---
        self.label_token = nn.Embedding(num_labels, hidden_dim)
        self.type_bias = nn.ParameterDict({
            t: nn.Parameter(torch.zeros(hidden_dim)) for t in active_types
        })

        # --- Full-Graph Dense SDPA Layers ---
        self.layers = nn.ModuleList([
            DenseGraphAttention(
                hidden_dim=hidden_dim,
                heads=heads,
                dropout=dropout,
                num_node_types=len(active_types),
                use_image_features=self.use_image_features,
                use_context=self.has_context,
                ffn_mult=ffn_mult,
                label_only=(self.label_only_final and (layer_idx == num_layers - 1)),
                use_edge_type_bias=self.use_edge_type_bias,
                use_gaussian_bias=self.use_gaussian_bias,
                use_demo_corr=self.use_demo_corr,
                use_label_corr=self.use_label_corr,
                prior_init_scale=self.prior_init_scale,
            )
            for layer_idx in range(num_layers)
        ])

        # --- Output Classification Head (Read Out Directly from Label Nodes) ---
        self.label_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1, bias=False),
        )

    def encode_demographics(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self._encode_demographic_tokens(batch) + self.type_bias["demographic"]

    def encode_patches(
        self, raw_images: torch.Tensor, image_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self._encode_patch_tokens(
            raw_images, image_mask=image_mask, token_bias=self.type_bias["patch"]
        )

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        return_attention: bool = False,
        return_vit_attention: bool = False,
        return_label_embeddings: bool = False,
        return_patch_tokens: bool = False,
    ) -> Union[torch.Tensor, Tuple[Any, ...]]:
        if "y" in batch:
            batch_size = batch["y"].shape[0]
            device = batch["y"].device
        elif "raw_images" in batch:
            batch_size = batch["raw_images"].shape[0]
            device = batch["raw_images"].device
        else:
            batch_size = batch["demo_field_idx"].shape[0]
            device = batch["demo_field_idx"].device

        node_chunks = []
        type_chunks = []
        n_patches_total = 0
        n_demo = 0
        patch_x = None
        patch_gaussian_bias = None
        image_mask = None
        vit_attentions = None

        if self.use_image_features:
            raw_images = batch["raw_images"]
            if raw_images.dim() == 4:
                raw_images = raw_images.unsqueeze(1)
            m = raw_images.shape[1]
            image_mask = batch.get("image_mask")
            if (
                return_attention
                and return_vit_attention
                and isinstance(self.patch_embed, PretrainedViTPatchEmbed)
                and m == 1
                and (image_mask is None or image_mask.all())
            ):
                patch_x, vit_attentions = self.patch_embed.forward_with_attention(raw_images[:, 0])
                patch_x = patch_x + self.type_bias["patch"]
            else:
                patch_x = self.encode_patches(raw_images, image_mask=image_mask)
            n_patches_total = patch_x.shape[1]
            node_chunks.append(patch_x)
            type_chunks.append(
                torch.full((n_patches_total,), self.node_type_to_id["patch"], dtype=torch.long, device=device)
            )
            if self.use_gaussian_bias:
                if m == 1:
                    patch_gaussian_bias = self.gaussian_bias
                else:
                    block = torch.block_diag(*([self.gaussian_bias[0, 0]] * m))
                    patch_gaussian_bias = block.unsqueeze(0).unsqueeze(0)

        if self.has_context:
            demo_x = self.encode_demographics(batch)
            n_demo = demo_x.shape[1]
            node_chunks.append(demo_x)
            type_chunks.append(
                torch.full((n_demo,), self.node_type_to_id["demographic"], dtype=torch.long, device=device)
            )

        label_idx = torch.arange(self.num_labels, dtype=torch.long, device=device)
        label_x = (self.label_token(label_idx) + self.type_bias["label"]).unsqueeze(0).expand(batch_size, -1, -1)
        node_chunks.append(label_x)
        type_chunks.append(
            torch.full((self.num_labels,), self.node_type_to_id["label"], dtype=torch.long, device=device)
        )

        x = torch.cat(node_chunks, dim=1)
        node_types = torch.cat(type_chunks, dim=0)

        key_padding_mask = None
        if self.use_image_features and image_mask is not None and not image_mask.all():
            patch_mask = image_mask.unsqueeze(-1).expand(-1, -1, self.n_patches).reshape(batch_size, n_patches_total)
            non_patch_mask = torch.ones((batch_size, n_demo + self.num_labels), dtype=torch.bool, device=device)
            key_padding_mask = torch.cat([patch_mask, non_patch_mask], dim=1)

        attentions = []
        for layer in self.layers:
            layer_out = layer(
                x=x,
                node_types=node_types,
                n_patches_total=n_patches_total,
                n_demo=n_demo,
                n_labels=self.num_labels,
                patch_gaussian_bias=patch_gaussian_bias,
                demo_corr_matrix=self.demo_corr_matrix if self.use_demo_corr else None,
                label_corr_matrix=self.label_corr_matrix if self.use_label_corr else None,
                key_padding_mask=key_padding_mask,
                return_attention=return_attention,
            )
            if return_attention:
                x, attn_w = layer_out
                attentions.append(attn_w)
            else:
                x = layer_out

        label_out = x[:, -self.num_labels:, :]
        logits = self.label_head(label_out).squeeze(-1) + self.output_bias
        if return_attention:
            info: Dict[str, Any] = {
                "attentions": attentions,
                "n_patches": n_patches_total,
                "n_demo": n_demo,
                "n_labels": self.num_labels,
            }
            if vit_attentions is not None:
                info["vit_attentions"] = vit_attentions
            if return_label_embeddings:
                info["label_embeddings"] = label_out
            if return_patch_tokens:
                info["patch_tokens"] = patch_x
            return logits, info
        if return_label_embeddings and return_patch_tokens:
            return logits, label_out, patch_x
        if return_label_embeddings:
            return logits, label_out
        if return_patch_tokens:
            return logits, patch_x
        return logits


class LateFusionModel(_BaseMultimodalEncoder):
    """
    Matched late-fusion MLP baseline sharing the exact same patch tokenizer
    (including RETFound KD compatibility) and demographic encoders as PatientGraphModel,
    without cross-token self-attention or graph priors.
    """

    def __init__(
        self,
        num_labels: int,
        demographic_specs: Sequence[DemographicSpec],
        hidden_dim: int = 128,
        num_layers: int = 3,
        dropout: float = 0.1,
        heads: int = 2,
        initial_biases: Optional[Sequence[float]] = None,
        use_context: bool = True,
        use_image_features: bool = True,
        image_size: int = 512,
        patch_size: int = 32,
        in_channels: int = 3,
        image_encoder: str = "conv_stem",
        ffn_mult: int = 2,
        pretrained_encoder: bool = True,
        freeze_image_backbone: bool = False,
        grad_checkpointing: bool = False,
        drop_path_rate: float = 0.0,
        retfound_model_name: str = "hf-hub:bitfount/RETFound_MAE",
        vit_small_model_name: str = "vit_small_patch16_384.augreg_in21k_ft_in1k",
        graph_grid_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        del heads, graph_grid_size  # Accepted for uniform signature with PatientGraphModel.
        self._init_multimodal_encoders(
            num_labels=num_labels,
            demographic_specs=demographic_specs,
            hidden_dim=hidden_dim,
            dropout=dropout,
            initial_biases=initial_biases,
            use_context=use_context,
            use_image_features=use_image_features,
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            image_encoder=image_encoder,
            pretrained_encoder=pretrained_encoder,
            freeze_image_backbone=freeze_image_backbone,
            grad_checkpointing=grad_checkpointing,
            drop_path_rate=drop_path_rate,
            retfound_model_name=retfound_model_name,
            vit_small_model_name=vit_small_model_name,
        )

        if self.has_context:
            n_demo = len(self.demographic_specs)
            self.ctx_proj: Optional[nn.Module] = nn.Sequential(
                nn.Flatten(start_dim=1),
                nn.LayerNorm(n_demo * hidden_dim),
                nn.Linear(n_demo * hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
        else:
            self.ctx_proj = None

        fused_dim = (hidden_dim if self.use_image_features else 0) + (
            hidden_dim if self.has_context else 0
        )
        self.ffn_mult = int(ffn_mult)
        mlp_width = hidden_dim * max(self.ffn_mult, 1)
        mlp_layers: List[nn.Module] = []
        cur_dim = fused_dim
        for _ in range(max(num_layers - 1, 1)):
            mlp_layers.extend([
                nn.Linear(cur_dim, mlp_width),
                nn.LayerNorm(mlp_width),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            cur_dim = mlp_width
        mlp_layers.append(nn.Linear(cur_dim, num_labels, bias=False))
        self.classifier = nn.Sequential(*mlp_layers)

    def encode_demographics(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self._encode_demographic_tokens(batch)

    def encode_patches(
        self, raw_images: torch.Tensor, image_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self._encode_patch_tokens(raw_images, image_mask=image_mask)

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        return_patch_tokens: bool = False,
        **kwargs: Any,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Optional[torch.Tensor]]]:
        del kwargs
        features: List[torch.Tensor] = []
        patch_x: Optional[torch.Tensor] = None

        if self.use_image_features:
            raw_images = batch["raw_images"]
            image_mask = batch.get("image_mask")
            patch_x = self.encode_patches(raw_images, image_mask=image_mask)
            if image_mask is not None and not image_mask.all():
                bsz = patch_x.shape[0]
                patch_mask = (
                    image_mask.unsqueeze(-1)
                    .expand(-1, -1, self.n_patches)
                    .reshape(bsz, -1, 1)
                    .to(dtype=patch_x.dtype)
                )
                img_feat = (patch_x * patch_mask).sum(dim=1) / patch_mask.sum(dim=1).clamp(min=1.0)
            else:
                img_feat = patch_x.mean(dim=1)
            features.append(img_feat)

        if self.has_context:
            demo_x = self.encode_demographics(batch)
            assert self.ctx_proj is not None
            features.append(self.ctx_proj(demo_x))

        fused = features[0] if len(features) == 1 else torch.cat(features, dim=-1)
        logits = self.classifier(fused) + self.output_bias
        if return_patch_tokens:
            return logits, patch_x
        return logits


class Query2LabelModel(_BaseMultimodalEncoder):
    """
    Matched Query2Label-style cross-attention Transformer decoder baseline sharing
    the exact same patch tokenizer (including RETFound KD compatibility) and
    demographic encoders, without pairwise edge biases or full N^2 self-attention
    across all patch/demographic tokens.
    """

    def __init__(
        self,
        num_labels: int,
        demographic_specs: Sequence[DemographicSpec],
        hidden_dim: int = 128,
        num_layers: int = 3,
        dropout: float = 0.1,
        heads: int = 2,
        initial_biases: Optional[Sequence[float]] = None,
        use_context: bool = True,
        use_image_features: bool = True,
        image_size: int = 512,
        patch_size: int = 32,
        in_channels: int = 3,
        image_encoder: str = "conv_stem",
        ffn_mult: int = 2,
        pretrained_encoder: bool = True,
        freeze_image_backbone: bool = False,
        grad_checkpointing: bool = False,
        drop_path_rate: float = 0.0,
        retfound_model_name: str = "hf-hub:bitfount/RETFound_MAE",
        vit_small_model_name: str = "vit_small_patch16_384.augreg_in21k_ft_in1k",
        graph_grid_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        if hidden_dim % heads != 0:
            raise ValueError(
                f"Query2LabelModel requires hidden_dim ({hidden_dim}) divisible by heads ({heads})."
            )
        self._init_multimodal_encoders(
            num_labels=num_labels,
            demographic_specs=demographic_specs,
            hidden_dim=hidden_dim,
            dropout=dropout,
            initial_biases=initial_biases,
            use_context=use_context,
            use_image_features=use_image_features,
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            image_encoder=image_encoder,
            pretrained_encoder=pretrained_encoder,
            freeze_image_backbone=freeze_image_backbone,
            grad_checkpointing=grad_checkpointing,
            drop_path_rate=drop_path_rate,
            retfound_model_name=retfound_model_name,
            vit_small_model_name=vit_small_model_name,
            graph_grid_size=graph_grid_size,
        )

        self.ffn_mult = int(ffn_mult)
        self.label_token = nn.Embedding(num_labels, hidden_dim)
        self.decoder_layers = nn.ModuleList([
            nn.TransformerDecoderLayer(
                d_model=hidden_dim,
                nhead=heads,
                dim_feedforward=hidden_dim * max(self.ffn_mult, 1),
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=False,
            )
            for _ in range(num_layers)
        ])
        self.label_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1, bias=False),
        )

    def encode_demographics(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self._encode_demographic_tokens(batch)

    def encode_patches(
        self, raw_images: torch.Tensor, image_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self._encode_patch_tokens(raw_images, image_mask=image_mask)

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        return_label_embeddings: bool = False,
        return_patch_tokens: bool = False,
        **kwargs: Any,
    ) -> Union[torch.Tensor, Tuple[Any, ...]]:
        del kwargs
        if "y" in batch:
            batch_size = batch["y"].shape[0]
            device = batch["y"].device
        elif "raw_images" in batch:
            batch_size = batch["raw_images"].shape[0]
            device = batch["raw_images"].device
        else:
            batch_size = batch["demo_field_idx"].shape[0]
            device = batch["demo_field_idx"].device

        memory_chunks: List[torch.Tensor] = []
        pad_mask_chunks: List[torch.Tensor] = []
        has_padding = False
        patch_x: Optional[torch.Tensor] = None

        if self.use_image_features:
            raw_images = batch["raw_images"]
            image_mask = batch.get("image_mask")
            patch_x = self.encode_patches(raw_images, image_mask=image_mask)
            memory_chunks.append(patch_x)
            if image_mask is not None and not image_mask.all():
                has_padding = True
                pad_mask_chunks.append(
                    ~image_mask.unsqueeze(-1).expand(-1, -1, self.n_patches).reshape(batch_size, -1)
                )
            else:
                pad_mask_chunks.append(
                    torch.zeros((batch_size, patch_x.shape[1]), dtype=torch.bool, device=device)
                )

        if self.has_context:
            demo_x = self.encode_demographics(batch)
            memory_chunks.append(demo_x)
            pad_mask_chunks.append(
                torch.zeros((batch_size, demo_x.shape[1]), dtype=torch.bool, device=device)
            )

        memory = memory_chunks[0] if len(memory_chunks) == 1 else torch.cat(memory_chunks, dim=1)
        mem_pad_mask = (
            (pad_mask_chunks[0] if len(pad_mask_chunks) == 1 else torch.cat(pad_mask_chunks, dim=1))
            if has_padding
            else None
        )

        label_idx = torch.arange(self.num_labels, dtype=torch.long, device=device)
        tgt = self.label_token(label_idx).unsqueeze(0).expand(batch_size, -1, -1)
        for layer in self.decoder_layers:
            tgt = layer(tgt, memory, memory_key_padding_mask=mem_pad_mask)

        logits = self.label_head(tgt).squeeze(-1) + self.output_bias
        if return_label_embeddings and return_patch_tokens:
            return logits, tgt, patch_x
        if return_label_embeddings:
            return logits, tgt
        if return_patch_tokens:
            return logits, patch_x
        return logits


class GraphAttentionBias(nn.Module):
    """
    Constructs learnable pairwise node-type biases plus disjoint diagonal continuous
    graph priors (2D Gaussian spatial patch prior, mixed-type demographic association
    prior, and label Pearson correlation prior) for multimodal SDPA layers.
    Returns None when all priors and padding masks are disabled so PyTorch can use FlashAttention.
    """

    def __init__(
        self,
        heads: int,
        num_node_types: int,
        use_image_features: bool = True,
        use_context: bool = True,
        label_only: bool = False,
        use_edge_type_bias: bool = True,
        use_gaussian_bias: bool = True,
        use_demo_corr: bool = True,
        use_label_corr: bool = True,
        init_scale: float = 0.0,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.num_node_types = num_node_types
        self.label_only = label_only
        self.use_edge_type_bias = use_edge_type_bias
        self.use_gaussian_bias = bool(use_gaussian_bias and use_image_features and not label_only)
        self.use_demo_corr = bool(use_demo_corr and use_context and not label_only)
        self.use_label_corr = bool(use_label_corr)

        if self.use_edge_type_bias:
            dst_types = 1 if self.label_only else num_node_types
            self.edge_type_bias: Optional[nn.Parameter] = nn.Parameter(
                torch.zeros(heads, dst_types, num_node_types)
            )
        else:
            self.register_parameter("edge_type_bias", None)

        self.patch_bias_scale: Optional[nn.Parameter] = (
            nn.Parameter(torch.full((1, heads, 1, 1), float(init_scale)))
            if self.use_gaussian_bias
            else None
        )
        self.demo_bias_scale: Optional[nn.Parameter] = (
            nn.Parameter(torch.full((1, heads, 1, 1), float(init_scale)))
            if self.use_demo_corr
            else None
        )
        self.label_bias_scale: Optional[nn.Parameter] = (
            nn.Parameter(torch.full((1, heads, 1, 1), float(init_scale)))
            if self.use_label_corr
            else None
        )

    def forward(
        self,
        node_types: torch.Tensor,
        n_patches_total: int,
        n_demo: int,
        n_labels: int,
        dtype: torch.dtype,
        device: torch.device,
        batch_size: int,
        patch_gaussian_bias: Optional[torch.Tensor] = None,
        demo_corr_matrix: Optional[torch.Tensor] = None,
        label_corr_matrix: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        n = int(node_types.shape[0])
        q_len = n_labels if self.label_only else n

        type_bias: Optional[torch.Tensor] = None
        if self.edge_type_bias is not None:
            if self.label_only:
                type_bias = self.edge_type_bias[:, :, node_types].unsqueeze(0).to(dtype=dtype)
            else:
                type_bias = self.edge_type_bias[:, node_types][:, :, node_types].unsqueeze(0).to(dtype=dtype)

        has_patch_prior = (
            (not self.label_only)
            and n_patches_total > 0
            and patch_gaussian_bias is not None
            and self.patch_bias_scale is not None
        )
        demo_start = n_patches_total
        demo_end = demo_start + n_demo
        has_demo_prior = (
            (not self.label_only)
            and n_demo > 0
            and demo_corr_matrix is not None
            and self.demo_bias_scale is not None
        )
        has_label_prior = n_labels > 0 and label_corr_matrix is not None and self.label_bias_scale is not None

        edge_prior: Optional[torch.Tensor] = None
        if has_patch_prior or has_demo_prior or has_label_prior:
            edge_prior = torch.zeros((1, self.heads, q_len, n), device=device, dtype=dtype)
            if has_patch_prior:
                edge_prior[:, :, :n_patches_total, :n_patches_total] = (
                    self.patch_bias_scale * patch_gaussian_bias
                ).to(dtype=dtype)
            if has_demo_prior:
                edge_prior[:, :, demo_start:demo_end, demo_start:demo_end] = (
                    self.demo_bias_scale * demo_corr_matrix
                ).to(dtype=dtype)
            if has_label_prior:
                if self.label_only:
                    edge_prior[:, :, :, demo_end:] = (
                        self.label_bias_scale * label_corr_matrix
                    ).to(dtype=dtype)
                else:
                    edge_prior[:, :, demo_end:, demo_end:] = (
                        self.label_bias_scale * label_corr_matrix
                    ).to(dtype=dtype)

        if type_bias is not None and edge_prior is not None:
            attn_mask: Optional[torch.Tensor] = type_bias + edge_prior
        elif type_bias is not None:
            attn_mask = type_bias.expand(-1, -1, q_len, -1)
        elif edge_prior is not None:
            attn_mask = edge_prior
        else:
            attn_mask = None

        if key_padding_mask is not None:
            if attn_mask is None:
                attn_mask = torch.zeros((batch_size, 1, q_len, n), device=device, dtype=dtype)
            else:
                attn_mask = attn_mask.expand(batch_size, -1, q_len, n)
            attn_mask = attn_mask.masked_fill(~key_padding_mask[:, None, None, :], float("-inf"))

        return attn_mask.contiguous() if attn_mask is not None else None


class UnifiedMultimodalGraphTransformer(_BaseMultimodalEncoder):
    """
    Unified L-layer Multimodal Graph Transformer built directly on top of a pretrained
    ViT backbone (e.g., 12-layer ViT-Small or 24-layer RETFound_MAE). Image patches,
    clinical covariate tokens, and label prototype queries attend jointly at every layer
    with zero-initialized structural graph priors and optional label-only final-layer queries.
    """

    def __init__(
        self,
        num_labels: int,
        demographic_specs: Sequence[DemographicSpec],
        hidden_dim: int = 384,
        num_layers: int = 12,
        dropout: float = 0.1,
        heads: int = 6,
        initial_biases: Optional[Sequence[float]] = None,
        use_context: bool = True,
        use_image_features: bool = True,
        image_size: int = 512,
        patch_size: int = 16,
        in_channels: int = 3,
        image_encoder: str = "vit_small_patch16",
        demo_corr_matrix: Optional[torch.Tensor] = None,
        label_corr_matrix: Optional[torch.Tensor] = None,
        ffn_mult: int = 2,
        pretrained_encoder: bool = True,
        freeze_image_backbone: bool = False,
        grad_checkpointing: bool = False,
        drop_path_rate: float = 0.0,
        retfound_model_name: str = "hf-hub:bitfount/RETFound_MAE",
        vit_small_model_name: str = "vit_small_patch16_384.augreg_in21k_ft_in1k",
        label_only_final: bool = True,
        use_edge_type_bias: bool = True,
        use_gaussian_bias: bool = True,
        use_demo_corr: bool = True,
        use_label_corr: bool = True,
        fusion_start_layer: int = 0,
        graph_grid_size: Optional[int] = None,
        prior_init_scale: float = 0.0,
    ) -> None:
        super().__init__()
        del hidden_dim, num_layers, heads, ffn_mult  # Determined by pretrained ViT backbone.
        if not use_image_features:
            raise ValueError("UnifiedMultimodalGraphTransformer requires use_image_features=True.")
        if image_encoder not in ("vit_small_patch16", "retfound_mae"):
            raise ValueError(
                "UnifiedMultimodalGraphTransformer requires image_encoder in ('vit_small_patch16', 'retfound_mae')."
            )
        if graph_grid_size is not None and int(graph_grid_size) != (image_size // patch_size):
            raise ValueError(
                f"UnifiedMultimodalGraphTransformer does not support post-ViT graph_grid_size pooling "
                f"(got {graph_grid_size}, expected {image_size // patch_size} or None)."
            )

        model_name = retfound_model_name if image_encoder == "retfound_mae" else vit_small_model_name
        self.backbone = _load_timm_vit_backbone(
            model_name=model_name,
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            pretrained=pretrained_encoder,
            drop_path_rate=drop_path_rate,
        )

        embed_dim = int(self.backbone.embed_dim)
        self.num_heads = int(self.backbone.blocks[0].attn.num_heads)
        self.depth = len(self.backbone.blocks)
        self.fusion_start_layer = int(fusion_start_layer)
        if self.fusion_start_layer < 0 or self.fusion_start_layer >= self.depth:
            raise ValueError(
                f"fusion_start_layer ({self.fusion_start_layer}) must be in [0, {self.depth - 1}]."
            )
        self.grad_checkpointing = bool(grad_checkpointing)
        self.freeze_backbone = bool(freeze_image_backbone)
        self.patch_token_dim = embed_dim
        self.label_only_final = bool(label_only_final)
        self.use_edge_type_bias = bool(use_edge_type_bias)
        self.use_gaussian_bias = bool(use_gaussian_bias)
        self.use_demo_corr = bool(use_demo_corr)
        self.use_label_corr = bool(use_label_corr)
        self.prior_init_scale = float(prior_init_scale)

        # Warm-start label tokens from pretrained CLS token (+ its pos_embed) and strip prefix tokens
        # so the backbone carries zero unused parameters and exact spatial patch positional embeddings.
        cls_init: Optional[torch.Tensor] = None
        if getattr(self.backbone, "cls_token", None) is not None:
            cls_vec = self.backbone.cls_token.detach().clone()
            if (
                getattr(self.backbone, "pos_embed", None) is not None
                and not getattr(self.backbone, "no_embed_class", False)
            ):
                cls_vec = cls_vec + self.backbone.pos_embed[:, :1, :].detach().clone()
            cls_init = cls_vec.reshape(1, embed_dim)
            self.backbone.cls_token = None

        if getattr(self.backbone, "pos_embed", None) is not None and int(getattr(self.backbone, "num_prefix_tokens", 0)) > 0:
            n_prefix = int(self.backbone.num_prefix_tokens)
            self.backbone.pos_embed = nn.Parameter(
                self.backbone.pos_embed[:, n_prefix:, :].detach().clone()
            )
            self.backbone.num_prefix_tokens = 0
            if hasattr(self.backbone, "has_class_token"):
                self.backbone.has_class_token = False

        if self.freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
            self.backbone.eval()

        # Initialize shared demographic encoders + output_bias at backbone embed_dim (no extra patch_embed).
        self._init_multimodal_encoders(
            num_labels=num_labels,
            demographic_specs=demographic_specs,
            hidden_dim=embed_dim,
            dropout=dropout,
            initial_biases=initial_biases,
            use_context=use_context,
            use_image_features=True,
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            image_encoder=image_encoder,
            pretrained_encoder=pretrained_encoder,
            freeze_image_backbone=freeze_image_backbone,
            grad_checkpointing=grad_checkpointing,
            drop_path_rate=drop_path_rate,
            retfound_model_name=retfound_model_name,
            vit_small_model_name=vit_small_model_name,
            build_patch_encoder=False,
        )

        # Match ViT embedding scale for newly introduced label & demographic tokens.
        self.label_token = nn.Embedding(num_labels, embed_dim)
        with torch.no_grad():
            if cls_init is not None:
                self.label_token.weight.copy_(
                    cls_init.expand(num_labels, -1) + 0.02 * torch.randn(num_labels, embed_dim)
                )
            else:
                nn.init.trunc_normal_(self.label_token.weight, std=0.02)

        if self.has_context:
            nn.init.trunc_normal_(self.demo_field_embed.weight, std=0.02)
            nn.init.trunc_normal_(self.demo_kind_embed.weight, std=0.02)
            for tbl in self.demo_cat_tables:
                nn.init.trunc_normal_(tbl.weight, std=0.02)

        active_types = ["patch"]
        if self.has_context:
            active_types.append("demographic")
        active_types.append("label")
        self.node_type_to_id = {name: idx for idx, name in enumerate(active_types)}
        self.type_bias = nn.ParameterDict({
            t: nn.Parameter(torch.zeros(embed_dim)) for t in active_types
        })

        # --- Static Edge-Prior Buffers ---
        coords_y = torch.arange(self.grid_h).repeat_interleave(self.grid_w)
        coords_x = torch.arange(self.grid_w).repeat(self.grid_h)
        dist_sq = (coords_y.unsqueeze(1) - coords_y.unsqueeze(0)) ** 2 + (
            coords_x.unsqueeze(1) - coords_x.unsqueeze(0)
        ) ** 2
        sigma_sq = (self.grid_w / 2.0) ** 2
        gaussian_bias = torch.exp(-dist_sq.float() / sigma_sq).unsqueeze(0).unsqueeze(0)
        self.register_buffer("gaussian_bias", gaussian_bias)

        if self.has_context:
            n_demo = len(self.demographic_specs)
            if demo_corr_matrix is not None:
                demo_corr = torch.nan_to_num(demo_corr_matrix.detach().clone().float(), nan=0.0)
            else:
                demo_corr = torch.eye(n_demo, dtype=torch.float32)
            self.register_buffer("demo_corr_matrix", demo_corr.view(1, 1, n_demo, n_demo))
        else:
            self.register_buffer("demo_corr_matrix", None)

        if label_corr_matrix is not None:
            label_corr = torch.nan_to_num(label_corr_matrix.detach().clone().float(), nan=0.0)
        else:
            label_corr = torch.eye(num_labels, dtype=torch.float32)
        self.register_buffer("label_corr_matrix", label_corr.view(1, 1, num_labels, num_labels))

        # Per-layer zero-initialized structural graph biases (only for multimodal layers >= fusion_start_layer).
        self.graph_biases = nn.ModuleList([
            GraphAttentionBias(
                heads=self.num_heads,
                num_node_types=len(active_types),
                use_image_features=True,
                use_context=self.has_context,
                label_only=(self.label_only_final and (layer_idx == self.depth - 1)),
                use_edge_type_bias=self.use_edge_type_bias,
                use_gaussian_bias=self.use_gaussian_bias,
                use_demo_corr=self.use_demo_corr,
                use_label_corr=self.use_label_corr,
                init_scale=self.prior_init_scale,
            )
            for layer_idx in range(self.fusion_start_layer, self.depth)
        ])

        self.label_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, 1, bias=False),
        )

    def train(self, mode: bool = True) -> "UnifiedMultimodalGraphTransformer":
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def encode_demographics(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self._encode_demographic_tokens(batch) + self.type_bias["demographic"]

    def _embed_single_images(self, imgs: torch.Tensor, add_type_bias: bool = True) -> torch.Tensor:
        if imgs.shape[-2:] != (self.image_size, self.image_size):
            raise ValueError(
                f"Expected image spatial dims ({self.image_size}, {self.image_size}), "
                f"got {tuple(imgs.shape[-2:])}."
            )
        x = self.backbone.patch_embed(imgs)
        x = self.backbone._pos_embed(x)
        x = self.backbone.patch_drop(x)
        x = self.backbone.norm_pre(x)
        return (x + self.type_bias["patch"]) if add_type_bias else x

    def encode_patches(
        self,
        raw_images: torch.Tensor,
        image_mask: Optional[torch.Tensor] = None,
        add_type_bias: bool = True,
    ) -> torch.Tensor:
        if raw_images.dim() == 4:
            raw_images = raw_images.unsqueeze(1)
        b, m, c, h, w = raw_images.shape

        if image_mask is not None and not image_mask.all():
            valid_imgs = raw_images[image_mask]
            encoded_valid = self._embed_single_images(valid_imgs, add_type_bias=add_type_bias)
            out = torch.zeros(
                (b, m, self.n_patches, self.hidden_dim),
                device=raw_images.device,
                dtype=encoded_valid.dtype,
            )
            out[image_mask] = encoded_valid
            return out.reshape(b, m * self.n_patches, self.hidden_dim)

        flat_imgs = raw_images.reshape(b * m, c, h, w)
        encoded = self._embed_single_images(flat_imgs, add_type_bias=add_type_bias)
        return encoded.view(b, m * self.n_patches, self.hidden_dim)

    def _forward_vit_block(
        self,
        block: nn.Module,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        label_only: bool = False,
        n_labels: int = 0,
        return_attention: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if not label_only and not return_attention:
            if self.grad_checkpointing and self.training:
                from torch.utils.checkpoint import checkpoint

                return checkpoint(block, x, attn_mask, use_reentrant=False)
            return block(x, attn_mask=attn_mask)

        attn = block.attn
        b, n, _ = x.shape
        x_q = x[:, -n_labels:, :] if label_only else x
        q_len = n_labels if label_only else n

        if label_only:
            xn_q = block.norm1(x_q)
            xn_kv = block.norm1(x)
            attn_dim = attn.attn_dim
            qkv_w = attn.qkv.weight
            qkv_b = attn.qkv.bias
            q_lin = F.linear(xn_q, qkv_w[:attn_dim], qkv_b[:attn_dim] if qkv_b is not None else None)
            kv_lin = F.linear(xn_kv, qkv_w[attn_dim:], qkv_b[attn_dim:] if qkv_b is not None else None)
            q = q_lin.reshape(b, q_len, attn.num_heads, attn.head_dim).transpose(1, 2)
            kv = kv_lin.reshape(b, n, 2, attn.num_heads, attn.head_dim).permute(2, 0, 3, 1, 4)
            k, v = kv.unbind(0)
            gate = attn.gate(xn_q).sigmoid() if getattr(attn, "gate", None) is not None else None
        else:
            xn = block.norm1(x)
            qkv = attn.qkv(xn).reshape(b, n, 3, attn.num_heads, attn.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            gate = attn.gate(xn).sigmoid() if getattr(attn, "gate", None) is not None else None

        q, k = attn.q_norm(q), attn.k_norm(k)
        drop_p = attn.attn_drop.p if self.training else 0.0
        attn_weights: Optional[torch.Tensor] = None
        if return_attention:
            scores = torch.matmul(q * attn.scale, k.transpose(-2, -1))
            if attn_mask is not None:
                scores = scores + attn_mask
            attn_weights = scores.softmax(dim=-1)
            attn_probs = attn.attn_drop(attn_weights)
            attn_out = torch.matmul(attn_probs, v)
        else:
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=drop_p
            )

        attn_out = attn_out.transpose(1, 2).reshape(b, q_len, attn.attn_dim)
        attn_out = attn.norm(attn_out)
        if gate is not None:
            attn_out = attn_out * gate
        attn_out = attn.proj_drop(attn.proj(attn_out))

        x_out = x_q + block.drop_path1(block.ls1(attn_out))
        x_out = x_out + block.drop_path2(block.ls2(block.mlp(block.norm2(x_out))))

        if return_attention:
            assert attn_weights is not None
            return x_out, attn_weights
        return x_out

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        return_attention: bool = False,
        return_label_embeddings: bool = False,
        return_patch_tokens: bool = False,
        **kwargs: Any,
    ) -> Union[torch.Tensor, Tuple[Any, ...]]:
        del kwargs
        raw_images = batch["raw_images"]
        if raw_images.dim() == 4:
            raw_images = raw_images.unsqueeze(1)
        batch_size = raw_images.shape[0]
        m = raw_images.shape[1]
        device = raw_images.device
        image_mask = batch.get("image_mask")

        patch_x = self.encode_patches(
            raw_images,
            image_mask=image_mask,
            add_type_bias=(self.fusion_start_layer == 0),
        )
        n_patches_total = patch_x.shape[1]

        patch_mask: Optional[torch.Tensor] = None
        if image_mask is not None and not image_mask.all():
            patch_mask = image_mask.unsqueeze(-1).expand(-1, -1, self.n_patches).reshape(batch_size, n_patches_total)

        vision_attentions: List[torch.Tensor] = []
        if self.fusion_start_layer > 0:
            patch_pad_mask: Optional[torch.Tensor] = None
            if patch_mask is not None:
                patch_pad_mask = (
                    torch.zeros((batch_size, 1, n_patches_total, n_patches_total), dtype=patch_x.dtype, device=device)
                    .masked_fill(~patch_mask[:, None, None, :], float("-inf"))
                    .contiguous()
                )
            vis_x = patch_x
            for layer_idx in range(self.fusion_start_layer):
                vis_out = self._forward_vit_block(
                    block=self.backbone.blocks[layer_idx],
                    x=vis_x,
                    attn_mask=patch_pad_mask,
                    label_only=False,
                    return_attention=return_attention,
                )
                if return_attention:
                    vis_x, vis_attn_w = vis_out
                    vision_attentions.append(vis_attn_w)
                else:
                    vis_x = vis_out
                if patch_mask is not None:
                    vis_x = vis_x * patch_mask.unsqueeze(-1).to(dtype=vis_x.dtype)
            patch_x = vis_x + self.type_bias["patch"]
            if patch_mask is not None:
                patch_x = patch_x * patch_mask.unsqueeze(-1).to(dtype=patch_x.dtype)

        node_chunks = [patch_x]
        type_chunks = [
            torch.full((n_patches_total,), self.node_type_to_id["patch"], dtype=torch.long, device=device)
        ]

        patch_gaussian_bias: Optional[torch.Tensor] = None
        if self.use_gaussian_bias:
            if m == 1:
                patch_gaussian_bias = self.gaussian_bias
            else:
                block_g = torch.block_diag(*([self.gaussian_bias[0, 0]] * m))
                patch_gaussian_bias = block_g.unsqueeze(0).unsqueeze(0)

        n_demo = 0
        if self.has_context:
            demo_x = self.encode_demographics(batch)
            n_demo = demo_x.shape[1]
            node_chunks.append(demo_x)
            type_chunks.append(
                torch.full((n_demo,), self.node_type_to_id["demographic"], dtype=torch.long, device=device)
            )

        label_idx = torch.arange(self.num_labels, dtype=torch.long, device=device)
        label_x = (self.label_token(label_idx) + self.type_bias["label"]).unsqueeze(0).expand(batch_size, -1, -1)
        node_chunks.append(label_x)
        type_chunks.append(
            torch.full((self.num_labels,), self.node_type_to_id["label"], dtype=torch.long, device=device)
        )

        x = torch.cat(node_chunks, dim=1)
        node_types = torch.cat(type_chunks, dim=0)

        key_padding_mask: Optional[torch.Tensor] = None
        if patch_mask is not None:
            non_patch_mask = torch.ones((batch_size, n_demo + self.num_labels), dtype=torch.bool, device=device)
            key_padding_mask = torch.cat([patch_mask, non_patch_mask], dim=1)

        attentions: List[torch.Tensor] = []
        post_graph_patches: Optional[torch.Tensor] = None
        for layer_idx in range(self.fusion_start_layer, self.depth):
            block = self.backbone.blocks[layer_idx]
            bias_mod = self.graph_biases[layer_idx - self.fusion_start_layer]
            is_label_only = bool(self.label_only_final and (layer_idx == self.depth - 1))
            if is_label_only and return_patch_tokens:
                post_graph_patches = self.backbone.norm(x[:, :n_patches_total, :])

            attn_mask = bias_mod(
                node_types=node_types,
                n_patches_total=n_patches_total,
                n_demo=n_demo,
                n_labels=self.num_labels,
                dtype=x.dtype,
                device=device,
                batch_size=batch_size,
                patch_gaussian_bias=patch_gaussian_bias,
                demo_corr_matrix=self.demo_corr_matrix if self.use_demo_corr else None,
                label_corr_matrix=self.label_corr_matrix if self.use_label_corr else None,
                key_padding_mask=key_padding_mask,
            )

            layer_out = self._forward_vit_block(
                block=block,
                x=x,
                attn_mask=attn_mask,
                label_only=is_label_only,
                n_labels=self.num_labels,
                return_attention=return_attention,
            )
            if return_attention:
                x, attn_w = layer_out
                attentions.append(attn_w)
            else:
                x = layer_out

            if (not is_label_only) and key_padding_mask is not None:
                x = x * key_padding_mask.unsqueeze(-1).to(dtype=x.dtype)

        if return_patch_tokens and post_graph_patches is None:
            post_graph_patches = self.backbone.norm(x[:, :n_patches_total, :])

        label_out = self.backbone.norm(x[:, -self.num_labels:, :])
        logits = self.label_head(label_out).squeeze(-1) + self.output_bias
        if return_attention:
            info: Dict[str, Any] = {
                "attentions": attentions,
                "n_patches": n_patches_total,
                "n_demo": n_demo,
                "n_labels": self.num_labels,
            }
            if self.fusion_start_layer > 0:
                info["vision_attentions"] = vision_attentions
                info["fusion_start_layer"] = self.fusion_start_layer
            if return_label_embeddings:
                info["label_embeddings"] = label_out
            if return_patch_tokens:
                info["patch_tokens"] = post_graph_patches
            return logits, info
        if return_label_embeddings and return_patch_tokens:
            return logits, label_out, post_graph_patches
        if return_label_embeddings:
            return logits, label_out
        if return_patch_tokens:
            return logits, post_graph_patches
        return logits
