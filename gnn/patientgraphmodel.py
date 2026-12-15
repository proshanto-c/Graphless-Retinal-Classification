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
    ) -> None:
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError(
                f"image_size ({image_size}) must be divisible by patch_size ({patch_size})."
            )
        self.image_size = image_size
        self.patch_size = patch_size
        self.grid_h = image_size // patch_size
        self.grid_w = image_size // patch_size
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
        # [N, C, H, W] -> [N, D, grid_h, grid_w] -> [N, n_patches, D]
        x = self.proj(imgs).flatten(2).transpose(1, 2)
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
    ) -> None:
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError(
                f"image_size ({image_size}) must be divisible by patch_size ({patch_size})."
            )
        if patch_size < 2 or (patch_size & (patch_size - 1)) != 0:
            raise ValueError(
                f"ConvStemPatchEmbed requires patch_size to be a power of 2 >= 2, got {patch_size}."
            )

        self.image_size = image_size
        self.patch_size = patch_size
        self.grid_h = image_size // patch_size
        self.grid_w = image_size // patch_size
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
        # [N, C, H, W] -> [N, D, grid_h, grid_w] -> [N, n_patches, D]
        x = self.stem(imgs).flatten(2).transpose(1, 2)
        return self.norm(x) + self.pos_embed.to(dtype=x.dtype)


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
    ) -> None:
        super().__init__()
        if patch_size != 16:
            raise ValueError(f"PretrainedViTPatchEmbed requires patch_size == 16, got {patch_size}.")
        if in_channels != 3:
            raise ValueError(f"PretrainedViTPatchEmbed requires in_channels == 3, got {in_channels}.")
        if image_size % patch_size != 0:
            raise ValueError(
                f"image_size ({image_size}) must be divisible by patch_size ({patch_size})."
            )

        import timm

        self.image_size = image_size
        self.patch_size = patch_size
        self.grid_h = image_size // patch_size
        self.grid_w = image_size // patch_size
        self.n_patches = self.grid_h * self.grid_w
        self.freeze_backbone = freeze_backbone

        create_kwargs = dict(
            pretrained=pretrained,
            num_classes=0,
            global_pool="",
            img_size=image_size,
            dynamic_img_size=True,
            drop_path_rate=drop_path_rate,
        )
        try:
            self.backbone = timm.create_model(model_name, **create_kwargs)
        except Exception as exc:
            if not pretrained:
                raise
            prev_offline = os.environ.get("HF_HUB_OFFLINE")
            os.environ["HF_HUB_OFFLINE"] = "1"
            try:
                self.backbone = timm.create_model(model_name, **create_kwargs)
            except Exception:
                raise exc
            finally:
                if prev_offline is None:
                    os.environ.pop("HF_HUB_OFFLINE", None)
                else:
                    os.environ["HF_HUB_OFFLINE"] = prev_offline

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
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.head_dim = hidden_dim // heads if hidden_dim % heads == 0 else hidden_dim
        self.inner_dim = self.head_dim * heads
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

        # Pairwise heterogeneous edge-type bias: [heads, dst_type, src_type]
        self.edge_type_bias = nn.Parameter(torch.zeros(heads, num_node_types, num_node_types))

        # Per-head scaling for continuous structural edge priors
        self.patch_bias_scale: Optional[nn.Parameter] = (
            nn.Parameter(torch.ones(1, heads, 1, 1)) if use_image_features else None
        )
        self.demo_bias_scale: Optional[nn.Parameter] = (
            nn.Parameter(torch.ones(1, heads, 1, 1)) if use_context else None
        )
        self.label_bias_scale = nn.Parameter(torch.ones(1, heads, 1, 1))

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
        """
        b, n, _ = x.shape

        q = self.q_proj(x).view(b, n, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, n, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, n, self.heads, self.head_dim).transpose(1, 2)

        # Pairwise node-type attention bias: [1, heads, N, N]
        type_bias = self.edge_type_bias[:, node_types][:, :, node_types].unsqueeze(0).to(dtype=q.dtype)

        # Disjoint diagonal edge-prior blocks constructed without overlapping writes
        edge_prior = torch.zeros((1, self.heads, n, n), device=x.device, dtype=q.dtype)
        if n_patches_total > 0 and patch_gaussian_bias is not None and self.patch_bias_scale is not None:
            edge_prior[:, :, :n_patches_total, :n_patches_total] = (
                self.patch_bias_scale * patch_gaussian_bias
            ).to(dtype=q.dtype)

        demo_start = n_patches_total
        demo_end = demo_start + n_demo
        if n_demo > 0 and demo_corr_matrix is not None and self.demo_bias_scale is not None:
            edge_prior[:, :, demo_start:demo_end, demo_start:demo_end] = (
                self.demo_bias_scale * demo_corr_matrix
            ).to(dtype=q.dtype)

        if n_labels > 0 and label_corr_matrix is not None:
            edge_prior[:, :, demo_end:, demo_end:] = (
                self.label_bias_scale * label_corr_matrix
            ).to(dtype=q.dtype)

        attn_mask = type_bias + edge_prior
        if key_padding_mask is not None:
            attn_mask = attn_mask.expand(b, -1, -1, -1).masked_fill(
                ~key_padding_mask[:, None, None, :], float("-inf")
            )

        drop_p = self.dropout if self.training else 0.0
        attn_weights: Optional[torch.Tensor] = None
        if return_attention:
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            scores = scores + attn_mask
            attn_weights = torch.softmax(scores, dim=-1)
            attn_probs = F.dropout(attn_weights, p=drop_p, training=self.training) if drop_p > 0.0 else attn_weights
            attn_out = torch.matmul(attn_probs, v)
        else:
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask.contiguous(), dropout_p=drop_p
            )

        attn_out = attn_out.transpose(1, 2).reshape(b, n, self.inner_dim)
        attn_out = F.dropout(self.out_proj(attn_out), p=drop_p, training=self.training)
        x = self.norm1(x + attn_out)

        if self.ffn is not None:
            x = self.norm2(x + self.ffn(x))

        if key_padding_mask is not None:
            x = x * key_padding_mask.unsqueeze(-1).to(dtype=x.dtype)

        if return_attention:
            assert attn_weights is not None
            return x, attn_weights
        return x


class PatientGraphModel(nn.Module):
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
    ) -> None:
        super().__init__()

        self.use_context = use_context
        self.use_image_features = use_image_features
        self.image_encoder = image_encoder
        self.num_labels = num_labels
        self.hidden_dim = hidden_dim
        self.demographic_specs = list(demographic_specs)
        self.dropout = dropout
        self.has_context = bool(use_context and len(self.demographic_specs) > 0)

        if not self.use_image_features and not self.has_context:
            raise ValueError("At least one active input modality (use_image_features or use_context with specs) is required.")

        if self.use_image_features and image_size % patch_size != 0:
            raise ValueError(
                f"image_size ({image_size}) must be divisible by patch_size ({patch_size})."
            )

        self.image_size = image_size
        self.patch_size = patch_size
        self.grid_h = self.image_size // self.patch_size
        self.grid_w = self.image_size // self.patch_size
        self.n_patches = self.grid_h * self.grid_w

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

        # --- Patch Tokenizer (Conv Stem or Direct ViT Patchify) ---
        if self.use_image_features:
            if image_encoder == "conv_stem":
                self.patch_embed: Optional[nn.Module] = ConvStemPatchEmbed(
                    image_size=image_size,
                    patch_size=patch_size,
                    in_channels=in_channels,
                    hidden_dim=hidden_dim,
                )
            elif image_encoder == "vit_patchify":
                self.patch_embed = ViTPatchEmbed(
                    image_size=image_size,
                    patch_size=patch_size,
                    in_channels=in_channels,
                    hidden_dim=hidden_dim,
                )
            elif image_encoder == "retfound_mae":
                self.patch_embed = PretrainedViTPatchEmbed(
                    image_size=image_size,
                    patch_size=patch_size,
                    in_channels=in_channels,
                    hidden_dim=hidden_dim,
                    model_name=retfound_model_name,
                    pretrained=pretrained_encoder,
                    freeze_backbone=freeze_image_backbone,
                    grad_checkpointing=grad_checkpointing,
                    drop_path_rate=drop_path_rate,
                )
            elif image_encoder == "vit_small_patch16":
                self.patch_embed = PretrainedViTPatchEmbed(
                    image_size=image_size,
                    patch_size=patch_size,
                    in_channels=in_channels,
                    hidden_dim=hidden_dim,
                    model_name=vit_small_model_name,
                    pretrained=pretrained_encoder,
                    freeze_backbone=freeze_image_backbone,
                    grad_checkpointing=grad_checkpointing,
                    drop_path_rate=drop_path_rate,
                )
            else:
                raise ValueError(
                    "image_encoder must be 'conv_stem', 'vit_patchify', 'retfound_mae', or 'vit_small_patch16'"
                )
        else:
            self.patch_embed = None

        # --- Demographic Encoders ---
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
            )
            for _ in range(num_layers)
        ])

        # --- Output Classification Head (Read Out Directly from Label Nodes) ---
        self.label_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1, bias=False),
        )

        if initial_biases is not None:
            bias_tensor = torch.tensor(initial_biases, dtype=torch.float32)
        else:
            bias_tensor = torch.zeros(num_labels, dtype=torch.float32)
        self.output_bias = nn.Parameter(bias_tensor)

    def encode_demographics(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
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

        stacked = torch.stack(value_embs, dim=1)
        return base + stacked + self.type_bias["demographic"]

    def encode_patches(
        self, raw_images: torch.Tensor, image_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if raw_images.dim() == 4:
            raw_images = raw_images.unsqueeze(1)
        b, m, c, h, w = raw_images.shape

        if image_mask is not None and not image_mask.all():
            valid_imgs = raw_images[image_mask]
            encoded_valid = self.patch_embed(valid_imgs) + self.type_bias["patch"]

            out = torch.zeros(
                (b, m, self.n_patches, self.hidden_dim),
                device=raw_images.device,
                dtype=encoded_valid.dtype,
            )
            out[image_mask] = encoded_valid
            return out.reshape(b, m * self.n_patches, self.hidden_dim)

        flat_imgs = raw_images.reshape(b * m, c, h, w)
        encoded = self.patch_embed(flat_imgs) + self.type_bias["patch"]
        return encoded.view(b, m * self.n_patches, self.hidden_dim)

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
                demo_corr_matrix=self.demo_corr_matrix,
                label_corr_matrix=self.label_corr_matrix,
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
