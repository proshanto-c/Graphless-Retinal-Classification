import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple, Union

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
        backbone: str = "resnet",
        image_size: int = 512,
        patch_size: Optional[int] = None,
        demo_corr_matrix: Optional[torch.Tensor] = None,
        label_corr_matrix: Optional[torch.Tensor] = None,
        ffn_mult: int = 2,
        pretrained_backbone: bool = True,
    ) -> None:
        super().__init__()

        self.backbone = backbone
        self.use_context = use_context
        self.use_image_features = use_image_features
        self.num_labels = num_labels
        self.hidden_dim = hidden_dim
        self.demographic_specs = list(demographic_specs)
        self.dropout = dropout
        self.has_context = bool(use_context and len(self.demographic_specs) > 0)

        if not self.use_image_features and not self.has_context:
            raise ValueError("At least one active input modality (use_image_features or use_context with specs) is required.")

        self.image_size = image_size
        self.patch_size = (16 if backbone == "retfound" else 32) if patch_size is None else patch_size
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

        # --- Vision Backbone & Stepped Patch Encoder ---
        def build_stepped_encoder(in_dim: int, out_dim: int, drop_rate: float) -> nn.Sequential:
            layers = []
            curr_dim = in_dim
            while curr_dim > out_dim * 2:
                next_dim = curr_dim // 2
                layers.extend([
                    nn.Linear(curr_dim, next_dim),
                    nn.LayerNorm(next_dim),
                    nn.ReLU(),
                    nn.Dropout(drop_rate),
                ])
                curr_dim = next_dim
            layers.extend([
                nn.Linear(curr_dim, out_dim),
                nn.LayerNorm(out_dim),
                nn.ReLU(),
            ])
            return nn.Sequential(*layers)

        if self.use_image_features:
            try:
                import timm
            except ImportError as exc:
                raise SystemExit("Missing dependency: timm. Install it via 'pip install timm'") from exc

            if self.backbone == "retfound":
                self.cnn = timm.create_model(
                    "hf_hub:bitfount/RETFound_MAE",
                    pretrained=pretrained_backbone,
                    dynamic_img_size=True,
                )
                for param in self.cnn.parameters():
                    param.requires_grad = False
                cnn_out_dim = 1024
            elif self.backbone == "resnet":
                self.cnn = timm.create_model("resnet50", pretrained=pretrained_backbone, num_classes=0)
                cnn_out_dim = 2048
            else:
                raise ValueError("backbone must be 'retfound' or 'resnet'")

            self.patch_encoder = build_stepped_encoder(cnn_out_dim, hidden_dim, dropout)
        else:
            self.cnn = None
            self.patch_encoder = None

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

    def _extract_patch_tokens(self, imgs: torch.Tensor) -> torch.Tensor:
        if self.backbone == "retfound":
            with torch.no_grad():
                features = self.cnn.forward_features(imgs)
            if features.dim() == 3:
                expected_patches = (imgs.shape[2] // self.patch_size) * (imgs.shape[3] // self.patch_size)
                if features.shape[1] > expected_patches:
                    patch_features_seq = features[:, 1:, :]
                else:
                    patch_features_seq = features
            else:
                b, c, h, w = features.shape
                patch_features_seq = features.permute(0, 2, 3, 1).reshape(b, h * w, c)
        else:
            features = self.cnn.forward_features(imgs)
            b, c, h, w = features.shape
            patch_features_seq = features.permute(0, 2, 3, 1).reshape(b, h * w, c)

        if patch_features_seq.shape[1] != self.n_patches:
            raise ValueError(
                f"Expected {self.n_patches} patches per image (grid {self.grid_h}x{self.grid_w}), "
                f"but backbone returned {patch_features_seq.shape[1]}."
            )
        return patch_features_seq

    def encode_patches(
        self, raw_images: torch.Tensor, image_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if raw_images.dim() == 4:
            raw_images = raw_images.unsqueeze(1)
        b, m, c, h, w = raw_images.shape

        # Filter out padded images before CNN so BatchNorm statistics stay clean
        if image_mask is not None and not image_mask.all():
            valid_imgs = raw_images[image_mask]
            patch_seq = self._extract_patch_tokens(valid_imgs)
            n_valid, n_p, cnn_dim = patch_seq.shape
            encoded_valid = self.patch_encoder(patch_seq.reshape(-1, cnn_dim)) + self.type_bias["patch"]
            encoded_valid = encoded_valid.view(n_valid, n_p, self.hidden_dim)

            out = torch.zeros(
                (b, m, n_p, self.hidden_dim), device=raw_images.device, dtype=encoded_valid.dtype
            )
            out[image_mask] = encoded_valid
            return out.reshape(b, m * n_p, self.hidden_dim)

        flat_imgs = raw_images.reshape(b * m, c, h, w)
        patch_seq = self._extract_patch_tokens(flat_imgs)
        encoded = self.patch_encoder(patch_seq.reshape(-1, patch_seq.shape[-1])) + self.type_bias["patch"]
        return encoded.view(b, m * self.n_patches, self.hidden_dim)

    def forward(
        self, batch: Dict[str, torch.Tensor], return_attention: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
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
        patch_gaussian_bias = None
        image_mask = None

        if self.use_image_features:
            raw_images = batch["raw_images"]
            if raw_images.dim() == 4:
                raw_images = raw_images.unsqueeze(1)
            m = raw_images.shape[1]
            image_mask = batch.get("image_mask")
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
            return logits, {
                "attentions": attentions,
                "n_patches": n_patches_total,
                "n_demo": n_demo,
                "n_labels": self.num_labels,
            }
        return logits
