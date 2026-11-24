from typing import *

import time

import numpy as np
import torch
import torch.utils.checkpoint
import torch.nn as nn
import torch.nn.functional as F

from ..modules.attention import MultiHeadAttention
from ..modules.spatial import patchify, unpatchify
from ..modules.transformer import AbsolutePositionEmbedder, ModulatedTransformerCrossBlock
from ..modules.norm import LayerNorm32
from ..modules.utils import convert_module_to_f16, convert_module_to_f32
from ..utils.geo_router import (
    build_geo_route_plan,
    build_geo_router_context,
    build_query_region_plan,
    routed_geo_cross_attention,
)


class TimestepEmbedder(nn.Module):
    """Embeds scalar timesteps into vector representations."""

    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """Create sinusoidal timestep embeddings."""
        half = dim // 2
        freqs = torch.exp(
            -np.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class GeoControlAdapterBlock(nn.Module):
    """Joint grounding adapter attached to one backbone block.

    Routed cross-attention from the backbone tokens to local geometry tokens plus the
    shared extra context (global summary tokens, semantic part tokens), followed by a
    refinement MLP. The residual injected into the frozen backbone goes through
    ``zero_out``, which is zero-initialized so the pretrained model is unchanged at step 0.
    """

    def __init__(
        self,
        channels: int,
        num_heads: int,
        qk_rms_norm_cross: bool,
        mlp_ratio: float = 2.0,
    ):
        super().__init__()
        hidden_channels = max(channels, int(channels * float(mlp_ratio)))
        self.norm = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.attn = MultiHeadAttention(
            channels,
            ctx_channels=channels,
            num_heads=num_heads,
            type="cross",
            attn_mode="full",
            qk_rms_norm=qk_rms_norm_cross,
        )
        self.refine_norm = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.refine_mlp = nn.Sequential(
            nn.Linear(channels, hidden_channels, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_channels, channels, bias=True),
        )
        self.zero_out = nn.Linear(channels, channels)

    def refine(self, delta: torch.Tensor) -> torch.Tensor:
        refined = self.refine_mlp(self.refine_norm(delta)).type(delta.dtype)
        return delta + refined

    def zero_init(self) -> None:
        nn.init.constant_(self.zero_out.weight, 0)
        nn.init.constant_(self.zero_out.bias, 0)


class GeoGlobalSummaryBlock(nn.Module):
    """Learned global summary queries over all raw geometry tokens, run once per forward."""

    def __init__(
        self,
        channels: int,
        num_heads: int,
        qk_rms_norm_cross: bool,
    ):
        super().__init__()
        self.norm = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.attn = MultiHeadAttention(
            channels,
            ctx_channels=channels,
            num_heads=num_heads,
            type="cross",
            attn_mode="full",
            qk_rms_norm=qk_rms_norm_cross,
        )
        self.refine_norm = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.refine_attn = MultiHeadAttention(
            channels,
            ctx_channels=channels,
            num_heads=num_heads,
            type="cross",
            attn_mode="full",
            qk_rms_norm=qk_rms_norm_cross,
        )
        self.mlp_norm = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels * 4, bias=True),
            nn.SiLU(),
            nn.Linear(channels * 4, channels, bias=True),
        )


class SparseStructureFlowModel(nn.Module):
    """TRELLIS sparse-structure flow transformer, optionally with Arbor geometry conditioning.

    With ``use_geo_adapter=False`` this is the stock TRELLIS model. With
    ``use_geo_adapter=True`` (Arbor), every backbone block gets a joint grounding adapter
    (``geo_ctrl_adapters``) that attends to:
      - local geometry tokens, routed per query region (``geo_router``),
      - learned global summary tokens of the whole hull (``geo_router_global_summarizer``),
      - optional semantic part tokens (``use_geo_token_semantics``).
    The Arbor mode requires ``use_geo_router=True`` and ``use_joint_grounding_adapter=True``.
    """

    def __init__(
        self,
        resolution: int,
        in_channels: int,
        model_channels: int,
        cond_channels: int,
        out_channels: int,
        num_blocks: int,
        num_heads: Optional[int] = None,
        num_head_channels: Optional[int] = 64,
        mlp_ratio: float = 4,
        patch_size: int = 2,
        pe_mode: Literal["ape", "rope"] = "ape",
        use_fp16: bool = False,
        use_checkpoint: bool = False,
        share_mod: bool = False,
        qk_rms_norm: bool = False,
        qk_rms_norm_cross: bool = False,
        use_geo_adapter: bool = False,
        geo_feat_dim: int = 32,
        geo_adapter_mlp_ratio: float = 2.0,
        use_geo_token_semantics: bool = False,
        geo_token_semantic_dim: int = 768,
        use_joint_grounding_adapter: bool = False,
        geo_semantic_mode: str = "part_tokens",
        joint_grounding_scale_start: float = 1.0,
        joint_grounding_scale_end: float = 1.0,
        use_geo_router: bool = False,
        geo_router_region_side: int = 4,
        geo_router_grid_resolution: int = 8,
        geo_router_neighbor_radius: int = 1,
        geo_router_local_k: int = 2048,
        geo_router_num_global_summary_tokens: int = 96,
        geo_router_use_multi_anchor: bool = True,
        geo_router_local_scale_start: float = 0.8,
        geo_router_local_scale_end: float = 1.2,
        geo_router_global_scale_start: float = 1.2,
        geo_router_global_scale_end: float = 0.8,
    ):
        # Accepted for config compatibility; not used by the joint grounding adapter:
        # geo_router_grid_resolution, geo_router_neighbor_radius,
        # geo_router_{local,global}_scale_{start,end}.
        super().__init__()
        self.resolution = resolution
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.cond_channels = cond_channels
        self.out_channels = out_channels
        self.num_blocks = num_blocks
        self.num_heads = num_heads or model_channels // num_head_channels
        self.mlp_ratio = mlp_ratio
        self.patch_size = patch_size
        self.pe_mode = pe_mode
        self.use_fp16 = use_fp16
        self.use_checkpoint = use_checkpoint
        self.share_mod = share_mod
        self.qk_rms_norm = qk_rms_norm
        self.qk_rms_norm_cross = qk_rms_norm_cross
        self.use_geo_adapter = bool(use_geo_adapter)
        self.geo_adapter_mlp_ratio = float(geo_adapter_mlp_ratio)
        self.use_geo_token_semantics = bool(use_geo_token_semantics)
        self.geo_token_semantic_dim = int(geo_token_semantic_dim)
        self.use_joint_grounding_adapter = bool(use_joint_grounding_adapter)
        self.geo_semantic_mode = str(geo_semantic_mode).strip().lower()
        self.joint_grounding_scale_start = float(joint_grounding_scale_start)
        self.joint_grounding_scale_end = float(joint_grounding_scale_end)
        self.use_geo_router = bool(use_geo_router)
        self.geo_router_region_side = int(geo_router_region_side)
        self.geo_router_local_k = int(geo_router_local_k)
        self.geo_router_num_global_summary_tokens = int(geo_router_num_global_summary_tokens)
        self.geo_router_use_multi_anchor = bool(geo_router_use_multi_anchor)
        if self.geo_semantic_mode != "part_tokens":
            raise ValueError(f"Unsupported geo_semantic_mode '{geo_semantic_mode}'. Expected 'part_tokens'.")
        if self.use_geo_adapter and not (self.use_geo_router and self.use_joint_grounding_adapter):
            raise ValueError("use_geo_adapter=true requires use_geo_router=true and use_joint_grounding_adapter=true")
        if self.use_joint_grounding_adapter and not self.use_geo_adapter:
            raise ValueError("use_joint_grounding_adapter=true requires use_geo_adapter=true")
        self.use_semantic_part_tokens = self.use_geo_adapter and self.use_geo_token_semantics
        # Per-forward diagnostics read by the trainers for logging.
        self._last_geo_router_stats = {}
        self._last_geo_semantic_stats = {}
        self.dtype = torch.float16 if use_fp16 else torch.float32

        self.t_embedder = TimestepEmbedder(model_channels)
        if share_mod:
            self.adaLN_modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(model_channels, 6 * model_channels, bias=True),
            )

        if pe_mode == "ape":
            pos_embedder = AbsolutePositionEmbedder(model_channels, 3)
            coords = torch.meshgrid(
                *[torch.arange(res, device=self.device) for res in [resolution // patch_size] * 3],
                indexing="ij",
            )
            coords = torch.stack(coords, dim=-1).reshape(-1, 3)
            pos_emb = pos_embedder(coords)
            self.register_buffer("pos_emb", pos_emb)

        self.input_layer = nn.Linear(in_channels * patch_size**3, model_channels)

        if self.use_geo_adapter:
            # Unit-cube centers of the query tokens, used to route geometry tokens per region.
            router_coords = torch.meshgrid(
                *[torch.arange(resolution // patch_size, device=self.device) for _ in range(3)],
                indexing="ij",
            )
            router_coords = torch.stack(router_coords, dim=-1).reshape(-1, 3).float()
            router_q_pos_unit = (router_coords * float(patch_size) + (float(patch_size) / 2.0)) / float(resolution)
            self.register_buffer("router_q_pos_unit", router_q_pos_unit)

        self.blocks = nn.ModuleList(
            [
                ModulatedTransformerCrossBlock(
                    model_channels,
                    cond_channels,
                    num_heads=self.num_heads,
                    mlp_ratio=self.mlp_ratio,
                    attn_mode="full",
                    use_checkpoint=self.use_checkpoint,
                    use_rope=(pe_mode == "rope"),
                    share_mod=share_mod,
                    qk_rms_norm=self.qk_rms_norm,
                    qk_rms_norm_cross=self.qk_rms_norm_cross,
                )
                for _ in range(num_blocks)
            ]
        )

        if self.use_geo_adapter:
            self.geo_proj = nn.Linear(geo_feat_dim, model_channels)
            self.geo_pos_embedder = AbsolutePositionEmbedder(model_channels, 3)
            self.geo_ctrl_adapters = nn.ModuleList(
                [
                    GeoControlAdapterBlock(
                        channels=model_channels,
                        num_heads=self.num_heads,
                        qk_rms_norm_cross=self.qk_rms_norm_cross,
                        mlp_ratio=self.geo_adapter_mlp_ratio,
                    )
                    for _ in range(num_blocks)
                ]
            )
            # Context type embeddings: 0 = local geometry, 1 = global summary, 2 = semantic part.
            self.grounding_type_embed = nn.Embedding(3, model_channels)
            if self.use_semantic_part_tokens:
                if self.geo_token_semantic_dim != model_channels:
                    # Lift label embeddings (CLIP text width) to the backbone width.
                    self.semantic_part_label_proj = nn.Linear(self.geo_token_semantic_dim, model_channels)
                self.semantic_part_geo_proj = nn.Linear(model_channels, model_channels)
                self.semantic_part_conf_proj = nn.Sequential(
                    nn.Linear(1, model_channels, bias=True),
                    nn.SiLU(),
                    nn.Linear(model_channels, model_channels, bias=True),
                )
                self.semantic_part_token_norm = LayerNorm32(model_channels, elementwise_affine=True, eps=1e-6)
            if self.geo_router_num_global_summary_tokens > 0:
                self.geo_router_global_queries = nn.Parameter(
                    torch.zeros(self.geo_router_num_global_summary_tokens, model_channels)
                )
                self.geo_router_global_summarizer = GeoGlobalSummaryBlock(
                    channels=model_channels,
                    num_heads=self.num_heads,
                    qk_rms_norm_cross=self.qk_rms_norm_cross,
                )
            self.register_buffer(
                "geo_joint_block_scales",
                torch.linspace(
                    float(self.joint_grounding_scale_start),
                    float(self.joint_grounding_scale_end),
                    steps=num_blocks,
                    dtype=torch.float32,
                ),
            )

        self.out_layer = nn.Linear(model_channels, out_channels * patch_size**3)

        self.initialize_weights()
        if use_fp16:
            self.convert_to_fp16()

    @property
    def device(self) -> torch.device:
        """Return model device."""
        return next(self.parameters()).device

    def _geo_fp16_modules(self) -> List[nn.Module]:
        names = [
            "geo_ctrl_adapters",
            "geo_proj",
            "geo_pos_embedder",
            "semantic_part_label_proj",
            "semantic_part_geo_proj",
            "semantic_part_conf_proj",
            "semantic_part_token_norm",
            "geo_router_global_summarizer",
        ]
        return [getattr(self, name) for name in names if hasattr(self, name)]

    def convert_to_fp16(self) -> None:
        """Convert torso modules to float16."""
        self.blocks.apply(convert_module_to_f16)
        for module in self._geo_fp16_modules():
            module.apply(convert_module_to_f16)
        if hasattr(self, "grounding_type_embed"):
            self.grounding_type_embed.weight.data = self.grounding_type_embed.weight.data.half()
        if hasattr(self, "geo_router_global_queries"):
            self.geo_router_global_queries.data = self.geo_router_global_queries.data.half()

    def convert_to_fp32(self) -> None:
        """Convert torso modules to float32."""
        self.blocks.apply(convert_module_to_f32)
        for module in self._geo_fp16_modules():
            module.apply(convert_module_to_f32)
        if hasattr(self, "grounding_type_embed"):
            self.grounding_type_embed.weight.data = self.grounding_type_embed.weight.data.float()
        if hasattr(self, "geo_router_global_queries"):
            self.geo_router_global_queries.data = self.geo_router_global_queries.data.float()

    def initialize_weights(self) -> None:
        """Initialize model weights."""

        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        if self.share_mod:
            nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(self.adaLN_modulation[-1].bias, 0)
        else:
            for block in self.blocks:
                nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
                nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        nn.init.constant_(self.out_layer.weight, 0)
        nn.init.constant_(self.out_layer.bias, 0)

        if self.use_geo_adapter:
            # _basic_init re-initializes every nn.Linear, including the adapters' zero_out.
            for adapter in self.geo_ctrl_adapters:
                adapter.zero_init()
            if hasattr(self, "geo_router_global_queries"):
                nn.init.normal_(self.geo_router_global_queries, std=0.02)
            nn.init.normal_(self.grounding_type_embed.weight, std=0.02)

    @staticmethod
    def _cross_attn_masked(
        q_input: torch.Tensor,
        ctx: torch.Tensor,
        ctx_mask: Optional[torch.Tensor],
        attn,
        norm: Optional[nn.Module] = None,
    ) -> torch.Tensor:
        q_input = norm(q_input) if norm is not None else q_input
        q = attn.to_q(q_input)
        kv = attn.to_kv(ctx)

        bsz, q_len, _ = q.shape
        kv_len = kv.shape[1]
        q = q.reshape(bsz, q_len, attn.num_heads, -1)
        kv = kv.reshape(bsz, kv_len, 2, attn.num_heads, -1)
        k, v = kv.unbind(dim=2)

        if attn.qk_rms_norm:
            q = attn.q_rms_norm(q)
            k = attn.k_rms_norm(k)

        q = q.permute(0, 2, 1, 3)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)

        attn_bias = None
        if ctx_mask is not None:
            valid = ctx_mask.bool().unsqueeze(1).unsqueeze(2)
            attn_bias = torch.zeros(valid.shape, dtype=q.dtype, device=q.device)
            attn_bias = attn_bias.masked_fill(~valid, float("-inf"))

        h = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        h = h.permute(0, 2, 1, 3).reshape(bsz, q_len, -1)
        return attn.to_out(h)

    def _build_geo_router_path(
        self,
        batch_size: int,
        geo_tokens: dict,
    ) -> Tuple[Optional[object], Optional[object], Optional[torch.Tensor]]:
        """Build the routed geometry context, the per-region route plan and the global summary tokens."""
        q_pos_unit = self.router_q_pos_unit.unsqueeze(0).expand(batch_size, -1, -1).reshape(-1, 3)
        q_batch = torch.arange(batch_size, device=q_pos_unit.device, dtype=torch.long)
        q_batch = q_batch.unsqueeze(1).expand(-1, self.router_q_pos_unit.shape[0]).reshape(-1)

        t_ctx_start = time.perf_counter()
        geo_context = build_geo_router_context(
            geo_tokens=geo_tokens,
            geo_proj=self.geo_proj,
            geo_pos_embedder=self.geo_pos_embedder,
            dtype=self.dtype,
            query_resolution=int(self.resolution),
            region_side=int(self.geo_router_region_side),
        )
        t_ctx_end = time.perf_counter()
        if geo_context is None:
            return None, None, None

        summary_tokens = self._build_global_summary_tokens(geo_context)
        t_summary_end = time.perf_counter()

        query_plan = build_query_region_plan(
            q_batch=q_batch,
            q_pos_unit=q_pos_unit,
            query_resolution=int(self.resolution),
            region_side=int(self.geo_router_region_side),
        )
        route_plan = build_geo_route_plan(
            query_plan=query_plan,
            geo_context=geo_context,
            local_k=int(self.geo_router_local_k),
            use_multi_anchor=self.geo_router_use_multi_anchor,
        )
        t_plan_end = time.perf_counter()

        stats = {
            "geo_router_context_build_s": float(t_ctx_end - t_ctx_start),
            "geo_router_global_summary_s": float(t_summary_end - t_ctx_end),
            "geo_router_plan_build_s": float(t_plan_end - t_summary_end),
        }
        stats.update({k: float(v) for k, v in geo_context.stats.items()})
        if route_plan is not None:
            stats.update({k: float(v) for k, v in route_plan.stats.items()})
        self._last_geo_router_stats.update(stats)
        return geo_context, route_plan, summary_tokens

    def _build_global_summary_tokens(self, geo_context) -> Optional[torch.Tensor]:
        if not hasattr(self, "geo_router_global_summarizer"):
            return None

        batch_size = int(geo_context.batch_size)
        queries = self.geo_router_global_queries.to(device=self.device, dtype=self.dtype)
        queries = queries.unsqueeze(0).expand(batch_size, -1, -1)

        summary_list = []
        for batch_idx in range(batch_size):
            raw_start = int(geo_context.raw_batch_offsets[batch_idx].item())
            raw_end = int(geo_context.raw_batch_offsets[batch_idx + 1].item())
            if raw_end > raw_start:
                ctx_indices = geo_context.raw_batch_sorted_indices[raw_start:raw_end].to(device=self.device)
            else:
                ctx_indices = geo_context.dummy_indices[batch_idx : batch_idx + 1].to(device=self.device)

            ctx = geo_context.feats[ctx_indices].unsqueeze(0)
            ctx_mask = torch.ones((1, ctx.shape[1]), dtype=torch.bool, device=ctx.device)
            summary = self._cross_attn_masked(
                q_input=queries[batch_idx : batch_idx + 1],
                ctx=ctx,
                ctx_mask=ctx_mask,
                attn=self.geo_router_global_summarizer.attn,
                norm=self.geo_router_global_summarizer.norm,
            )
            refined = self._cross_attn_masked(
                q_input=summary,
                ctx=ctx,
                ctx_mask=ctx_mask,
                attn=self.geo_router_global_summarizer.refine_attn,
                norm=self.geo_router_global_summarizer.refine_norm,
            )
            summary = summary + refined
            summary = summary + self.geo_router_global_summarizer.mlp(
                self.geo_router_global_summarizer.mlp_norm(summary)
            ).type(summary.dtype)
            summary_list.append(summary)

        return torch.cat(summary_list, dim=0) if summary_list else None

    def _build_semantic_part_tokens(
        self,
        geo_context,
        geo_token_semantics: Optional[dict],
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """One token per semantic part label: label embedding + pooled geometry of its tokens + confidence."""
        if not self.use_semantic_part_tokens:
            return None, None
        if geo_context is None or not isinstance(geo_token_semantics, dict):
            return None, None

        label_embeddings = geo_token_semantics.get("label_embeddings")
        if not torch.is_tensor(label_embeddings) or label_embeddings.ndim != 3 or int(label_embeddings.shape[1]) == 0:
            return None, None

        device = geo_context.feats.device
        dtype = self.dtype
        label_embeddings = label_embeddings.to(device=device, dtype=dtype)
        if hasattr(self, "semantic_part_label_proj"):
            label_embeddings = self.semantic_part_label_proj(label_embeddings)
        batch_size, max_labels, channels = label_embeddings.shape

        label_texts = geo_token_semantics.get("label_texts")
        token_mask = torch.zeros((batch_size, max_labels), dtype=torch.bool, device=device)
        if isinstance(label_texts, list):
            for batch_idx in range(min(batch_size, len(label_texts))):
                items = label_texts[batch_idx]
                if isinstance(items, list) and len(items) > 0:
                    token_mask[batch_idx, : min(max_labels, len(items))] = True
        else:
            token_mask[:] = True

        conf = torch.zeros((batch_size, max_labels, 1), dtype=dtype, device=device)
        label_confidences = geo_token_semantics.get("label_confidences")
        if isinstance(label_confidences, list):
            for batch_idx in range(min(batch_size, len(label_confidences))):
                values = label_confidences[batch_idx]
                if not isinstance(values, list) or len(values) == 0:
                    continue
                vals = torch.tensor(values[:max_labels], dtype=dtype, device=device)
                conf[batch_idx, : vals.shape[0], 0] = vals

        pooled_geo = torch.zeros((batch_size, max_labels, channels), dtype=dtype, device=device)
        pooled_counts = torch.zeros((batch_size, max_labels, 1), dtype=torch.float32, device=device)
        real_token_count = int(geo_context.raw_pos_unit.shape[0])
        if real_token_count > 0 and max_labels > 0:
            token_feats = geo_context.feats[:real_token_count].to(device=device, dtype=dtype)
            batch_index = geo_context.raw_batch_index.to(device=device, dtype=torch.long)
            slot_assign = geo_token_semantics.get("flat_token_label_slot")
            if slot_assign is None and torch.is_tensor(geo_token_semantics.get("token_label_slot")):
                token_label_slot = geo_token_semantics.get("token_label_slot")
                if token_label_slot.ndim == 2:
                    slot_assign = token_label_slot.reshape(-1)
            if torch.is_tensor(slot_assign):
                slot_assign = slot_assign.to(device=device, dtype=torch.long)
                usable = min(int(slot_assign.shape[0]), int(token_feats.shape[0]), int(batch_index.shape[0]))
                if usable > 0:
                    slot_assign = slot_assign[:usable]
                    token_feats = token_feats[:usable]
                    batch_index = batch_index[:usable]
                    valid = slot_assign >= 0
                    if bool(valid.any()):
                        batch_valid = batch_index[valid]
                        slot_valid = slot_assign[valid].clamp_max(max_labels - 1)
                        flat_index = batch_valid * max_labels + slot_valid
                        pooled_geo.view(batch_size * max_labels, channels).index_add_(0, flat_index, token_feats[valid])
                        pooled_counts.view(batch_size * max_labels, 1).index_add_(
                            0,
                            flat_index,
                            torch.ones((int(flat_index.shape[0]), 1), dtype=torch.float32, device=device),
                        )
        pooled_geo = pooled_geo / pooled_counts.clamp_min(1.0).to(dtype=dtype)
        part_tokens = label_embeddings + self.semantic_part_geo_proj(pooled_geo) + self.semantic_part_conf_proj(conf)
        part_tokens = self.semantic_part_token_norm(part_tokens)
        part_tokens = part_tokens * token_mask.unsqueeze(-1).to(dtype=dtype)

        self._last_geo_semantic_stats["geo_semantic_part_token_count_avg"] = float(token_mask.float().sum(dim=1).mean().item())
        self._last_geo_semantic_stats["geo_semantic_part_token_active_sample_frac"] = float((token_mask.any(dim=1).float().mean().item()))
        return part_tokens, token_mask

    def _build_joint_grounding_extra_context(
        self,
        geo_context,
        geo_router_summary_tokens: Optional[torch.Tensor],
        geo_token_semantics: Optional[dict],
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Extra context shared by all query regions: global summary tokens and semantic part tokens."""
        context_chunks = []
        mask_chunks = []
        dtype = self.dtype

        if geo_router_summary_tokens is not None:
            device = geo_router_summary_tokens.device
            global_tokens = geo_router_summary_tokens.to(device=device, dtype=dtype)
            global_tokens = global_tokens + self.grounding_type_embed.weight[1].to(device=device, dtype=dtype).view(1, 1, -1)
            context_chunks.append(global_tokens)
            mask_chunks.append(torch.ones(global_tokens.shape[:2], dtype=torch.bool, device=device))

        semantic_tokens, semantic_mask = self._build_semantic_part_tokens(geo_context, geo_token_semantics)
        if semantic_tokens is not None and semantic_mask is not None:
            device = semantic_tokens.device
            semantic_tokens = semantic_tokens + self.grounding_type_embed.weight[2].to(device=device, dtype=dtype).view(1, 1, -1)
            context_chunks.append(semantic_tokens)
            mask_chunks.append(semantic_mask)

        if not context_chunks:
            return None, None

        extra_ctx = torch.cat(context_chunks, dim=1)
        extra_mask = torch.cat(mask_chunks, dim=1)
        self._last_geo_router_stats["geo_router_joint_extra_tokens_per_batch"] = float(extra_mask.float().sum(dim=1).mean().item())
        return extra_ctx, extra_mask

    def _semantic_payload_stats(self, geo_token_semantics: Optional[dict]) -> None:
        stats = {"geo_semantic_payload_present": 1.0 if isinstance(geo_token_semantics, dict) else 0.0}
        label_texts = geo_token_semantics.get("label_texts") if isinstance(geo_token_semantics, dict) else None
        if isinstance(label_texts, list):
            label_counts = [len(items) if isinstance(items, list) else 0 for items in label_texts]
            active_sample_count = float(sum(count > 0 for count in label_counts))
            stats["geo_semantic_active_sample_count"] = active_sample_count
            stats["geo_semantic_active_sample_frac"] = active_sample_count / float(max(1, len(label_counts)))
            if active_sample_count > 0:
                stats["geo_semantic_labels_per_active_sample"] = float(sum(label_counts) / active_sample_count)
        self._last_geo_semantic_stats = stats

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        geo_tokens: Optional[dict] = None,
        geo_token_semantics: Optional[dict] = None,
    ) -> torch.Tensor:
        assert [*x.shape] == [x.shape[0], self.in_channels, *[self.resolution] * 3], (
            f"Input shape mismatch, got {x.shape}, expected "
            f"{[x.shape[0], self.in_channels, *[self.resolution] * 3]}"
        )
        if geo_token_semantics is not None and geo_tokens is None:
            raise ValueError("geo_token_semantics requires geo_tokens; got semantic payload without geometry carrier")

        self._last_geo_router_stats = {}
        self._last_geo_semantic_stats = {}
        semantic_part_keepalive = None
        if self.use_semantic_part_tokens:
            # Zero-valued dependency on every semantic-part parameter so DDP sees gradients for them
            # even in batches without semantic labels. Adds exactly 0 to the activations.
            dummy_geo = torch.zeros((1, 1, self.model_channels), device=x.device, dtype=self.dtype)
            dummy_conf = torch.zeros((1, 1, 1), device=x.device, dtype=self.dtype)
            dummy_part_in = self.semantic_part_geo_proj(dummy_geo) + self.semantic_part_conf_proj(dummy_conf)
            if hasattr(self, "semantic_part_label_proj"):
                dummy_label = torch.zeros((1, 1, self.geo_token_semantic_dim), device=x.device, dtype=self.dtype)
                dummy_part_in = dummy_part_in + self.semantic_part_label_proj(dummy_label)
            dummy_part = self.semantic_part_token_norm(dummy_part_in)
            semantic_part_keepalive = dummy_part.sum() * 0.0
        if self.use_geo_adapter:
            self._semantic_payload_stats(geo_token_semantics if geo_tokens is not None else None)

        h = patchify(x, self.patch_size)
        h = h.view(*h.shape[:2], -1).permute(0, 2, 1).contiguous()

        h = self.input_layer(h)
        if semantic_part_keepalive is not None:
            h = h + semantic_part_keepalive.to(dtype=h.dtype)
        if self.pe_mode == "ape":
            h = h + self.pos_emb[None]
        t_emb = self.t_embedder(t)
        if self.share_mod:
            t_emb = self.adaLN_modulation(t_emb)
        t_emb = t_emb.type(self.dtype)
        h = h.type(self.dtype)
        cond = cond.type(self.dtype)

        geo_context = None
        route_plan = None
        joint_extra_ctx: Optional[torch.Tensor] = None
        joint_extra_mask: Optional[torch.Tensor] = None
        joint_local_bias: Optional[torch.Tensor] = None
        if self.use_geo_adapter and geo_tokens is not None:
            geo_context, route_plan, summary_tokens = self._build_geo_router_path(
                batch_size=x.shape[0],
                geo_tokens=geo_tokens,
            )
            if geo_context is not None:
                joint_extra_ctx, joint_extra_mask = self._build_joint_grounding_extra_context(
                    geo_context=geo_context,
                    geo_router_summary_tokens=summary_tokens,
                    geo_token_semantics=geo_token_semantics,
                )
                joint_local_bias = self.grounding_type_embed.weight[0].to(device=h.device, dtype=self.dtype)

        joint_router_attn_s = [0.0]
        for idx, block in enumerate(self.blocks):
            joint_scale = float(self.geo_joint_block_scales[idx].item()) if self.use_geo_adapter else 0.0
            if geo_context is not None and joint_scale != 0.0:
                joint_adapter = self.geo_ctrl_adapters[idx]

                def _joint_block_step(h_in, block=block, joint_adapter=joint_adapter, joint_scale=joint_scale):
                    h_out, mlp_mod = block.forward_self_text(h_in, t_emb, cond)
                    t_attn = time.perf_counter()
                    geo_delta_flat, _ = routed_geo_cross_attention(
                        q_input=joint_adapter.norm(h_out).reshape(-1, h_out.shape[-1]),
                        route_plan=route_plan,
                        geo_context=geo_context,
                        attn=joint_adapter.attn,
                        extra_ctx=joint_extra_ctx,
                        extra_mask=joint_extra_mask,
                        local_ctx_bias=joint_local_bias,
                    )
                    joint_router_attn_s[0] += float(time.perf_counter() - t_attn)
                    geo_delta = joint_adapter.refine(geo_delta_flat.reshape_as(h_out))
                    h_out = h_out + joint_adapter.zero_out(geo_delta) * joint_scale
                    return block.forward_ffn(h_out, mlp_mod)

                if self.use_checkpoint and torch.is_grad_enabled():
                    # Checkpoint the whole joint block (self + text attention, routed geometry
                    # attention, FFN): identical forward and gradients, recomputed in backward.
                    h = torch.utils.checkpoint.checkpoint(_joint_block_step, h, use_reentrant=False)
                else:
                    h = _joint_block_step(h)
            else:
                h = block(h, t_emb, cond)

        if joint_router_attn_s[0] > 0.0:
            self._last_geo_router_stats["geo_router_attn_total_s"] = float(joint_router_attn_s[0])

        h = h.type(x.dtype)
        h = F.layer_norm(h, h.shape[-1:])
        h = self.out_layer(h)

        h = h.permute(0, 2, 1).view(h.shape[0], h.shape[2], *[self.resolution // self.patch_size] * 3)
        h = unpatchify(h, self.patch_size).contiguous()
        return h
