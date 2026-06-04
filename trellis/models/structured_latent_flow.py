from typing import *

import numpy as np
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..modules import sparse as sp
from ..modules.norm import LayerNorm32
from ..modules.sparse.transformer import ModulatedSparseTransformerCrossBlock
from ..modules.transformer import AbsolutePositionEmbedder
from ..modules.utils import convert_module_to_f16, convert_module_to_f32, zero_module
from ..utils.geo_router import (
    build_geo_route_plan,
    build_geo_router_context,
    build_query_region_plan,
    routed_geo_cross_attention,
)
from .geo_sparse_pyramid import (
    SparseGeoPyramidEncoder,
    build_geo_sparse_pyramid_input,
    exact_readout_from_sparse_level,
)
from .sparse_elastic_mixin import SparseTransformerElasticMixin
from .sparse_structure_flow import GeoControlAdapterBlock, GeoGlobalSummaryBlock, TimestepEmbedder


class SparseResBlock3d(nn.Module):
    def __init__(
        self,
        channels: int,
        emb_channels: int,
        out_channels: Optional[int] = None,
        downsample: bool = False,
        upsample: bool = False,
    ):
        super().__init__()
        self.channels = channels
        self.emb_channels = emb_channels
        self.out_channels = out_channels or channels
        self.downsample = downsample
        self.upsample = upsample

        assert not (downsample and upsample), "Cannot downsample and upsample at the same time"

        self.norm1 = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.norm2 = LayerNorm32(self.out_channels, elementwise_affine=False, eps=1e-6)
        self.conv1 = sp.SparseConv3d(channels, self.out_channels, 3)
        self.conv2 = zero_module(sp.SparseConv3d(self.out_channels, self.out_channels, 3))
        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            nn.Linear(emb_channels, 2 * self.out_channels, bias=True),
        )
        self.skip_connection = (
            sp.SparseLinear(channels, self.out_channels) if channels != self.out_channels else nn.Identity()
        )
        self.updown = None
        if self.downsample:
            self.updown = sp.SparseDownsample(2)
        elif self.upsample:
            self.updown = sp.SparseUpsample(2)

    def _updown(self, x: sp.SparseTensor) -> sp.SparseTensor:
        if self.updown is not None:
            x = self.updown(x)
        return x

    def forward(self, x: sp.SparseTensor, emb: torch.Tensor) -> sp.SparseTensor:
        emb_out = self.emb_layers(emb).type(x.dtype)
        scale, shift = torch.chunk(emb_out, 2, dim=1)

        x = self._updown(x)
        h = x.replace(self.norm1(x.feats))
        h = h.replace(F.silu(h.feats))
        h = self.conv1(h)
        h = h.replace(self.norm2(h.feats)) * (1 + scale) + shift
        h = h.replace(F.silu(h.feats))
        h = self.conv2(h)
        h = h + self.skip_connection(x)
        return h


class SparseGeoControlAdapterBlock(nn.Module):
    """Zero-safe control adapter for sparse SLAT geometry conditioning."""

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
        self.attn = sp.SparseMultiHeadAttention(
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
        self.zero_out = zero_module(sp.SparseLinear(channels, channels))

    def refine(self, feats: torch.Tensor) -> torch.Tensor:
        refined = self.refine_mlp(self.refine_norm(feats)).type(feats.dtype)
        return feats + refined

    def forward(self, x: sp.SparseTensor, context: sp.SparseTensor) -> sp.SparseTensor:
        h = x.replace(self.norm(x.feats))
        h = self.attn(h, context)
        h = h.replace(self.refine(h.feats))
        return self.zero_out(h)


class SparseGeoFeatureAdapterBlock(nn.Module):
    """Zero-safe local feature adapter for sparse geometry conditioning."""

    def __init__(
        self,
        channels: int,
        mlp_ratio: float = 2.0,
    ):
        super().__init__()
        hidden_channels = max(channels, int(channels * float(mlp_ratio)))
        self.x_norm = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.geo_norm = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.mix_norm = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.mix = nn.Sequential(
            nn.Linear(channels * 2, hidden_channels, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_channels, channels, bias=True),
        )
        self.zero_out = zero_module(sp.SparseLinear(channels, channels))

    def forward(self, x: sp.SparseTensor, geo_feats: torch.Tensor) -> sp.SparseTensor:
        geo_present = (geo_feats.float().abs().sum(dim=-1, keepdim=True) > 0).type(x.feats.dtype)
        fused = torch.cat(
            [
                self.x_norm(x.feats),
                self.geo_norm(geo_feats).type(x.feats.dtype),
            ],
            dim=-1,
        )
        delta = self.mix(fused).type(x.feats.dtype)
        delta = delta + self.mix_norm(geo_feats).type(x.feats.dtype)
        delta = delta * geo_present
        return self.zero_out(x.replace(delta))


class SLatFlowModel(nn.Module):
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
        num_io_res_blocks: int = 2,
        io_block_channels: List[int] = None,
        pe_mode: Literal["ape", "rope"] = "ape",
        use_fp16: bool = False,
        use_checkpoint: bool = False,
        use_skip_connection: bool = True,
        share_mod: bool = False,
        qk_rms_norm: bool = False,
        qk_rms_norm_cross: bool = False,
        use_geo_adapter: bool = False,
        geo_feat_dim: int = 64,
        geo_adapter_mlp_ratio: float = 2.0,
        use_geo_router: bool = False,
        geo_router_region_side: int = 2,
        geo_router_local_k: int = 2048,
        geo_router_num_global_summary_tokens: int = 96,
        geo_router_use_multi_anchor: bool = True,
        geo_router_local_scale_start: float = 0.85,
        geo_router_local_scale_end: float = 1.25,
        geo_router_global_scale_start: float = 1.15,
        geo_router_global_scale_end: float = 0.75,
        geo_router_shifted_windows: bool = False,
        use_sparse_geo_lookup_adapter: bool = False,
        geo_sparse_lookup_resolution: int = 512,
        geo_sparse_encoder_mode: str = "pyramid_v1",
        geo_sparse_use_hermite: bool = True,
        geo_sparse_output_levels: Optional[Sequence[int]] = None,
        geo_sparse_slat_readout_levels: Optional[Sequence[int]] = None,
        geo_sparse_lookup_readout_mode: str = "pooled_v1",
        geo_sparse_lookup_adapter_mlp_ratio: float = 2.0,
        geo_sparse_lookup_adapter_start_block: int = 4,
        geo_sparse_lookup_adapter_end_block: int = 11,
        geo_sparse_lookup_scale_start: float = 0.8,
        geo_sparse_lookup_scale_end: float = 1.2,
    ):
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
        self.num_io_res_blocks = num_io_res_blocks
        self.io_block_channels = io_block_channels
        self.pe_mode = pe_mode
        self.use_fp16 = use_fp16
        self.use_checkpoint = use_checkpoint
        self.use_skip_connection = use_skip_connection
        self.share_mod = share_mod
        self.qk_rms_norm = qk_rms_norm
        self.qk_rms_norm_cross = qk_rms_norm_cross
        self.use_geo_adapter = use_geo_adapter
        self.geo_feat_dim = geo_feat_dim
        self.geo_adapter_mlp_ratio = float(geo_adapter_mlp_ratio)
        self.use_geo_router = bool(use_geo_router)
        self.geo_router_region_side = int(geo_router_region_side)
        self.geo_router_local_k = int(geo_router_local_k)
        self.geo_router_num_global_summary_tokens = int(geo_router_num_global_summary_tokens)
        self.geo_router_use_multi_anchor = bool(geo_router_use_multi_anchor)
        self.geo_router_local_scale_start = float(geo_router_local_scale_start)
        self.geo_router_local_scale_end = float(geo_router_local_scale_end)
        self.geo_router_global_scale_start = float(geo_router_global_scale_start)
        self.geo_router_global_scale_end = float(geo_router_global_scale_end)
        self.geo_router_shifted_windows = bool(geo_router_shifted_windows)
        self.use_sparse_geo_lookup_adapter = bool(use_sparse_geo_lookup_adapter)
        self.geo_sparse_lookup_resolution = int(geo_sparse_lookup_resolution)
        self.geo_sparse_encoder_mode = str(geo_sparse_encoder_mode).strip().lower()
        if self.geo_sparse_encoder_mode != "pyramid_v1":
            raise ValueError(
                f"Unsupported geo_sparse_encoder_mode '{geo_sparse_encoder_mode}'. Expected 'pyramid_v1'."
            )
        self.geo_sparse_use_hermite = bool(geo_sparse_use_hermite)
        self.geo_sparse_slat_query_resolution = int(self.resolution // self.patch_size)
        readout_levels = (
            (64, 32, 16) if geo_sparse_slat_readout_levels is None else tuple(int(level) for level in geo_sparse_slat_readout_levels)
        )
        self.geo_sparse_slat_readout_levels = tuple(readout_levels)
        self.geo_sparse_lookup_readout_mode = str(geo_sparse_lookup_readout_mode).strip().lower()
        if self.geo_sparse_lookup_readout_mode not in {"pooled_v1", "query_gated_v1"}:
            raise ValueError(
                f"Unsupported geo_sparse_lookup_readout_mode {geo_sparse_lookup_readout_mode!r}. "
                "Expected one of {'pooled_v1', 'query_gated_v1'}."
            )
        output_levels = (
            (256, 128, 64, 32, 16)
            if geo_sparse_output_levels is None
            else tuple(int(level) for level in geo_sparse_output_levels)
        )
        self.geo_sparse_output_levels = tuple(sorted(set(output_levels + self.geo_sparse_slat_readout_levels), reverse=True))
        self.geo_sparse_lookup_adapter_mlp_ratio = float(geo_sparse_lookup_adapter_mlp_ratio)
        self.geo_sparse_lookup_adapter_start_block = int(geo_sparse_lookup_adapter_start_block)
        self.geo_sparse_lookup_adapter_end_block = int(geo_sparse_lookup_adapter_end_block)
        self.geo_sparse_lookup_scale_start = float(geo_sparse_lookup_scale_start)
        self.geo_sparse_lookup_scale_end = float(geo_sparse_lookup_scale_end)
        self._last_geo_router_stats = {}
        self._last_geo_sparse_stats = {}
        self.dtype = torch.float16 if use_fp16 else torch.float32

        if self.io_block_channels is not None:
            assert int(np.log2(patch_size)) == np.log2(patch_size), "Patch size must be a power of 2"
            assert np.log2(patch_size) == len(io_block_channels), (
                "Number of IO ResBlocks must match the number of stages"
            )

        self.t_embedder = TimestepEmbedder(model_channels)
        if share_mod:
            self.adaLN_modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(model_channels, 6 * model_channels, bias=True),
            )

        if pe_mode == "ape":
            self.pos_embedder = AbsolutePositionEmbedder(model_channels)

        self.input_layer = sp.SparseLinear(
            in_channels,
            model_channels if io_block_channels is None else io_block_channels[0],
        )

        self.input_blocks = nn.ModuleList([])
        if io_block_channels is not None:
            for chs, next_chs in zip(io_block_channels, io_block_channels[1:] + [model_channels]):
                self.input_blocks.extend(
                    [
                        SparseResBlock3d(
                            chs,
                            model_channels,
                            out_channels=chs,
                        )
                        for _ in range(num_io_res_blocks - 1)
                    ]
                )
                self.input_blocks.append(
                    SparseResBlock3d(
                        chs,
                        model_channels,
                        out_channels=next_chs,
                        downsample=True,
                    )
                )

        self.blocks = nn.ModuleList(
            [
                ModulatedSparseTransformerCrossBlock(
                    model_channels,
                    cond_channels,
                    num_heads=self.num_heads,
                    mlp_ratio=self.mlp_ratio,
                    attn_mode="full",
                    use_checkpoint=self.use_checkpoint,
                    use_rope=(pe_mode == "rope"),
                    share_mod=self.share_mod,
                    qk_rms_norm=self.qk_rms_norm,
                    qk_rms_norm_cross=self.qk_rms_norm_cross,
                )
                for _ in range(num_blocks)
            ]
        )

        if self.use_geo_adapter:
            self.geo_proj = nn.Linear(geo_feat_dim, model_channels)
            self.geo_pos_embedder = AbsolutePositionEmbedder(model_channels)
            if self.use_geo_router:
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
                self.geo_global_ctrl_adapters = nn.ModuleList(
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
                self.geo_router_global_queries = nn.Parameter(
                    torch.zeros(self.geo_router_num_global_summary_tokens, model_channels)
                )
                self.geo_router_global_summarizer = GeoGlobalSummaryBlock(
                    channels=model_channels,
                    num_heads=self.num_heads,
                    qk_rms_norm_cross=self.qk_rms_norm_cross,
                )
                self.register_buffer(
                    "geo_router_local_block_scales",
                    torch.linspace(
                        float(self.geo_router_local_scale_start),
                        float(self.geo_router_local_scale_end),
                        steps=num_blocks,
                    ),
                )
                self.register_buffer(
                    "geo_router_global_block_scales",
                    torch.linspace(
                        float(self.geo_router_global_scale_start),
                        float(self.geo_router_global_scale_end),
                        steps=num_blocks,
                    ),
                )
            else:
                self.geo_ctrl_adapters = nn.ModuleList(
                    [
                        SparseGeoControlAdapterBlock(
                            channels=model_channels,
                            num_heads=self.num_heads,
                            qk_rms_norm_cross=self.qk_rms_norm_cross,
                            mlp_ratio=self.geo_adapter_mlp_ratio,
                        )
                        for _ in range(num_blocks)
                    ]
                )

        if self.use_sparse_geo_lookup_adapter:
            self.geo_sparse_pyramid = SparseGeoPyramidEncoder(
                input_channels=13 if self.geo_sparse_use_hermite else 7,
                output_levels=self.geo_sparse_output_levels,
            )
            self.geo_sparse_lookup_child_dim = int(self.geo_sparse_pyramid.channels_by_level[64])
            proj_in_dim = (
                self.geo_sparse_lookup_child_dim * 2
                + int(self.geo_sparse_pyramid.channels_by_level[32])
                + int(self.geo_sparse_pyramid.channels_by_level[16])
                + 1
            )
            self.geo_sparse_lookup_proj = nn.Linear(proj_in_dim, model_channels)
            self.geo_sparse_lookup_query_norm = LayerNorm32(model_channels, elementwise_affine=True, eps=1e-6)
            self.geo_sparse_lookup_query_proj = nn.Linear(model_channels, self.geo_sparse_lookup_child_dim)
            self.geo_sparse_lookup_child_key = nn.Linear(self.geo_sparse_lookup_child_dim, self.geo_sparse_lookup_child_dim)
            self.geo_sparse_lookup_child_value = nn.Linear(self.geo_sparse_lookup_child_dim, self.geo_sparse_lookup_child_dim)
            child_offsets = torch.tensor(
                [
                    [0, 0, 0],
                    [0, 0, 1],
                    [0, 1, 0],
                    [0, 1, 1],
                    [1, 0, 0],
                    [1, 0, 1],
                    [1, 1, 0],
                    [1, 1, 1],
                ],
                dtype=torch.long,
            )
            child_octant_embed = torch.zeros((child_offsets.shape[0], self.geo_sparse_lookup_child_dim), dtype=torch.float32)
            child_octant_embed[:, :3] = child_offsets.to(torch.float32) * 2.0 - 1.0
            self.register_buffer("geo_sparse_lookup_child_offsets", child_offsets)
            self.register_buffer("geo_sparse_lookup_child_octant_embed", child_octant_embed)
            self.geo_sparse_lookup_attn_scale = float(self.geo_sparse_lookup_child_dim) ** -0.5
            start = max(0, min(num_blocks - 1, self.geo_sparse_lookup_adapter_start_block))
            end = max(start, min(num_blocks - 1, self.geo_sparse_lookup_adapter_end_block))
            self.geo_sparse_lookup_adapters = nn.ModuleDict(
                {
                    str(idx): SparseGeoFeatureAdapterBlock(
                        channels=model_channels,
                        mlp_ratio=self.geo_sparse_lookup_adapter_mlp_ratio,
                    )
                    for idx in range(start, end + 1)
                }
            )
            self.register_buffer(
                "geo_sparse_lookup_block_scales",
                torch.linspace(
                    float(self.geo_sparse_lookup_scale_start),
                    float(self.geo_sparse_lookup_scale_end),
                    steps=num_blocks,
                ),
            )

        self.out_blocks = nn.ModuleList([])
        if io_block_channels is not None:
            for chs, prev_chs in zip(
                reversed(io_block_channels),
                [model_channels] + list(reversed(io_block_channels[1:])),
            ):
                self.out_blocks.append(
                    SparseResBlock3d(
                        prev_chs * 2 if self.use_skip_connection else prev_chs,
                        model_channels,
                        out_channels=chs,
                        upsample=True,
                    )
                )
                self.out_blocks.extend(
                    [
                        SparseResBlock3d(
                            chs * 2 if self.use_skip_connection else chs,
                            model_channels,
                            out_channels=chs,
                        )
                        for _ in range(num_io_res_blocks - 1)
                    ]
                )

        self.out_layer = sp.SparseLinear(
            model_channels if io_block_channels is None else io_block_channels[0],
            out_channels,
        )

        self.initialize_weights()
        if use_fp16:
            self.convert_to_fp16()

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def convert_to_fp16(self) -> None:
        self.input_blocks.apply(convert_module_to_f16)
        self.blocks.apply(convert_module_to_f16)
        self.out_blocks.apply(convert_module_to_f16)
        if self.use_geo_adapter:
            self.geo_ctrl_adapters.apply(convert_module_to_f16)
            convert_module_to_f16(self.geo_proj)
            convert_module_to_f16(self.geo_pos_embedder)
            if hasattr(self, "geo_global_ctrl_adapters"):
                self.geo_global_ctrl_adapters.apply(convert_module_to_f16)
            if hasattr(self, "geo_router_global_summarizer"):
                self.geo_router_global_summarizer.apply(convert_module_to_f16)
            if hasattr(self, "geo_router_global_queries"):
                self.geo_router_global_queries.data = self.geo_router_global_queries.data.half()
        if self.use_sparse_geo_lookup_adapter:
            self.geo_sparse_pyramid.apply(convert_module_to_f16)
            convert_module_to_f16(self.geo_sparse_lookup_proj)
            convert_module_to_f16(self.geo_sparse_lookup_query_norm)
            convert_module_to_f16(self.geo_sparse_lookup_query_proj)
            convert_module_to_f16(self.geo_sparse_lookup_child_key)
            convert_module_to_f16(self.geo_sparse_lookup_child_value)
            self.geo_sparse_lookup_adapters.apply(convert_module_to_f16)

    def convert_to_fp32(self) -> None:
        self.input_blocks.apply(convert_module_to_f32)
        self.blocks.apply(convert_module_to_f32)
        self.out_blocks.apply(convert_module_to_f32)
        if self.use_geo_adapter:
            self.geo_ctrl_adapters.apply(convert_module_to_f32)
            convert_module_to_f32(self.geo_proj)
            convert_module_to_f32(self.geo_pos_embedder)
            if hasattr(self, "geo_global_ctrl_adapters"):
                self.geo_global_ctrl_adapters.apply(convert_module_to_f32)
            if hasattr(self, "geo_router_global_summarizer"):
                self.geo_router_global_summarizer.apply(convert_module_to_f32)
            if hasattr(self, "geo_router_global_queries"):
                self.geo_router_global_queries.data = self.geo_router_global_queries.data.float()
        if self.use_sparse_geo_lookup_adapter:
            self.geo_sparse_pyramid.apply(convert_module_to_f32)
            convert_module_to_f32(self.geo_sparse_lookup_proj)
            convert_module_to_f32(self.geo_sparse_lookup_query_norm)
            convert_module_to_f32(self.geo_sparse_lookup_query_proj)
            convert_module_to_f32(self.geo_sparse_lookup_child_key)
            convert_module_to_f32(self.geo_sparse_lookup_child_value)
            self.geo_sparse_lookup_adapters.apply(convert_module_to_f32)

    @staticmethod
    def _resolve_geo_pos_scale(
        pos: torch.Tensor,
        pos_scale: Optional[torch.Tensor],
        fallback_scale: float,
    ) -> torch.Tensor:
        if pos_scale is None:
            return (pos + 0.5) * fallback_scale

        if not torch.is_tensor(pos_scale):
            pos_scale = torch.tensor(pos_scale, device=pos.device, dtype=pos.dtype)
        pos_scale = pos_scale.to(device=pos.device, dtype=pos.dtype)

        if pos_scale.ndim == 0:
            pos_scale = pos_scale.unsqueeze(0).expand(pos.shape[0])
        elif pos_scale.ndim > 1:
            pos_scale = pos_scale.view(pos_scale.shape[0])

        return (pos + 0.5) * pos_scale.view(-1, 1, 1)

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

    def _build_geo_router_paths(
        self,
        h: sp.SparseTensor,
        geo_tokens: Optional[dict],
    ) -> Tuple[List[Tuple[Optional[object], Optional[object]]], Optional[torch.Tensor]]:
        self._last_geo_router_stats = {}
        if not (self.use_geo_adapter and self.use_geo_router and geo_tokens is not None):
            return [], None

        query_resolution = int(self.resolution // self.patch_size)
        q_batch = h.coords[:, 0].long()
        q_pos_unit = (h.coords[:, 1:].float() + 0.5) / float(query_resolution)

        shifts = [0]
        if self.geo_router_shifted_windows and self.geo_router_region_side > 1:
            shifts.append(max(1, self.geo_router_region_side // 2))

        geo_context = build_geo_router_context(
            geo_tokens=geo_tokens,
            geo_proj=self.geo_proj,
            geo_pos_embedder=self.geo_pos_embedder,
            dtype=self.dtype,
            query_resolution=query_resolution,
            region_side=int(self.geo_router_region_side),
            num_global_tokens=int(self.geo_router_num_global_summary_tokens),
            region_shift=0,
        )
        if geo_context is None:
            return [], None

        summary_tokens, summary_stats = self._build_global_summary_tokens(geo_context)
        paths = []
        all_stats = []
        for shift in shifts:
            query_plan = build_query_region_plan(
                q_batch=q_batch,
                q_pos_unit=q_pos_unit,
                query_resolution=query_resolution,
                region_side=int(self.geo_router_region_side),
                region_shift=int(shift),
            )
            route_plan = build_geo_route_plan(
                query_plan=query_plan,
                geo_context=geo_context,
                local_k=int(self.geo_router_local_k),
                use_multi_anchor=self.geo_router_use_multi_anchor,
            )
            path_stats = {"geo_router_shift": float(shift)}
            path_stats.update(summary_stats)
            if geo_context is not None:
                path_stats.update({k: float(v) for k, v in geo_context.stats.items()})
            if route_plan is not None:
                path_stats.update({k: float(v) for k, v in route_plan.stats.items()})
            all_stats.append(path_stats)
            paths.append((geo_context, route_plan))

        if all_stats:
            merged = {}
            keys = set().union(*(stats.keys() for stats in all_stats))
            for key in keys:
                vals = [float(stats[key]) for stats in all_stats if key in stats]
                if vals:
                    merged[key] = float(sum(vals) / len(vals))
            merged["geo_router_num_paths"] = float(len(all_stats))
            self._last_geo_router_stats = merged
        return paths, summary_tokens

    def _build_global_summary_tokens(self, geo_context) -> Tuple[Optional[torch.Tensor], Dict[str, float]]:
        if not hasattr(self, "geo_router_global_summarizer") or self.geo_router_num_global_summary_tokens <= 0:
            return None, {}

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

        summary_tokens = torch.cat(summary_list, dim=0) if summary_list else None
        return summary_tokens, {
            "geo_router_global_summary_tokens": float(self.geo_router_num_global_summary_tokens),
        }

    def _sparse_global_summary_delta(
        self,
        q_feats: torch.Tensor,
        q_batch: torch.Tensor,
        summary_tokens: Optional[torch.Tensor],
        adapter: GeoControlAdapterBlock,
    ) -> torch.Tensor:
        if summary_tokens is None or summary_tokens.numel() == 0:
            return torch.zeros_like(q_feats)

        out = torch.zeros_like(q_feats)
        batch_size = int(summary_tokens.shape[0])
        ctx_mask = torch.ones((1, summary_tokens.shape[1]), dtype=torch.bool, device=summary_tokens.device)
        for batch_idx in range(batch_size):
            q_ids = torch.nonzero(q_batch == batch_idx, as_tuple=False).flatten()
            if q_ids.numel() == 0:
                continue
            delta = self._cross_attn_masked(
                q_input=q_feats[q_ids].unsqueeze(0),
                ctx=summary_tokens[batch_idx : batch_idx + 1],
                ctx_mask=ctx_mask,
                attn=adapter.attn,
                norm=adapter.norm,
            )[0]
            delta = adapter.refine(delta)
            out[q_ids] = delta
        return out

    def _build_geo_context(self, geo_tokens: Optional[dict]) -> Optional[sp.SparseTensor]:
        if not self.use_geo_adapter or geo_tokens is None:
            return None

        feats = geo_tokens.get("feats")
        pos = geo_tokens.get("pos")
        if feats is None or pos is None:
            return None

        mask = geo_tokens.get("mask")
        if mask is None:
            mask = torch.ones(feats.shape[:2], dtype=torch.bool, device=feats.device)
        else:
            mask = mask.bool()
        if mask.ndim != 2:
            raise ValueError(f"geo_tokens['mask'] must be [B, N], got {tuple(mask.shape)}")

        if feats.ndim != 3 or pos.ndim != 3:
            raise ValueError(
                f"geo token feats/pos must be [B, N, C] and [B, N, 3], got {tuple(feats.shape)} and {tuple(pos.shape)}"
            )

        # Keep one zero token per batch item so sparse attention never sees an empty context.
        empty_rows = ~mask.any(dim=1)
        if bool(empty_rows.any()):
            if feats.shape[1] == 0:
                return None
            feats = feats.clone()
            pos = pos.clone()
            mask = mask.clone()
            mask[empty_rows, 0] = True
            feats[empty_rows, 0] = 0
            pos[empty_rows, 0] = 0

        geo_ctx = self.geo_proj(feats.type(self.dtype))
        pos_scaled = self._resolve_geo_pos_scale(
            pos=pos,
            pos_scale=geo_tokens.get("pos_scale"),
            fallback_scale=float(self.resolution // self.patch_size),
        )
        pos_emb = self.geo_pos_embedder(pos_scaled.reshape(-1, pos_scaled.shape[-1])).reshape_as(geo_ctx)
        geo_ctx = (geo_ctx + pos_emb.type(self.dtype)) * mask.unsqueeze(-1).type(self.dtype)

        valid = mask.nonzero(as_tuple=False)
        if valid.numel() == 0:
            return None

        batch_index = valid[:, 0].int()
        token_index = valid[:, 1]
        local_index = (mask.int().cumsum(dim=1) - 1)[batch_index, token_index].int()

        coords = torch.stack(
            [
                batch_index,
                local_index,
                torch.zeros_like(local_index),
                torch.zeros_like(local_index),
            ],
            dim=1,
        )
        feats_compact = geo_ctx[batch_index.long(), token_index.long()]
        return sp.SparseTensor(feats=feats_compact, coords=coords)


    def _query_gated_child_readout(
        self,
        query_feats: torch.Tensor,
        feat64_children: torch.Tensor,
        present64_children: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        child_pull = torch.zeros(
            (feat64_children.shape[0], feat64_children.shape[-1]),
            device=feat64_children.device,
            dtype=feat64_children.dtype,
        )
        stats = {
            "geo_sparse_slat_child_attn_entropy": 0.0,
            "geo_sparse_slat_child_weight_max": 0.0,
            "geo_sparse_slat_child_active_count": 0.0,
            "geo_sparse_slat_child_weight_sum_mean": 0.0,
            "geo_sparse_slat_child_weight_sum_error_max": 0.0,
        }
        if feat64_children.shape[0] == 0:
            return child_pull, stats

        child_active = present64_children.float().sum(dim=1)
        if child_active.numel() > 0:
            stats["geo_sparse_slat_child_active_count"] = float(child_active.mean().item())

        if self.geo_sparse_lookup_readout_mode == "pooled_v1":
            present64_f = present64_children.unsqueeze(-1).to(feat64_children.dtype)
            feat64_sum = (feat64_children * present64_f).sum(dim=1)
            feat64_count = present64_f.sum(dim=1).clamp_min(1.0)
            child_pull = feat64_sum / feat64_count
            return child_pull, stats

        query = self.geo_sparse_lookup_query_proj(
            self.geo_sparse_lookup_query_norm(query_feats).type(self.dtype)
        ).type(feat64_children.dtype)
        child_keys = self.geo_sparse_lookup_child_key(feat64_children).type(feat64_children.dtype)
        child_values = self.geo_sparse_lookup_child_value(feat64_children).type(feat64_children.dtype)
        child_keys = child_keys + self.geo_sparse_lookup_child_octant_embed.to(
            device=feat64_children.device,
            dtype=feat64_children.dtype,
        ).unsqueeze(0)
        logits = (query.unsqueeze(1) * child_keys).sum(dim=-1) * float(self.geo_sparse_lookup_attn_scale)

        attn = torch.zeros(
            (feat64_children.shape[0], feat64_children.shape[1]),
            device=feat64_children.device,
            dtype=torch.float32,
        )
        has_child = present64_children.any(dim=1)
        if bool(has_child.any().item()):
            valid_logits = logits[has_child].float().masked_fill(~present64_children[has_child], float("-inf"))
            valid_attn = torch.softmax(valid_logits, dim=1)
            valid_attn = torch.where(
                present64_children[has_child],
                valid_attn,
                torch.zeros_like(valid_attn),
            )
            valid_sums = valid_attn.sum(dim=1, keepdim=True)
            valid_attn = torch.where(
                valid_sums > 0,
                valid_attn / valid_sums.clamp_min(1e-8),
                torch.zeros_like(valid_attn),
            )
            attn[has_child] = valid_attn

        child_pull = (attn.to(feat64_children.dtype).unsqueeze(-1) * child_values).sum(dim=1)

        attn_float = attn
        attn_sums = attn_float.sum(dim=1)
        if bool(has_child.any().item()):
            valid_attn = attn_float[has_child].clamp_min(1e-8)
            entropy = -(valid_attn * valid_attn.log()).sum(dim=1)
            stats["geo_sparse_slat_child_attn_entropy"] = float(entropy.mean().item())
            stats["geo_sparse_slat_child_weight_max"] = float(attn_float[has_child].max(dim=1).values.mean().item())
            stats["geo_sparse_slat_child_weight_sum_mean"] = float(attn_sums[has_child].mean().item())
            stats["geo_sparse_slat_child_weight_sum_error_max"] = float((attn_sums[has_child] - 1.0).abs().max().item())
        return child_pull, stats

    def _build_geo_sparse_lookup_embedding(
        self,
        h: sp.SparseTensor,
        geo_sparse_memory: Optional[dict],
    ) -> Optional[torch.Tensor]:
        self._last_geo_sparse_stats = {}
        if not self.use_sparse_geo_lookup_adapter or geo_sparse_memory is None:
            return None

        t_total = time.perf_counter()
        sparse_input, stats, batch_size = build_geo_sparse_pyramid_input(
            geo_sparse_memory,
            device=h.device,
            dtype=self.dtype,
            use_hermite=self.geo_sparse_use_hermite,
        )
        feat_assemble_s = float(time.perf_counter() - t_total)
        if sparse_input is None:
            self._last_geo_sparse_stats = {
                **stats,
                "geo_sparse_feat_assemble_s": feat_assemble_s,
                "geo_sparse_backbone_s": 0.0,
                "geo_sparse_exact_readout_s": 0.0,
                "geo_sparse_embed_total_s": float(time.perf_counter() - t_total),
                "geo_sparse_query_count": float(h.feats.shape[0]),
            }
            return torch.zeros_like(h.feats)

        t_backbone = time.perf_counter()
        pyramid_outputs = self.geo_sparse_pyramid(sparse_input)
        backbone_s = float(time.perf_counter() - t_backbone)

        q_batch = torch.unique(h.coords[:, 0].long(), sorted=True, return_inverse=True)[1]
        q_coords = h.coords[:, 1:].long()
        query_resolution = int(self.geo_sparse_slat_query_resolution)

        t_readout = time.perf_counter()
        feat32, present32 = exact_readout_from_sparse_level(
            pyramid_outputs[32],
            batch_idx=q_batch,
            query_coords=q_coords,
            target_resolution=query_resolution,
            source_resolution=32,
        )
        feat16, present16 = exact_readout_from_sparse_level(
            pyramid_outputs[16],
            batch_idx=q_batch,
            query_coords=q_coords,
            target_resolution=query_resolution,
            source_resolution=16,
        )

        child_offsets = self.geo_sparse_lookup_child_offsets.to(device=h.device, dtype=torch.long)
        child_coords = q_coords[:, None, :] * 2 + child_offsets[None, :, :]
        child_batch = q_batch[:, None].expand(-1, child_offsets.shape[0])
        feat64_children, present64_children = exact_readout_from_sparse_level(
            pyramid_outputs[64],
            batch_idx=child_batch.reshape(-1),
            query_coords=child_coords.reshape(-1, 3),
            target_resolution=64,
            source_resolution=64,
        )
        feat64_children = feat64_children.view(q_coords.shape[0], 8, -1)
        present64_children = present64_children.view(q_coords.shape[0], 8)
        child_pull, child_stats = self._query_gated_child_readout(h.feats, feat64_children, present64_children)
        feat64_masked = feat64_children.masked_fill(~present64_children.unsqueeze(-1), float("-inf"))
        feat64_max = feat64_masked.amax(dim=1)
        feat64_max = torch.where(
            present64_children.any(dim=1, keepdim=True),
            feat64_max,
            torch.zeros_like(feat64_max),
        )
        child_fill = (present64_children.float().mean(dim=1, keepdim=True)).to(feat64_children.dtype)

        readout_s = float(time.perf_counter() - t_readout)
        dense = torch.cat([child_pull, feat64_max, feat32, feat16, child_fill], dim=-1)
        geo_emb = self.geo_sparse_lookup_proj(dense).type(self.dtype)

        stats.update(
            {
                "geo_sparse_feat_assemble_s": feat_assemble_s,
                "geo_sparse_backbone_s": backbone_s,
                "geo_sparse_exact_readout_s": readout_s,
                "geo_sparse_embed_total_s": float(time.perf_counter() - t_total),
                "geo_sparse_query_count": float(q_coords.shape[0]),
                "geo_sparse_slat_readout32_hit_rate": float(present32.float().mean().item()) if present32.numel() > 0 else 0.0,
                "geo_sparse_slat_readout16_hit_rate": float(present16.float().mean().item()) if present16.numel() > 0 else 0.0,
                "geo_sparse_slat_readout64_child_hit_rate": float(present64_children.float().mean().item()) if present64_children.numel() > 0 else 0.0,
                "geo_sparse_slat_readout64_any_child_rate": float(present64_children.any(dim=1).float().mean().item()) if present64_children.numel() > 0 else 0.0,
                "geo_sparse_lookup_readout_mode_query_gated_v1": 1.0 if self.geo_sparse_lookup_readout_mode == "query_gated_v1" else 0.0,
            }
        )
        stats.update(child_stats)
        for level, tensor in pyramid_outputs.items():
            stats[f"geo_sparse_level_{level}_active_cells_per_batch"] = float(tensor.coords.shape[0]) / max(1, batch_size)
            stats[f"geo_sparse_level_{level}_nonempty_rate"] = float(tensor.coords.shape[0]) / float(
                max(1, batch_size * (int(level) ** 3))
            )
        self._last_geo_sparse_stats = stats
        return geo_emb

    def initialize_weights(self) -> None:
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

        if self.use_geo_adapter and self.use_geo_router:
            for adapter in self.geo_ctrl_adapters:
                adapter.zero_init()
            for adapter in self.geo_global_ctrl_adapters:
                adapter.zero_init()
            nn.init.normal_(self.geo_router_global_queries, std=0.02)

    def forward(
        self,
        x: sp.SparseTensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        geo_tokens: Optional[dict] = None,
        geo_sparse_memory: Optional[dict] = None,
    ) -> sp.SparseTensor:
        h = self.input_layer(x).type(self.dtype)
        t_emb = self.t_embedder(t)
        if self.share_mod:
            t_emb = self.adaLN_modulation(t_emb)
        t_emb = t_emb.type(self.dtype)
        cond = cond.type(self.dtype)

        skips = []
        for block in self.input_blocks:
            h = block(h, t_emb)
            skips.append(h.feats)

        geo_context = None
        geo_router_paths: List[Tuple[Optional[object], Optional[object]]] = []
        geo_router_summary_tokens: Optional[torch.Tensor] = None
        geo_sparse_lookup_emb: Optional[torch.Tensor] = None
        if self.use_geo_adapter and geo_tokens is not None:
            if self.use_geo_router:
                geo_router_paths, geo_router_summary_tokens = self._build_geo_router_paths(h, geo_tokens)
            else:
                geo_context = self._build_geo_context(geo_tokens)
        if self.use_sparse_geo_lookup_adapter and geo_sparse_memory is not None:
            geo_sparse_lookup_emb = self._build_geo_sparse_lookup_embedding(h, geo_sparse_memory)

        if self.pe_mode == "ape":
            h = h + self.pos_embedder(h.coords[:, 1:]).type(self.dtype)
        geo_router_attn_total_s = 0.0
        geo_router_global_attn_total_s = 0.0
        for idx, block in enumerate(self.blocks):
            h = block(h, t_emb, cond)
            if geo_context is not None:
                h = h + self.geo_ctrl_adapters[idx](h, geo_context)
            elif len(geo_router_paths) > 0:
                local_adapter = self.geo_ctrl_adapters[idx]
                geo_context_local, route_plan = geo_router_paths[idx % len(geo_router_paths)]
                local_scale = float(self.geo_router_local_block_scales[idx].item())
                global_scale = float(self.geo_router_global_block_scales[idx].item())
                t_local = time.perf_counter()
                local_delta, _ = routed_geo_cross_attention(
                    q_input=local_adapter.norm(h.feats),
                    route_plan=route_plan,
                    geo_context=geo_context_local,
                    attn=local_adapter.attn,
                )
                local_delta = local_adapter.refine(local_delta)
                h = h + h.replace(local_adapter.zero_out(local_delta) * local_scale)
                geo_router_attn_total_s += float(time.perf_counter() - t_local)

                if geo_router_summary_tokens is not None:
                    global_adapter = self.geo_global_ctrl_adapters[idx]
                    t_global = time.perf_counter()
                    global_delta = self._sparse_global_summary_delta(
                        q_feats=h.feats,
                        q_batch=h.coords[:, 0].long(),
                        summary_tokens=geo_router_summary_tokens,
                        adapter=global_adapter,
                    )
                    h = h + h.replace(global_adapter.zero_out(global_delta) * global_scale)
                    geo_router_global_attn_total_s += float(time.perf_counter() - t_global)
            if geo_sparse_lookup_emb is not None and hasattr(self, "geo_sparse_lookup_adapters"):
                block_key = str(idx)
                if block_key in self.geo_sparse_lookup_adapters:
                    sparse_delta = self.geo_sparse_lookup_adapters[block_key](h, geo_sparse_lookup_emb)
                    block_scale = float(self.geo_sparse_lookup_block_scales[idx].item())
                    h = h + h.replace(sparse_delta.feats * block_scale)

        if geo_router_attn_total_s > 0.0:
            self._last_geo_router_stats["geo_router_attn_total_s"] = float(geo_router_attn_total_s)
        if geo_router_global_attn_total_s > 0.0:
            self._last_geo_router_stats["geo_router_global_attn_total_s"] = float(geo_router_global_attn_total_s)

        for block, skip in zip(self.out_blocks, reversed(skips)):
            if self.use_skip_connection:
                h = block(h.replace(torch.cat([h.feats, skip], dim=1)), t_emb)
            else:
                h = block(h, t_emb)

        h = h.replace(F.layer_norm(h.feats, h.feats.shape[-1:]))
        h = self.out_layer(h.type(x.dtype))
        return h


class ElasticSLatFlowModel(SparseTransformerElasticMixin, SLatFlowModel):
    """SLat Flow Model with elastic memory management."""

    pass
