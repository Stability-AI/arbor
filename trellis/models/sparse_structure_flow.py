from typing import *

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..modules import sparse as sp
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
from ..utils.geo_sparse_lookup import lookup_geo_sparse_samples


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
    """Control style adapter block with zero initialized output projection.

    The cross attention path can learn freely, but the residual injected into the
    frozen backbone starts at exact zero via zero_out.
    """

    def __init__(
        self,
        channels: int,
        num_heads: int,
        qk_rms_norm_cross: bool,
        mlp_ratio: float = 2.0,
    ):
        super().__init__()
        from ..modules.attention import MultiHeadAttention
        from ..modules.norm import LayerNorm32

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
    """Learned global summary queries over all raw geo tokens once per forward."""

    def __init__(
        self,
        channels: int,
        num_heads: int,
        qk_rms_norm_cross: bool,
    ):
        super().__init__()
        from ..modules.attention import MultiHeadAttention
        from ..modules.norm import LayerNorm32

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


class GeoQueryFieldAdapterBlock(nn.Module):
    """Per-query zero-init adapter driven by pooled geometry fields."""

    def __init__(
        self,
        channels: int,
        mlp_ratio: float = 2.0,
    ):
        super().__init__()
        from ..modules.norm import LayerNorm32

        hidden_channels = max(channels, int(channels * float(mlp_ratio)))
        self.hidden_norm = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.field_norm = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(channels * 2, hidden_channels, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_channels, channels, bias=True),
        )
        self.zero_out = nn.Linear(channels, channels)

    def forward(self, h: torch.Tensor, field_emb: torch.Tensor) -> torch.Tensor:
        delta = self.mlp(
            torch.cat([self.hidden_norm(h), self.field_norm(field_emb)], dim=-1)
        )
        return delta.type(h.dtype)

    def zero_init(self) -> None:
        nn.init.constant_(self.zero_out.weight, 0)
        nn.init.constant_(self.zero_out.bias, 0)


def _pick_sparse_num_groups(channels: int) -> int:
    for groups in (32, 16, 8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class SparseGeoPyramidResidualBlock(nn.Module):
    def __init__(self, channels: int, *, resolution: int):
        super().__init__()
        groups = _pick_sparse_num_groups(channels)
        self.in_layers = nn.Sequential(
            sp.SparseGroupNorm32(groups, channels),
            sp.SparseSiLU(),
            sp.SparseConv3d(channels, channels, 3, indice_key=f"geo_pyr_res_{resolution}_0"),
        )
        self.out_layers = nn.Sequential(
            sp.SparseGroupNorm32(groups, channels),
            sp.SparseSiLU(),
            sp.SparseConv3d(channels, channels, 3, indice_key=f"geo_pyr_res_{resolution}_1"),
        )

    def forward(self, x: sp.SparseTensor) -> sp.SparseTensor:
        return self.out_layers(self.in_layers(x)) + x


class SparseGeoPyramidStage(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, *, in_resolution: int, out_resolution: int):
        super().__init__()
        self.out_resolution = int(out_resolution)
        self.down = nn.Sequential(
            sp.SparseGroupNorm32(_pick_sparse_num_groups(in_channels), in_channels),
            sp.SparseSiLU(),
            sp.SparseConv3d(
                in_channels,
                out_channels,
                2,
                stride=2,
                padding=0,
                indice_key=f"geo_pyr_down_{in_resolution}_{out_resolution}",
            ),
        )
        self.block = SparseGeoPyramidResidualBlock(out_channels, resolution=out_resolution)

    def forward(self, x: sp.SparseTensor) -> sp.SparseTensor:
        return self.block(self.down(x))


class SparseGeoPyramidEncoder(nn.Module):
    def __init__(
        self,
        input_channels: int,
        *,
        output_levels: Sequence[int],
    ):
        super().__init__()
        self.output_levels = tuple(int(level) for level in output_levels)
        self.channels_by_level = {
            512: 32,
            256: 48,
            128: 64,
            64: 96,
            32: 128,
            16: 128,
        }
        self.stem = nn.Sequential(
            sp.SparseConv3d(input_channels, self.channels_by_level[512], 3, indice_key="geo_pyr_stem_512"),
            sp.SparseGroupNorm32(_pick_sparse_num_groups(self.channels_by_level[512]), self.channels_by_level[512]),
            sp.SparseSiLU(),
            SparseGeoPyramidResidualBlock(self.channels_by_level[512], resolution=512),
        )
        self.stages = nn.ModuleList(
            [
                SparseGeoPyramidStage(32, 48, in_resolution=512, out_resolution=256),
                SparseGeoPyramidStage(48, 64, in_resolution=256, out_resolution=128),
                SparseGeoPyramidStage(64, 96, in_resolution=128, out_resolution=64),
                SparseGeoPyramidStage(96, 128, in_resolution=64, out_resolution=32),
                SparseGeoPyramidStage(128, 128, in_resolution=32, out_resolution=16),
            ]
        )

    def forward(self, x: sp.SparseTensor) -> Dict[int, sp.SparseTensor]:
        outputs: Dict[int, sp.SparseTensor] = {}
        h = self.stem(x)
        if 512 in self.output_levels:
            outputs[512] = h
        current_resolution = 512
        for stage in self.stages:
            h = stage(h)
            current_resolution = stage.out_resolution
            if current_resolution in self.output_levels:
                outputs[current_resolution] = h
        return outputs


class SparseStructureFlowModel(nn.Module):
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
        geo_semantic_mode: str = "legacy_paint",
        joint_grounding_start_block: int = 0,
        joint_grounding_end_block: Optional[int] = None,
        joint_grounding_scale_start: float = 1.0,
        joint_grounding_scale_end: float = 1.0,
        use_geo_router: bool = False,
        use_geo_query_field_adapter: bool = False,
        geo_query_field_dim: int = 5,
        geo_query_field_adapter_mlp_ratio: float = 2.0,
        geo_query_field_adapter_start_block: int = 4,
        geo_query_field_adapter_end_block: int = 11,
        geo_query_field_scale_start: float = 0.6,
        geo_query_field_scale_end: float = 1.2,
        use_sparse_geo_lookup_adapter: bool = False,
        geo_sparse_lookup_resolution: int = 512,
        geo_sparse_lookup_mode: str = "probe",
        geo_sparse_encoder_mode: str = "pooled_bucket",
        geo_sparse_use_hermite: bool = True,
        geo_sparse_output_levels: Optional[Sequence[int]] = None,
        geo_sparse_ss_source_level: int = 16,
        geo_sparse_lookup_subgrid: int = 4,
        geo_sparse_lookup_window_cells: float = 2.0,
        geo_sparse_lookup_adapter_mlp_ratio: float = 2.0,
        geo_sparse_lookup_adapter_start_block: int = 4,
        geo_sparse_lookup_adapter_end_block: int = 11,
        geo_router_region_side: int = 4,
        geo_router_grid_resolution: int = 8,
        geo_router_neighbor_radius: int = 1,
        geo_router_num_global_tokens: int = 16,
        geo_router_local_k: int = 2048,
        geo_router_num_global_summary_tokens: Optional[int] = None,
        geo_router_use_multi_anchor: bool = True,
        geo_router_local_scale_start: float = 0.8,
        geo_router_local_scale_end: float = 1.2,
        geo_router_global_scale_start: float = 1.2,
        geo_router_global_scale_end: float = 0.8,
        geo_router_shifted_windows: bool = False,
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
        self.joint_grounding_start_block = int(joint_grounding_start_block)
        self.joint_grounding_end_block = num_blocks - 1 if joint_grounding_end_block is None else int(joint_grounding_end_block)
        self.joint_grounding_scale_start = float(joint_grounding_scale_start)
        self.joint_grounding_scale_end = float(joint_grounding_scale_end)
        self.use_geo_query_field_adapter = bool(use_geo_query_field_adapter)
        self.geo_query_field_dim = int(geo_query_field_dim)
        self.geo_query_field_adapter_mlp_ratio = float(geo_query_field_adapter_mlp_ratio)
        self.geo_query_field_adapter_start_block = int(geo_query_field_adapter_start_block)
        self.geo_query_field_adapter_end_block = int(geo_query_field_adapter_end_block)
        self.use_sparse_geo_lookup_adapter = bool(use_sparse_geo_lookup_adapter)
        self.geo_sparse_lookup_resolution = int(geo_sparse_lookup_resolution)
        self.geo_sparse_lookup_mode = str(geo_sparse_lookup_mode).strip().lower()
        self.geo_sparse_encoder_mode = str(geo_sparse_encoder_mode).strip().lower()
        if self.geo_sparse_encoder_mode not in {"pooled_bucket", "pyramid_v1"}:
            raise ValueError(
                f"Unsupported geo_sparse_encoder_mode '{geo_sparse_encoder_mode}'. Expected 'pooled_bucket' or 'pyramid_v1'."
            )
        self.geo_sparse_use_hermite = bool(geo_sparse_use_hermite)
        output_levels = (64, 32, 16) if geo_sparse_output_levels is None else tuple(int(level) for level in geo_sparse_output_levels)
        output_levels = tuple(sorted(set(output_levels + (int(geo_sparse_ss_source_level),)), reverse=True))
        self.geo_sparse_output_levels = output_levels
        self.geo_sparse_ss_source_level = int(geo_sparse_ss_source_level)
        self.geo_sparse_lookup_subgrid = int(geo_sparse_lookup_subgrid)
        self.geo_sparse_lookup_window_cells = float(geo_sparse_lookup_window_cells)
        self.geo_sparse_lookup_adapter_mlp_ratio = float(geo_sparse_lookup_adapter_mlp_ratio)
        self.geo_sparse_lookup_adapter_start_block = int(geo_sparse_lookup_adapter_start_block)
        self.geo_sparse_lookup_adapter_end_block = int(geo_sparse_lookup_adapter_end_block)
        self.use_geo_router = bool(use_geo_router)
        self.geo_router_region_side = int(geo_router_region_side)
        self.geo_router_grid_resolution = int(geo_router_grid_resolution)
        self.geo_router_neighbor_radius = int(geo_router_neighbor_radius)
        self.geo_router_local_k = int(geo_router_local_k)
        self.geo_router_num_global_summary_tokens = int(
            geo_router_num_global_summary_tokens
            if geo_router_num_global_summary_tokens is not None
            else geo_router_num_global_tokens
        )
        self.geo_router_use_multi_anchor = bool(geo_router_use_multi_anchor)
        self.geo_router_local_scale_start = float(geo_router_local_scale_start)
        self.geo_router_local_scale_end = float(geo_router_local_scale_end)
        self.geo_router_global_scale_start = float(geo_router_global_scale_start)
        self.geo_router_global_scale_end = float(geo_router_global_scale_end)
        self.geo_router_num_global_tokens = int(self.geo_router_num_global_summary_tokens)
        self.geo_router_shifted_windows = bool(geo_router_shifted_windows)
        if self.geo_semantic_mode not in {"legacy_paint", "part_tokens"}:
            raise ValueError(
                f"Unsupported geo_semantic_mode '{geo_semantic_mode}'. Expected 'legacy_paint' or 'part_tokens'."
            )
        if self.use_joint_grounding_adapter and not (self.use_geo_adapter and self.use_geo_router):
            raise ValueError(
                "use_joint_grounding_adapter currently requires use_geo_adapter=true and use_geo_router=true"
            )
        self._last_geo_router_stats = {}
        self._last_geo_sparse_stats = {}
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
            if self.use_geo_token_semantics and self.geo_semantic_mode == "legacy_paint":
                self.geo_token_semantic_proj = nn.Linear(self.geo_token_semantic_dim, geo_feat_dim)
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
            if self.use_joint_grounding_adapter:
                self.grounding_type_embed = nn.Embedding(3, model_channels)
                if self.use_geo_token_semantics and self.geo_semantic_mode == "part_tokens":
                    self.semantic_part_geo_proj = nn.Linear(model_channels, model_channels)
                    self.semantic_part_conf_proj = nn.Sequential(
                        nn.Linear(1, model_channels, bias=True),
                        nn.SiLU(),
                        nn.Linear(model_channels, model_channels, bias=True),
                    )
                    self.semantic_part_token_norm = LayerNorm32(model_channels, elementwise_affine=True, eps=1e-6)
                if self.use_geo_router and self.geo_router_num_global_summary_tokens > 0:
                    self.geo_router_global_queries = nn.Parameter(
                        torch.zeros(self.geo_router_num_global_summary_tokens, model_channels)
                    )
                    self.geo_router_global_summarizer = GeoGlobalSummaryBlock(
                        channels=model_channels,
                        num_heads=self.num_heads,
                        qk_rms_norm_cross=self.qk_rms_norm_cross,
                    )
                block_scales = torch.zeros(num_blocks, dtype=torch.float32)
                start = max(0, min(num_blocks - 1, self.joint_grounding_start_block))
                end = max(start, min(num_blocks - 1, self.joint_grounding_end_block))
                block_scales[start : end + 1] = torch.linspace(
                    float(self.joint_grounding_scale_start),
                    float(self.joint_grounding_scale_end),
                    steps=(end - start + 1),
                )
                self.register_buffer(
                    "geo_joint_block_scales",
                    block_scales,
                )
            elif self.use_geo_router and self.geo_router_num_global_summary_tokens > 0:
                self.geo_global_ctrl_adapters = nn.ModuleList(
                    [
                        GeoControlAdapterBlock(
                            channels=model_channels,
                            num_heads=self.num_heads,
                            qk_rms_norm_cross=self.qk_rms_norm_cross,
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

        if self.use_geo_query_field_adapter:
            self.geo_query_field_proj = nn.Linear(self.geo_query_field_dim, model_channels)
            block_scales = torch.zeros(num_blocks, dtype=torch.float32)
            start = max(0, min(num_blocks - 1, self.geo_query_field_adapter_start_block))
            end = max(start, min(num_blocks - 1, self.geo_query_field_adapter_end_block))
            active_blocks = range(start, end + 1)
            self.geo_query_field_adapters = nn.ModuleDict(
                {
                    str(block_idx): GeoQueryFieldAdapterBlock(
                        channels=model_channels,
                        mlp_ratio=self.geo_query_field_adapter_mlp_ratio,
                    )
                    for block_idx in active_blocks
                }
            )
            block_scales[start : end + 1] = torch.linspace(
                float(geo_query_field_scale_start),
                float(geo_query_field_scale_end),
                steps=(end - start + 1),
            )
            self.register_buffer("geo_query_field_block_scales", block_scales)

        if self.use_sparse_geo_lookup_adapter:
            if self.geo_sparse_lookup_mode == "exact_bucket" and self.geo_sparse_encoder_mode == "pyramid_v1":
                pyramid_input_dim = 13 if self.geo_sparse_use_hermite else 7
                self.geo_sparse_pyramid = SparseGeoPyramidEncoder(
                    input_channels=pyramid_input_dim,
                    output_levels=self.geo_sparse_output_levels,
                )
                proj_in_dim = int(self.geo_sparse_pyramid.channels_by_level[self.geo_sparse_ss_source_level])
                self.geo_sparse_lookup_proj = nn.Linear(proj_in_dim, model_channels)
            elif self.geo_sparse_lookup_mode == "exact_bucket":
                point_hidden = max(32, model_channels // 24)
                point_feat_dim = 7
                proj_in_dim = point_hidden * 2 + 4
                self.geo_sparse_lookup_point_mlp = nn.Sequential(
                    nn.Linear(point_feat_dim, point_hidden, bias=True),
                    nn.SiLU(),
                    nn.Linear(point_hidden, point_hidden, bias=True),
                    nn.SiLU(),
                )
                self.geo_sparse_lookup_proj = nn.Linear(proj_in_dim, model_channels)
            else:
                point_hidden = max(64, model_channels // 8)
                point_feat_dim = 10
                proj_in_dim = point_hidden * 2
                self.geo_sparse_lookup_point_mlp = nn.Sequential(
                    nn.Linear(point_feat_dim, point_hidden, bias=True),
                    nn.SiLU(),
                    nn.Linear(point_hidden, point_hidden, bias=True),
                    nn.SiLU(),
                )
                self.geo_sparse_lookup_proj = nn.Linear(proj_in_dim, model_channels)
            block_scales = torch.zeros(num_blocks, dtype=torch.float32)
            start = max(0, min(num_blocks - 1, self.geo_sparse_lookup_adapter_start_block))
            end = max(start, min(num_blocks - 1, self.geo_sparse_lookup_adapter_end_block))
            active_blocks = range(start, end + 1)
            self.geo_sparse_lookup_adapters = nn.ModuleDict(
                {
                    str(block_idx): GeoQueryFieldAdapterBlock(
                        channels=model_channels,
                        mlp_ratio=self.geo_sparse_lookup_adapter_mlp_ratio,
                    )
                    for block_idx in active_blocks
                }
            )
            block_scales[start : end + 1] = 1.0
            self.register_buffer("geo_sparse_lookup_block_scales", block_scales)

            if self.geo_sparse_lookup_mode != "exact_bucket":
                query_resolution = int(resolution // patch_size)
                cell_span = float(self.geo_sparse_lookup_resolution) / float(query_resolution)
                query_centers = (router_coords + 0.5) * cell_span - 0.5
                axis = (
                    (torch.arange(self.geo_sparse_lookup_subgrid, dtype=torch.float32) + 0.5)
                    / float(self.geo_sparse_lookup_subgrid)
                    - 0.5
                ) * float(self.geo_sparse_lookup_window_cells) * cell_span
                sample_offsets = torch.meshgrid(axis, axis, axis, indexing="ij")
                sample_offsets = torch.stack(sample_offsets, dim=-1).reshape(-1, 3)
                sample_coords = (query_centers.unsqueeze(1) + sample_offsets.unsqueeze(0)).round()
                sample_coords = sample_coords.clamp(0, self.geo_sparse_lookup_resolution - 1).to(torch.int32)
                rel_denom = max(float(self.geo_sparse_lookup_window_cells) * cell_span * 0.5, 1e-6)
                self.register_buffer("geo_sparse_lookup_query_sample_coords", sample_coords)
                self.register_buffer("geo_sparse_lookup_rel_offsets", sample_offsets / rel_denom)

        self.out_layer = nn.Linear(model_channels, out_channels * patch_size**3)

        self.initialize_weights()
        if use_fp16:
            self.convert_to_fp16()

    @property
    def device(self) -> torch.device:
        """Return model device."""
        return next(self.parameters()).device

    def convert_to_fp16(self) -> None:
        """Convert torso modules to float16."""
        self.blocks.apply(convert_module_to_f16)
        if self.use_geo_adapter:
            self.geo_ctrl_adapters.apply(convert_module_to_f16)
            convert_module_to_f16(self.geo_proj)
            convert_module_to_f16(self.geo_pos_embedder)
            if hasattr(self, "geo_token_semantic_proj"):
                convert_module_to_f16(self.geo_token_semantic_proj)
            if hasattr(self, "semantic_part_geo_proj"):
                convert_module_to_f16(self.semantic_part_geo_proj)
            if hasattr(self, "semantic_part_conf_proj"):
                self.semantic_part_conf_proj.apply(convert_module_to_f16)
            if hasattr(self, "semantic_part_token_norm"):
                convert_module_to_f16(self.semantic_part_token_norm)
            if hasattr(self, "grounding_type_embed"):
                self.grounding_type_embed.weight.data = self.grounding_type_embed.weight.data.half()
            if hasattr(self, "geo_router_global_summarizer"):
                self.geo_router_global_summarizer.apply(convert_module_to_f16)
            if hasattr(self, "geo_global_ctrl_adapters"):
                self.geo_global_ctrl_adapters.apply(convert_module_to_f16)
            if hasattr(self, "geo_router_global_queries"):
                self.geo_router_global_queries.data = self.geo_router_global_queries.data.half()
        if hasattr(self, "geo_query_field_proj"):
            convert_module_to_f16(self.geo_query_field_proj)
        if hasattr(self, "geo_query_field_adapters"):
            self.geo_query_field_adapters.apply(convert_module_to_f16)
        if hasattr(self, "geo_sparse_lookup_point_mlp"):
            self.geo_sparse_lookup_point_mlp.apply(convert_module_to_f16)
        if hasattr(self, "geo_sparse_pyramid"):
            self.geo_sparse_pyramid.apply(convert_module_to_f16)
        if hasattr(self, "geo_sparse_lookup_proj"):
            convert_module_to_f16(self.geo_sparse_lookup_proj)
        if hasattr(self, "geo_sparse_lookup_adapters"):
            self.geo_sparse_lookup_adapters.apply(convert_module_to_f16)

    def convert_to_fp32(self) -> None:
        """Convert torso modules to float32."""
        self.blocks.apply(convert_module_to_f32)
        if self.use_geo_adapter:
            self.geo_ctrl_adapters.apply(convert_module_to_f32)
            convert_module_to_f32(self.geo_proj)
            convert_module_to_f32(self.geo_pos_embedder)
            if hasattr(self, "geo_token_semantic_proj"):
                convert_module_to_f32(self.geo_token_semantic_proj)
            if hasattr(self, "semantic_part_geo_proj"):
                convert_module_to_f32(self.semantic_part_geo_proj)
            if hasattr(self, "semantic_part_conf_proj"):
                self.semantic_part_conf_proj.apply(convert_module_to_f32)
            if hasattr(self, "semantic_part_token_norm"):
                convert_module_to_f32(self.semantic_part_token_norm)
            if hasattr(self, "grounding_type_embed"):
                self.grounding_type_embed.weight.data = self.grounding_type_embed.weight.data.float()
            if hasattr(self, "geo_router_global_summarizer"):
                self.geo_router_global_summarizer.apply(convert_module_to_f32)
            if hasattr(self, "geo_global_ctrl_adapters"):
                self.geo_global_ctrl_adapters.apply(convert_module_to_f32)
            if hasattr(self, "geo_router_global_queries"):
                self.geo_router_global_queries.data = self.geo_router_global_queries.data.float()
        if hasattr(self, "geo_query_field_proj"):
            convert_module_to_f32(self.geo_query_field_proj)
        if hasattr(self, "geo_query_field_adapters"):
            self.geo_query_field_adapters.apply(convert_module_to_f32)
        if hasattr(self, "geo_sparse_lookup_point_mlp"):
            self.geo_sparse_lookup_point_mlp.apply(convert_module_to_f32)
        if hasattr(self, "geo_sparse_pyramid"):
            self.geo_sparse_pyramid.apply(convert_module_to_f32)
        if hasattr(self, "geo_sparse_lookup_proj"):
            convert_module_to_f32(self.geo_sparse_lookup_proj)
        if hasattr(self, "geo_sparse_lookup_adapters"):
            self.geo_sparse_lookup_adapters.apply(convert_module_to_f32)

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

    @staticmethod
    def _geo_cross_attn_masked(
        adapter: GeoControlAdapterBlock,
        x: torch.Tensor,
        geo_ctx: torch.Tensor,
        geo_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        delta = SparseStructureFlowModel._cross_attn_masked(
            q_input=x,
            ctx=geo_ctx,
            ctx_mask=geo_mask,
            attn=adapter.attn,
            norm=adapter.norm,
        )
        return adapter.refine(delta)

    @staticmethod
    def _resolve_geo_pos_scale(
        pos: torch.Tensor,
        pos_scale: Optional[torch.Tensor],
        fallback_scale: float,
    ) -> torch.Tensor:
        """Resolve per batch PE scale for geometry tokens."""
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

    def _build_geo_router_paths(
        self,
        batch_size: int,
        geo_tokens: Optional[dict],
    ) -> Tuple[List[Tuple[Optional[object], Optional[object]]], Optional[torch.Tensor]]:
        self._last_geo_router_stats = {}
        if not (self.use_geo_adapter and self.use_geo_router and geo_tokens is not None):
            return [], None

        q_pos_unit = self.router_q_pos_unit.unsqueeze(0).expand(batch_size, -1, -1).reshape(-1, 3)
        q_batch = torch.arange(batch_size, device=q_pos_unit.device, dtype=torch.long)
        q_batch = q_batch.unsqueeze(1).expand(-1, self.router_q_pos_unit.shape[0]).reshape(-1)

        shifts = [0]
        if self.geo_router_shifted_windows and self.geo_router_region_side > 1:
            shifts.append(max(1, self.geo_router_region_side // 2))

        t_ctx_start = time.perf_counter()
        geo_context = build_geo_router_context(
            geo_tokens=geo_tokens,
            geo_proj=self.geo_proj,
            geo_pos_embedder=self.geo_pos_embedder,
            dtype=self.dtype,
            query_resolution=int(self.resolution),
            region_side=int(self.geo_router_region_side),
            num_global_tokens=int(self.geo_router_num_global_summary_tokens),
            region_shift=0,
        )
        t_ctx_end = time.perf_counter()
        if geo_context is None:
            return [], None

        summary_tokens, summary_stats = self._build_global_summary_tokens(geo_context)
        t_summary_end = time.perf_counter()

        paths = []
        all_stats = []
        for shift in shifts:
            t_plan_start = time.perf_counter()
            query_plan = build_query_region_plan(
                q_batch=q_batch,
                q_pos_unit=q_pos_unit,
                query_resolution=int(self.resolution),
                region_side=int(self.geo_router_region_side),
                region_shift=int(shift),
            )
            route_plan = build_geo_route_plan(
                query_plan=query_plan,
                geo_context=geo_context,
                local_k=int(self.geo_router_local_k),
                use_multi_anchor=self.geo_router_use_multi_anchor,
            )
            t_plan_end = time.perf_counter()
            path_stats = {
                "geo_router_context_build_s": float(t_ctx_end - t_ctx_start),
                "geo_router_global_summary_s": float(t_summary_end - t_ctx_end),
                "geo_router_plan_build_s": float(t_plan_end - t_plan_start),
                "geo_router_shift": float(shift),
            }
            if geo_context is not None:
                path_stats.update({k: float(v) for k, v in geo_context.stats.items()})
            path_stats.update(summary_stats)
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

        t0 = time.perf_counter()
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
        stats = {
            "geo_router_global_summary_tokens": float(self.geo_router_num_global_summary_tokens),
            "geo_router_global_summary_build_s": float(time.perf_counter() - t0),
        }
        return summary_tokens, stats

    def _build_geo_sparse_probe_embedding(
        self,
        geo_sparse_memory: dict,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        t_total = time.perf_counter()
        sample_coords = self.geo_sparse_lookup_query_sample_coords.to(device=device)
        attrs, hit, stats = lookup_geo_sparse_samples(geo_sparse_memory, sample_coords)
        attrs = attrs.to(device=device, dtype=torch.float32)
        hit = hit.to(device=device, dtype=torch.float32)
        batch_size, q_count, sample_count = attrs.shape[0], attrs.shape[1], attrs.shape[2]

        t_feat = time.perf_counter()
        normals = (attrs[..., :3] / 127.5 - 1.0) * hit
        flags = attrs[..., 3:6].gt(0).to(torch.float32) * hit
        rel_offsets = self.geo_sparse_lookup_rel_offsets.to(device=device, dtype=torch.float32)
        rel_offsets = rel_offsets.unsqueeze(0).unsqueeze(0).expand(batch_size, q_count, -1, -1)
        point_feat = torch.cat([hit, normals, flags, rel_offsets], dim=-1).to(dtype=dtype)
        feat_assemble_s = float(time.perf_counter() - t_feat)

        t_point_mlp = time.perf_counter()
        point_hidden = self.geo_sparse_lookup_point_mlp(point_feat.reshape(-1, point_feat.shape[-1]))
        point_hidden = point_hidden.view(batch_size, q_count, sample_count, -1)
        point_mlp_s = float(time.perf_counter() - t_point_mlp)

        t_pool = time.perf_counter()
        pooled = torch.cat([point_hidden.mean(dim=2), point_hidden.max(dim=2).values], dim=-1)
        pooled = self.geo_sparse_lookup_proj(pooled).type(dtype)
        pool_proj_s = float(time.perf_counter() - t_pool)

        stats = {str(key): float(value) for key, value in stats.items()}
        stats.update(
            {
                "geo_sparse_feat_assemble_s": feat_assemble_s,
                "geo_sparse_point_mlp_s": point_mlp_s,
                "geo_sparse_bucket_reduce_s": 0.0,
                "geo_sparse_pool_proj_s": pool_proj_s,
                "geo_sparse_embed_total_s": float(time.perf_counter() - t_total),
                "geo_sparse_num_queries": float(q_count),
                "geo_sparse_samples_per_query": float(sample_count),
                "geo_sparse_points_per_batch": float(batch_size * q_count * sample_count),
            }
        )
        self._last_geo_sparse_stats = stats
        return pooled

    @staticmethod
    def _unpack_geo_sparse_intersected(intersected: torch.Tensor) -> torch.Tensor:
        if intersected.ndim == 2 and intersected.shape[-1] == 1:
            intersected = intersected[:, 0]
        intersected = intersected.to(dtype=torch.int64)
        bits = [
            ((intersected & 1) != 0).to(torch.float32),
            ((intersected & 2) != 0).to(torch.float32),
            ((intersected & 4) != 0).to(torch.float32),
        ]
        return torch.stack(bits, dim=-1)

    def _build_geo_sparse_exact_bucket_pooled_embedding(
        self,
        geo_sparse_memory: dict,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        t_total = time.perf_counter()
        samples = geo_sparse_memory.get("samples")
        if not isinstance(samples, list):
            raise ValueError("exact_bucket geo_sparse_memory must contain a 'samples' list")

        query_resolution = int(geo_sparse_memory.get("query_resolution", 0))
        expected_query_resolution = int(self.resolution // self.patch_size)
        if query_resolution != expected_query_resolution:
            raise ValueError(
                "exact_bucket geo_sparse_memory query resolution mismatch: "
                f"expected {expected_query_resolution}, got {query_resolution}"
            )

        q_count = int(query_resolution**3)
        batch_size = len(samples)
        total_queries = int(batch_size * q_count)
        base_stats = geo_sparse_memory.get("stats", {})
        stats = {
            str(key): float(value)
            for key, value in base_stats.items()
            if isinstance(value, (int, float, np.integer, np.floating))
        }

        t_feat = time.perf_counter()
        attrs_batches = []
        bucket_batches = []
        for batch_idx, sample in enumerate(samples):
            if sample is None:
                continue
            attrs = sample.get("signal_attrs")
            bucket_indices = sample.get("bucket_indices")
            if attrs is None or bucket_indices is None:
                continue
            attrs = torch.as_tensor(attrs, device=device, dtype=torch.float32)
            bucket_indices = torch.as_tensor(bucket_indices, device=device, dtype=torch.long)
            if attrs.numel() == 0 or bucket_indices.numel() == 0:
                continue
            if attrs.shape[0] != bucket_indices.shape[0]:
                raise ValueError(
                    "exact_bucket geo_sparse_memory signal_attrs must align with bucket_indices: "
                    f"attrs={tuple(attrs.shape)}, bucket_indices={tuple(bucket_indices.shape)}"
                )
            attrs_batches.append(attrs)
            bucket_batches.append(bucket_indices + int(batch_idx * q_count))

        if len(attrs_batches) == 0:
            pooled = torch.zeros((batch_size, q_count, self.model_channels), device=device, dtype=dtype)
            stats.update(
                {
                    "geo_sparse_feat_assemble_s": float(time.perf_counter() - t_feat),
                    "geo_sparse_point_mlp_s": 0.0,
                    "geo_sparse_bucket_reduce_s": 0.0,
                    "geo_sparse_pool_proj_s": 0.0,
                    "geo_sparse_embed_total_s": float(time.perf_counter() - t_total),
                    "geo_sparse_num_queries": float(q_count),
                    "geo_sparse_voxels_per_batch": 0.0,
                    "geo_sparse_nonempty_buckets_per_batch": 0.0,
                }
            )
            self._last_geo_sparse_stats = stats
            return pooled

        all_attrs = torch.cat(attrs_batches, dim=0)
        global_bucket_idx = torch.cat(bucket_batches, dim=0)
        normals = all_attrs[:, :3] / 127.5 - 1.0
        flags = all_attrs[:, 3:6].gt(0).to(torch.float32)
        occupancy = torch.ones((all_attrs.shape[0], 1), device=device, dtype=torch.float32)
        voxel_feat = torch.cat([occupancy, normals, flags], dim=-1).to(dtype=dtype)
        feat_assemble_s = float(time.perf_counter() - t_feat)

        t_point_mlp = time.perf_counter()
        point_hidden = self.geo_sparse_lookup_point_mlp(voxel_feat)
        point_mlp_s = float(time.perf_counter() - t_point_mlp)

        t_reduce = time.perf_counter()
        hidden_dim = int(point_hidden.shape[-1])
        bucket_expand = global_bucket_idx.unsqueeze(-1).expand(-1, hidden_dim)
        bucket_sum = torch.zeros((total_queries, hidden_dim), device=device, dtype=point_hidden.dtype)
        bucket_sum.scatter_add_(0, bucket_expand, point_hidden)
        bucket_max = torch.full(
            (total_queries, hidden_dim),
            torch.finfo(point_hidden.dtype).min,
            device=device,
            dtype=point_hidden.dtype,
        )
        bucket_max.scatter_reduce_(0, bucket_expand, point_hidden, reduce="amax", include_self=True)

        counts = torch.zeros((total_queries, 1), device=device, dtype=torch.float32)
        counts.scatter_add_(
            0,
            global_bucket_idx.unsqueeze(-1),
            torch.ones((global_bucket_idx.shape[0], 1), device=device, dtype=torch.float32),
        )
        flag_counts = torch.zeros((total_queries, 3), device=device, dtype=torch.float32)
        flag_counts.scatter_add_(0, global_bucket_idx.unsqueeze(-1).expand(-1, 3), flags)
        bucket_reduce_s = float(time.perf_counter() - t_reduce)

        t_pool = time.perf_counter()
        bucket_mean = bucket_sum / counts.clamp_min(1.0).to(bucket_sum.dtype)
        bucket_max = torch.where(counts > 0, bucket_max, torch.zeros_like(bucket_max))
        bucket_volume = max(float(geo_sparse_memory.get("bucket_volume", 1.0)), 1.0)
        bucket_stats = torch.cat([counts / bucket_volume, flag_counts / bucket_volume], dim=-1).to(bucket_sum.dtype)
        pooled = torch.cat([bucket_mean, bucket_max, bucket_stats], dim=-1)
        pooled = self.geo_sparse_lookup_proj(pooled)
        pooled = pooled.view(batch_size, q_count, -1).type(dtype)
        pool_proj_s = float(time.perf_counter() - t_pool)

        stats.update(
            {
                "geo_sparse_feat_assemble_s": feat_assemble_s,
                "geo_sparse_point_mlp_s": point_mlp_s,
                "geo_sparse_bucket_reduce_s": bucket_reduce_s,
                "geo_sparse_pool_proj_s": pool_proj_s,
                "geo_sparse_embed_total_s": float(time.perf_counter() - t_total),
                "geo_sparse_num_queries": float(q_count),
                "geo_sparse_voxels_per_batch": float(global_bucket_idx.shape[0]),
                "geo_sparse_nonempty_buckets_per_batch": float(counts.gt(0).sum().item()) / max(1, batch_size),
            }
        )
        self._last_geo_sparse_stats = stats
        return pooled

    def _build_geo_sparse_exact_bucket_pyramid_embedding(
        self,
        geo_sparse_memory: dict,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        t_total = time.perf_counter()
        samples = geo_sparse_memory.get("samples")
        if not isinstance(samples, list):
            raise ValueError("exact_bucket geo_sparse_memory must contain a 'samples' list")

        query_resolution = int(geo_sparse_memory.get("query_resolution", 0))
        expected_query_resolution = int(self.resolution // self.patch_size)
        if query_resolution != expected_query_resolution:
            raise ValueError(
                "exact_bucket geo_sparse_memory query resolution mismatch: "
                f"expected {expected_query_resolution}, got {query_resolution}"
            )
        if self.geo_sparse_ss_source_level != query_resolution:
            raise ValueError(
                "pyramid_v1 currently requires geo_sparse_ss_source_level to equal the SS query resolution: "
                f"source_level={self.geo_sparse_ss_source_level}, query_resolution={query_resolution}"
            )

        q_count = int(query_resolution**3)
        batch_size = len(samples)
        total_queries = int(batch_size * q_count)
        base_stats = geo_sparse_memory.get("stats", {})
        stats = {
            str(key): float(value)
            for key, value in base_stats.items()
            if isinstance(value, (int, float, np.integer, np.floating))
        }

        t_feat = time.perf_counter()
        coord_batches = []
        feat_batches = []
        for batch_idx, sample in enumerate(samples):
            if sample is None:
                continue
            coords = sample.get("voxel_indices")
            attrs = sample.get("signal_attrs")
            if coords is None or attrs is None:
                continue
            coords = torch.as_tensor(coords, device=device, dtype=torch.int32)
            attrs = torch.as_tensor(attrs, device=device, dtype=torch.float32)
            if coords.numel() == 0 or attrs.numel() == 0:
                continue
            if attrs.shape[0] != coords.shape[0]:
                raise ValueError(
                    "exact_bucket geo_sparse_memory signal_attrs must align with voxel_indices: "
                    f"coords={tuple(coords.shape)}, attrs={tuple(attrs.shape)}"
                )

            normals = attrs[:, :3] / 127.5 - 1.0
            flags = attrs[:, 3:6].gt(0).to(torch.float32)
            occupancy = torch.ones((coords.shape[0], 1), device=device, dtype=torch.float32)
            feat_parts = [occupancy, normals, flags]

            if self.geo_sparse_use_hermite:
                dual_vertices = sample.get("dual_vertices")
                intersected = sample.get("intersected")
                if dual_vertices is None or intersected is None:
                    raise ValueError(
                        "pyramid_v1 exact-bucket sparse encoding requires dual_vertices and intersected attributes"
                    )
                dual_vertices = torch.as_tensor(dual_vertices, device=device, dtype=torch.float32)
                if dual_vertices.shape != coords.shape:
                    raise ValueError(
                        "exact_bucket geo_sparse_memory dual_vertices must align with voxel_indices: "
                        f"coords={tuple(coords.shape)}, dual_vertices={tuple(dual_vertices.shape)}"
                    )
                hermite_offsets = dual_vertices / 127.5 - 1.0
                intersect_bits = self._unpack_geo_sparse_intersected(
                    torch.as_tensor(intersected, device=device)
                )
                feat_parts.extend([hermite_offsets, intersect_bits])

            voxel_feat = torch.cat(feat_parts, dim=-1).to(dtype=dtype)
            batch_col = torch.full((coords.shape[0], 1), batch_idx, dtype=torch.int32, device=device)
            coord_batches.append(torch.cat([batch_col, coords], dim=-1))
            feat_batches.append(voxel_feat)

        feat_assemble_s = float(time.perf_counter() - t_feat)
        if len(coord_batches) == 0:
            pooled = torch.zeros((batch_size, q_count, self.model_channels), device=device, dtype=dtype)
            stats.update(
                {
                    "geo_sparse_feat_assemble_s": feat_assemble_s,
                    "geo_sparse_point_mlp_s": 0.0,
                    "geo_sparse_bucket_reduce_s": 0.0,
                    "geo_sparse_pool_proj_s": 0.0,
                    "geo_sparse_backbone_s": 0.0,
                    "geo_sparse_exact_readout_s": 0.0,
                    "geo_sparse_embed_total_s": float(time.perf_counter() - t_total),
                    "geo_sparse_num_queries": float(q_count),
                    "geo_sparse_voxels_per_batch": 0.0,
                    "geo_sparse_nonempty_buckets_per_batch": 0.0,
                }
            )
            self._last_geo_sparse_stats = stats
            return pooled

        all_coords = torch.cat(coord_batches, dim=0)
        all_feats = torch.cat(feat_batches, dim=0)

        t_backbone = time.perf_counter()
        sparse_input = sp.SparseTensor(all_feats, all_coords, shape=torch.Size([batch_size, all_feats.shape[-1]]))
        pyramid_outputs = self.geo_sparse_pyramid(sparse_input)
        backbone_s = float(time.perf_counter() - t_backbone)

        source_level = int(self.geo_sparse_ss_source_level)
        if source_level not in pyramid_outputs:
            raise ValueError(f"geo_sparse_pyramid did not produce requested source level {source_level}")
        source_tensor = pyramid_outputs[source_level]

        t_readout = time.perf_counter()
        dense = torch.zeros((total_queries, source_tensor.feats.shape[-1]), device=device, dtype=source_tensor.feats.dtype)
        if source_tensor.coords.numel() > 0:
            linear = (
                source_tensor.coords[:, 0].to(torch.long) * q_count
                + source_tensor.coords[:, 1].to(torch.long) * (query_resolution * query_resolution)
                + source_tensor.coords[:, 2].to(torch.long) * query_resolution
                + source_tensor.coords[:, 3].to(torch.long)
            )
            dense[linear] = source_tensor.feats
        readout_s = float(time.perf_counter() - t_readout)

        t_proj = time.perf_counter()
        pooled = self.geo_sparse_lookup_proj(dense).view(batch_size, q_count, -1).type(dtype)
        pool_proj_s = float(time.perf_counter() - t_proj)

        stats.update(
            {
                "geo_sparse_feat_assemble_s": feat_assemble_s,
                "geo_sparse_point_mlp_s": 0.0,
                "geo_sparse_bucket_reduce_s": 0.0,
                "geo_sparse_pool_proj_s": pool_proj_s,
                "geo_sparse_backbone_s": backbone_s,
                "geo_sparse_exact_readout_s": readout_s,
                "geo_sparse_embed_total_s": float(time.perf_counter() - t_total),
                "geo_sparse_num_queries": float(q_count),
                "geo_sparse_voxels_per_batch": float(all_coords.shape[0]),
                "geo_sparse_nonempty_buckets_per_batch": float(source_tensor.coords.shape[0]) / max(1, batch_size),
            }
        )
        for level, tensor in pyramid_outputs.items():
            stats[f"geo_sparse_level_{level}_active_cells_per_batch"] = float(tensor.coords.shape[0]) / max(1, batch_size)
            stats[f"geo_sparse_level_{level}_nonempty_rate"] = float(tensor.coords.shape[0]) / float(
                max(1, batch_size * (int(level) ** 3))
            )

        self._last_geo_sparse_stats = stats
        return pooled

    def _build_geo_sparse_exact_bucket_embedding(
        self,
        geo_sparse_memory: dict,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if self.geo_sparse_encoder_mode == "pyramid_v1":
            return self._build_geo_sparse_exact_bucket_pyramid_embedding(
                geo_sparse_memory,
                device=device,
                dtype=dtype,
            )
        return self._build_geo_sparse_exact_bucket_pooled_embedding(
            geo_sparse_memory,
            device=device,
            dtype=dtype,
        )

    def _build_geo_sparse_lookup_embedding(
        self,
        geo_sparse_memory: Optional[dict],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Optional[torch.Tensor]:
        self._last_geo_sparse_stats = {}
        if not self.use_sparse_geo_lookup_adapter or geo_sparse_memory is None:
            return None
        if not (hasattr(self, "geo_sparse_lookup_point_mlp") or hasattr(self, "geo_sparse_pyramid")):
            return None

        lookup_mode = str(geo_sparse_memory.get("mode", self.geo_sparse_lookup_mode)).strip().lower()
        if lookup_mode == "exact_bucket":
            return self._build_geo_sparse_exact_bucket_embedding(geo_sparse_memory, device=device, dtype=dtype)
        return self._build_geo_sparse_probe_embedding(geo_sparse_memory, device=device, dtype=dtype)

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
            for adapter in self.geo_ctrl_adapters:
                adapter.zero_init()
            if hasattr(self, "geo_global_ctrl_adapters"):
                for adapter in self.geo_global_ctrl_adapters:
                    adapter.zero_init()
            if hasattr(self, "geo_router_global_queries"):
                nn.init.normal_(self.geo_router_global_queries, std=0.02)
            if hasattr(self, "grounding_type_embed"):
                nn.init.normal_(self.grounding_type_embed.weight, std=0.02)
            if hasattr(self, "geo_token_semantic_proj"):
                nn.init.constant_(self.geo_token_semantic_proj.weight, 0)
                nn.init.constant_(self.geo_token_semantic_proj.bias, 0)
        if hasattr(self, "geo_query_field_adapters"):
            for adapter in self.geo_query_field_adapters.values():
                adapter.zero_init()
        if hasattr(self, "geo_sparse_lookup_adapters"):
            for adapter in self.geo_sparse_lookup_adapters.values():
                adapter.zero_init()


    def _build_semantic_part_tokens(
        self,
        geo_context,
        geo_token_semantics: Optional[dict],
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if not (
            self.use_geo_adapter
            and self.use_joint_grounding_adapter
            and self.use_geo_token_semantics
            and self.geo_semantic_mode == "part_tokens"
            and hasattr(self, "semantic_part_geo_proj")
            and hasattr(self, "semantic_part_conf_proj")
            and hasattr(self, "semantic_part_token_norm")
        ):
            return None, None
        if geo_context is None or not isinstance(geo_token_semantics, dict):
            return None, None

        label_embeddings = geo_token_semantics.get("label_embeddings")
        if not torch.is_tensor(label_embeddings) or label_embeddings.ndim != 3 or int(label_embeddings.shape[1]) == 0:
            return None, None

        device = geo_context.feats.device
        dtype = self.dtype
        label_embeddings = label_embeddings.to(device=device, dtype=dtype)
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
        self._last_geo_semantic_stats["geo_semantic_part_geo_norm"] = float(pooled_geo.detach().float().norm(dim=-1)[token_mask].mean().item()) if bool(token_mask.any()) else 0.0
        return part_tokens, token_mask

    def _build_joint_grounding_extra_context(
        self,
        geo_context,
        geo_router_summary_tokens: Optional[torch.Tensor],
        geo_token_semantics: Optional[dict],
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if not self.use_joint_grounding_adapter:
            return None, None

        context_chunks = []
        mask_chunks = []
        batch_size = None
        device = None
        dtype = self.dtype
        if geo_context is not None:
            batch_size = int(geo_context.batch_size)
            device = geo_context.feats.device

        if geo_router_summary_tokens is not None:
            batch_size = int(geo_router_summary_tokens.shape[0])
            device = geo_router_summary_tokens.device
            global_tokens = geo_router_summary_tokens.to(device=device, dtype=dtype)
            global_tokens = global_tokens + self.grounding_type_embed.weight[1].to(device=device, dtype=dtype).view(1, 1, -1)
            context_chunks.append(global_tokens)
            mask_chunks.append(torch.ones(global_tokens.shape[:2], dtype=torch.bool, device=device))
            self._last_geo_router_stats["geo_router_joint_global_tokens_per_batch"] = float(global_tokens.shape[1])

        semantic_tokens, semantic_mask = self._build_semantic_part_tokens(geo_context, geo_token_semantics)
        if semantic_tokens is not None and semantic_mask is not None:
            device = semantic_tokens.device
            batch_size = int(semantic_tokens.shape[0])
            semantic_tokens = semantic_tokens + self.grounding_type_embed.weight[2].to(device=device, dtype=dtype).view(1, 1, -1)
            context_chunks.append(semantic_tokens)
            mask_chunks.append(semantic_mask)

        if not context_chunks or batch_size is None or device is None:
            return None, None

        extra_ctx = torch.cat(context_chunks, dim=1)
        extra_mask = torch.cat(mask_chunks, dim=1)
        self._last_geo_router_stats["geo_router_joint_extra_tokens_per_batch"] = float(extra_mask.float().sum(dim=1).mean().item())
        return extra_ctx, extra_mask

    def _apply_geo_token_semantics(
        self,
        geo_tokens: Optional[dict],
        geo_token_semantics: Optional[dict],
    ) -> Optional[dict]:
        if not self.use_geo_adapter:
            return geo_tokens

        proj = getattr(self, "geo_token_semantic_proj", None)
        weight = proj.weight.detach().float() if proj is not None else None
        bias = proj.bias.detach().float() if proj is not None and proj.bias is not None else None
        self._last_geo_semantic_stats = {
            "geo_semantic_payload_present": 1.0 if isinstance(geo_token_semantics, dict) else 0.0,
            "geo_semantic_proj_weight_norm": float(weight.norm().item()) if weight is not None else 0.0,
            "geo_semantic_proj_weight_abs_mean": float(weight.abs().mean().item()) if weight is not None else 0.0,
            "geo_semantic_proj_bias_norm": float(bias.norm().item()) if bias is not None else 0.0,
            "geo_semantic_active_sample_frac": 0.0,
            "geo_semantic_active_sample_count": 0.0,
            "geo_semantic_labels_per_active_sample": 0.0,
            "geo_semantic_active_token_frac": 0.0,
            "geo_semantic_active_token_count": 0.0,
            "geo_semantic_label_embedding_norm": 0.0,
            "geo_semantic_delta_l2_mean": 0.0,
            "geo_semantic_delta_abs_mean": 0.0,
            "geo_semantic_delta_ratio_mean": 0.0,
            "geo_semantic_delta_ratio_max": 0.0,
        }

        if geo_tokens is None or not isinstance(geo_token_semantics, dict):
            return geo_tokens
        label_texts = geo_token_semantics.get("label_texts")
        if isinstance(label_texts, list):
            label_counts = [len(items) if isinstance(items, list) else 0 for items in label_texts]
            active_sample_count = float(sum(count > 0 for count in label_counts))
            batch_size = float(max(1, len(label_counts)))
            self._last_geo_semantic_stats["geo_semantic_active_sample_count"] = active_sample_count
            self._last_geo_semantic_stats["geo_semantic_active_sample_frac"] = active_sample_count / batch_size
            if active_sample_count > 0:
                self._last_geo_semantic_stats["geo_semantic_labels_per_active_sample"] = float(
                    sum(label_counts) / active_sample_count
                )
        if self.geo_semantic_mode != "legacy_paint" or not hasattr(self, "geo_token_semantic_proj"):
            return geo_tokens

        label_embeddings = geo_token_semantics.get("label_embeddings")
        if not torch.is_tensor(label_embeddings) or label_embeddings.ndim != 3:
            return geo_tokens

        def _project_semantic_labels(device: torch.device, out_dtype: torch.dtype):
            sem = label_embeddings.to(device=device, dtype=self.dtype)
            if sem.shape[1] == 0:
                dummy_input = torch.zeros((1, sem.shape[-1]), device=device, dtype=self.dtype)
                dummy = proj(dummy_input).sum() * 0.0
                return None, dummy.to(dtype=out_dtype)
            projected = proj(sem.reshape(-1, sem.shape[-1]))
            projected = projected.view(sem.shape[0], sem.shape[1], -1).to(dtype=out_dtype)
            dummy = projected.sum() * 0.0
            return projected, dummy

        if self.use_geo_router:
            feats = geo_tokens.get("flat_feats")
            batch_index = geo_tokens.get("flat_batch_index")
            token_label_slot = geo_token_semantics.get("flat_token_label_slot")
            if feats is None or batch_index is None or token_label_slot is None:
                return geo_tokens
            projected_labels, dummy = _project_semantic_labels(feats.device, feats.dtype)
            valid = token_label_slot >= 0
            self._last_geo_semantic_stats["geo_semantic_active_token_frac"] = float(valid.float().mean().item()) if valid.numel() > 0 else 0.0
            self._last_geo_semantic_stats["geo_semantic_active_token_count"] = float(valid.sum().item())
            delta = torch.zeros_like(feats)
            if bool(valid.any()) and projected_labels is not None:
                batch_valid = batch_index[valid].long()
                slot_valid = token_label_slot[valid].long()
                gathered = label_embeddings[batch_valid, slot_valid]
                delta_valid = projected_labels[batch_valid, slot_valid]
                delta[valid] = delta_valid
                delta_float = delta_valid.detach().float()
                base_float = feats[valid].detach().float()
                delta_norm = delta_float.norm(dim=-1)
                base_norm = base_float.norm(dim=-1).clamp_min(1e-6)
                self._last_geo_semantic_stats["geo_semantic_label_embedding_norm"] = float(gathered.detach().float().norm(dim=-1).mean().item())
                self._last_geo_semantic_stats["geo_semantic_delta_l2_mean"] = float(delta_norm.mean().item())
                self._last_geo_semantic_stats["geo_semantic_delta_abs_mean"] = float(delta_float.abs().mean().item())
                self._last_geo_semantic_stats["geo_semantic_delta_ratio_mean"] = float((delta_norm / base_norm).mean().item())
                self._last_geo_semantic_stats["geo_semantic_delta_ratio_max"] = float((delta_norm / base_norm).max().item())
            out = dict(geo_tokens)
            out["flat_feats"] = feats + delta + dummy.to(dtype=feats.dtype)
            return out

        feats = geo_tokens.get("feats")
        token_label_slot = geo_token_semantics.get("token_label_slot")
        if feats is None or token_label_slot is None:
            return geo_tokens
        projected_labels, dummy = _project_semantic_labels(feats.device, feats.dtype)
        valid = token_label_slot >= 0
        self._last_geo_semantic_stats["geo_semantic_active_token_frac"] = float(valid.float().mean().item()) if valid.numel() > 0 else 0.0
        self._last_geo_semantic_stats["geo_semantic_active_token_count"] = float(valid.sum().item())
        delta = torch.zeros_like(feats)
        if bool(valid.any()) and projected_labels is not None:
            batch_idx, token_idx = torch.nonzero(valid, as_tuple=True)
            slot_idx = token_label_slot[batch_idx, token_idx].long()
            gathered = label_embeddings[batch_idx.long(), slot_idx]
            delta_valid = projected_labels[batch_idx.long(), slot_idx]
            delta[batch_idx, token_idx] = delta_valid
            delta_float = delta_valid.detach().float()
            base_float = feats[batch_idx, token_idx].detach().float()
            delta_norm = delta_float.norm(dim=-1)
            base_norm = base_float.norm(dim=-1).clamp_min(1e-6)
            self._last_geo_semantic_stats["geo_semantic_label_embedding_norm"] = float(gathered.detach().float().norm(dim=-1).mean().item())
            self._last_geo_semantic_stats["geo_semantic_delta_l2_mean"] = float(delta_norm.mean().item())
            self._last_geo_semantic_stats["geo_semantic_delta_abs_mean"] = float(delta_float.abs().mean().item())
            self._last_geo_semantic_stats["geo_semantic_delta_ratio_mean"] = float((delta_norm / base_norm).mean().item())
            self._last_geo_semantic_stats["geo_semantic_delta_ratio_max"] = float((delta_norm / base_norm).max().item())
        out = dict(geo_tokens)
        out["feats"] = feats + delta + dummy.to(dtype=feats.dtype)
        return out

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        geo_tokens: Optional[dict] = None,
        geo_token_semantics: Optional[dict] = None,
        geo_query_field: Optional[torch.Tensor] = None,
        geo_sparse_memory: Optional[dict] = None,
    ) -> torch.Tensor:
        assert [*x.shape] == [x.shape[0], self.in_channels, *[self.resolution] * 3], (
            f"Input shape mismatch, got {x.shape}, expected "
            f"{[x.shape[0], self.in_channels, *[self.resolution] * 3]}"
        )

        self._last_geo_router_stats = {}
        self._last_geo_sparse_stats = {}
        self._last_geo_semantic_stats = {}
        semantic_proj_keepalive = None
        semantic_part_keepalive = None
        if hasattr(self, "geo_token_semantic_proj"):
            dummy_semantic = torch.zeros((1, self.geo_token_semantic_dim), device=x.device, dtype=self.dtype)
            semantic_proj_keepalive = self.geo_token_semantic_proj(dummy_semantic).sum() * 0.0
        if (
            self.use_joint_grounding_adapter
            and self.use_geo_token_semantics
            and self.geo_semantic_mode == "part_tokens"
            and hasattr(self, "semantic_part_geo_proj")
            and hasattr(self, "semantic_part_conf_proj")
            and hasattr(self, "semantic_part_token_norm")
        ):
            dummy_geo = torch.zeros((1, 1, self.model_channels), device=x.device, dtype=self.dtype)
            dummy_conf = torch.zeros((1, 1, 1), device=x.device, dtype=self.dtype)
            dummy_part = self.semantic_part_token_norm(
                self.semantic_part_geo_proj(dummy_geo) + self.semantic_part_conf_proj(dummy_conf)
            )
            semantic_part_keepalive = dummy_part.sum() * 0.0
        if geo_token_semantics is not None and geo_tokens is None:
            raise ValueError("geo_token_semantics requires geo_tokens; got semantic payload without geometry carrier")
        geo_tokens = self._apply_geo_token_semantics(geo_tokens, geo_token_semantics)
        h = patchify(x, self.patch_size)
        h = h.view(*h.shape[:2], -1).permute(0, 2, 1).contiguous()

        h = self.input_layer(h)
        if semantic_proj_keepalive is not None:
            h = h + semantic_proj_keepalive.to(dtype=h.dtype)
        if semantic_part_keepalive is not None:
            h = h + semantic_part_keepalive.to(dtype=h.dtype)
        h = h + self.pos_emb[None]
        t_emb = self.t_embedder(t)
        if self.share_mod:
            t_emb = self.adaLN_modulation(t_emb)
        t_emb = t_emb.type(self.dtype)
        h = h.type(self.dtype)
        cond = cond.type(self.dtype)

        geo_ctx = None
        geo_mask = None
        geo_router_paths: List[Tuple[Optional[object], Optional[object]]] = []
        geo_router_summary_tokens: Optional[torch.Tensor] = None
        geo_router_summary_mask: Optional[torch.Tensor] = None
        joint_grounding_extra_ctx: Optional[torch.Tensor] = None
        joint_grounding_extra_mask: Optional[torch.Tensor] = None
        joint_grounding_local_bias: Optional[torch.Tensor] = None
        geo_query_field_emb: Optional[torch.Tensor] = None
        geo_sparse_lookup_emb: Optional[torch.Tensor] = None
        if self.use_geo_adapter and geo_tokens is not None:
            if self.use_geo_router:
                geo_router_paths, geo_router_summary_tokens = self._build_geo_router_paths(
                    batch_size=x.shape[0],
                    geo_tokens=geo_tokens,
                )
                if geo_router_summary_tokens is not None:
                    geo_router_summary_mask = torch.ones(
                        (geo_router_summary_tokens.shape[0], geo_router_summary_tokens.shape[1]),
                        dtype=torch.bool,
                        device=geo_router_summary_tokens.device,
                    )
                if self.use_joint_grounding_adapter and len(geo_router_paths) > 0:
                    base_geo_context, _ = geo_router_paths[0]
                    joint_grounding_extra_ctx, joint_grounding_extra_mask = self._build_joint_grounding_extra_context(
                        geo_context=base_geo_context,
                        geo_router_summary_tokens=geo_router_summary_tokens,
                        geo_token_semantics=geo_token_semantics,
                    )
                    joint_grounding_local_bias = self.grounding_type_embed.weight[0].to(device=h.device, dtype=self.dtype)
                    self._last_geo_router_stats["geo_router_joint_grounding_enabled"] = 1.0
            else:
                feats = geo_tokens.get("feats")
                pos = geo_tokens.get("pos")
                if feats is not None and pos is not None:
                    geo_ctx = self.geo_proj(feats.type(self.dtype))

                    pos_scale = geo_tokens.get("pos_scale")
                    pos_scaled = self._resolve_geo_pos_scale(
                        pos=pos,
                        pos_scale=pos_scale,
                        fallback_scale=float(self.resolution // self.patch_size),
                    )
                    pos_emb = self.geo_pos_embedder(pos_scaled.reshape(-1, 3)).reshape(*pos.shape[:2], -1)
                    geo_ctx = geo_ctx + pos_emb.type(self.dtype)

                    geo_mask = geo_tokens.get("mask")
                    if geo_mask is not None:
                        geo_mask = geo_mask.bool()
                        geo_ctx = geo_ctx * geo_mask.unsqueeze(-1).type(self.dtype)

        if (
            self.use_geo_query_field_adapter
            and geo_query_field is not None
            and hasattr(self, "geo_query_field_proj")
        ):
            if geo_query_field.ndim != 3:
                raise ValueError(
                    f"geo_query_field must be [B,Q,C], got {tuple(geo_query_field.shape)}"
                )
            if geo_query_field.shape[0] != x.shape[0] or geo_query_field.shape[1] != h.shape[1]:
                raise ValueError(
                    "geo_query_field must align with query tokens: "
                    f"expected {(x.shape[0], h.shape[1])}, got {tuple(geo_query_field.shape[:2])}"
                )
            geo_query_field_emb = self.geo_query_field_proj(
                geo_query_field.to(device=h.device, dtype=self.dtype)
            )

        if self.use_sparse_geo_lookup_adapter and geo_sparse_memory is not None:
            geo_sparse_lookup_emb = self._build_geo_sparse_lookup_embedding(
                geo_sparse_memory,
                device=h.device,
                dtype=self.dtype,
            )

        geo_router_attn_total_s = 0.0
        geo_router_global_attn_total_s = 0.0
        geo_sparse_adapter_total_s = 0.0
        for idx, block in enumerate(self.blocks):
            joint_scale = float(self.geo_joint_block_scales[idx].item()) if hasattr(self, "geo_joint_block_scales") else 1.0
            if self.use_joint_grounding_adapter and len(geo_router_paths) > 0 and joint_scale != 0.0:
                h, mlp_mod = block.forward_self_text(h, t_emb, cond)
                joint_adapter = self.geo_ctrl_adapters[idx]
                geo_context, route_plan = geo_router_paths[idx % len(geo_router_paths)]
                t_router_attn = time.perf_counter()
                geo_delta_flat, _ = routed_geo_cross_attention(
                    q_input=joint_adapter.norm(h).reshape(-1, h.shape[-1]),
                    route_plan=route_plan,
                    geo_context=geo_context,
                    attn=joint_adapter.attn,
                    extra_ctx=joint_grounding_extra_ctx,
                    extra_mask=joint_grounding_extra_mask,
                    local_ctx_bias=joint_grounding_local_bias,
                )
                geo_router_attn_total_s += float(time.perf_counter() - t_router_attn)
                geo_delta = joint_adapter.refine(geo_delta_flat.reshape_as(h))
                h = h + joint_adapter.zero_out(geo_delta) * joint_scale
                h = block.forward_ffn(h, mlp_mod)
            else:
                h = block(h, t_emb, cond)
                if geo_ctx is not None:
                    adapter = self.geo_ctrl_adapters[idx]
                    geo_delta = self._geo_cross_attn_masked(adapter, h, geo_ctx, geo_mask)
                    h = h + adapter.zero_out(geo_delta)
                elif len(geo_router_paths) > 0:
                    local_adapter = self.geo_ctrl_adapters[idx]
                    geo_context, route_plan = geo_router_paths[idx % len(geo_router_paths)]
                    local_scale = float(self.geo_router_local_block_scales[idx].item())
                    global_scale = float(self.geo_router_global_block_scales[idx].item())
                    t_router_attn = time.perf_counter()
                    geo_delta_flat, _ = routed_geo_cross_attention(
                        q_input=local_adapter.norm(h).reshape(-1, h.shape[-1]),
                        route_plan=route_plan,
                        geo_context=geo_context,
                        attn=local_adapter.attn,
                    )
                    geo_router_attn_total_s += float(time.perf_counter() - t_router_attn)
                    geo_delta = local_adapter.refine(geo_delta_flat.reshape_as(h))
                    h = h + local_adapter.zero_out(geo_delta) * local_scale

                    if geo_router_summary_tokens is not None and hasattr(self, "geo_global_ctrl_adapters"):
                        global_adapter = self.geo_global_ctrl_adapters[idx]
                        t_global_attn = time.perf_counter()
                        global_delta = self._geo_cross_attn_masked(
                            global_adapter,
                            h,
                            geo_router_summary_tokens,
                            geo_router_summary_mask,
                        )
                        geo_router_global_attn_total_s += float(time.perf_counter() - t_global_attn)
                        h = h + global_adapter.zero_out(global_delta) * global_scale
            if geo_query_field_emb is not None and hasattr(self, "geo_query_field_adapters"):
                block_scale = float(self.geo_query_field_block_scales[idx].item())
                if block_scale != 0.0:
                    block_key = str(idx)
                    field_adapter = self.geo_query_field_adapters[block_key]
                    field_delta = field_adapter(h, geo_query_field_emb)
                    h = h + field_adapter.zero_out(field_delta) * block_scale
            if geo_sparse_lookup_emb is not None and hasattr(self, "geo_sparse_lookup_adapters"):
                block_scale = float(self.geo_sparse_lookup_block_scales[idx].item())
                if block_scale != 0.0:
                    block_key = str(idx)
                    sparse_adapter = self.geo_sparse_lookup_adapters[block_key]
                    t_sparse_adapter = time.perf_counter()
                    sparse_delta = sparse_adapter(h, geo_sparse_lookup_emb)
                    geo_sparse_adapter_total_s += float(time.perf_counter() - t_sparse_adapter)
                    h = h + sparse_adapter.zero_out(sparse_delta) * block_scale

        if geo_router_attn_total_s > 0.0:
            self._last_geo_router_stats["geo_router_attn_total_s"] = float(geo_router_attn_total_s)
        if geo_router_global_attn_total_s > 0.0:
            self._last_geo_router_stats["geo_router_global_attn_total_s"] = float(geo_router_global_attn_total_s)
        if geo_sparse_adapter_total_s > 0.0:
            self._last_geo_sparse_stats["geo_sparse_adapter_total_s"] = float(geo_sparse_adapter_total_s)

        h = h.type(x.dtype)
        h = F.layer_norm(h, h.shape[-1:])
        h = self.out_layer(h)

        h = h.permute(0, 2, 1).view(h.shape[0], h.shape[2], *[self.resolution // self.patch_size] * 3)
        h = unpatchify(h, self.patch_size).contiguous()
        return h
