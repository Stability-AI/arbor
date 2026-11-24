from typing import *

import torch
import torch.nn as nn

from ...modules import sparse as sp
from ...modules.norm import LayerNorm32
from ...modules.transformer import AbsolutePositionEmbedder
from ...modules.utils import zero_module, convert_module_to_f16, convert_module_to_f32
from ...representations import MeshExtractResult
from ...representations.mesh import SparseFeatures2Mesh
from ...utils.geo_router import (
    build_geo_router_context,
    gather_local_geo_features,
)
from ..sparse_elastic_mixin import SparseTransformerElasticMixin
from .base import SparseTransformerBase


class SparseGeoFeatureAdapterBlock(nn.Module):
    """Per-voxel geometry adapter for the hull decoder.

    Fuses each voxel feature with the projected hull token of the same cell. The residual
    goes through ``zero_out`` (zero-initialized), so the pretrained decoder is unchanged at
    step 0, and it is masked to zero for voxels without a hull token.
    """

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

    def zero_init(self) -> None:
        nn.init.constant_(self.zero_out.weight, 0)
        nn.init.constant_(self.zero_out.bias, 0)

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


class SparseSubdivideBlock3d(nn.Module):
    """
    A 3D subdivide block that can subdivide the sparse tensor.

    Args:
        channels: channels in the inputs and outputs.
        out_channels: if specified, the number of output channels.
        num_groups: the number of groups for the group norm.
    """

    def __init__(
        self,
        channels: int,
        resolution: int,
        out_channels: Optional[int] = None,
        num_groups: int = 32,
    ):
        super().__init__()
        self.channels = channels
        self.resolution = resolution
        self.out_resolution = resolution * 2
        self.out_channels = out_channels or channels

        self.act_layers = nn.Sequential(
            sp.SparseGroupNorm32(num_groups, channels),
            sp.SparseSiLU(),
        )

        self.sub = sp.SparseSubdivide()

        self.out_layers = nn.Sequential(
            sp.SparseConv3d(channels, self.out_channels, 3, indice_key=f"res_{self.out_resolution}"),
            sp.SparseGroupNorm32(num_groups, self.out_channels),
            sp.SparseSiLU(),
            zero_module(
                sp.SparseConv3d(
                    self.out_channels,
                    self.out_channels,
                    3,
                    indice_key=f"res_{self.out_resolution}",
                )
            ),
        )

        if self.out_channels == channels:
            self.skip_connection = nn.Identity()
        else:
            self.skip_connection = sp.SparseConv3d(
                channels,
                self.out_channels,
                1,
                indice_key=f"res_{self.out_resolution}",
            )

    def forward(self, x: sp.SparseTensor) -> sp.SparseTensor:
        h = self.act_layers(x)
        h = self.sub(h)
        x = self.sub(x)
        h = self.out_layers(h)
        h = h + self.skip_connection(x)
        return h


class SLatMeshDecoder(SparseTransformerBase):
    def __init__(
        self,
        resolution: int,
        model_channels: int,
        latent_channels: int,
        num_blocks: int,
        num_heads: Optional[int] = None,
        num_head_channels: Optional[int] = 64,
        mlp_ratio: float = 4,
        attn_mode: Literal["full", "shift_window", "shift_sequence", "shift_order", "swin"] = "swin",
        window_size: int = 8,
        pe_mode: Literal["ape", "rope"] = "ape",
        use_fp16: bool = False,
        use_checkpoint: bool = False,
        qk_rms_norm: bool = False,
        representation_config: dict = None,
        use_geo_adapter: bool = False,
        geo_feat_dim: int = 64,
        geo_adapter_mlp_ratio: float = 2.0,
        use_geo_router: bool = False,
        geo_router_region_side: int = 1,
        geo_router_local_k: int = 64,
        geo_router_use_multi_anchor: bool = False,
        geo_router_route_mode: str = "source_grid_exact",
        geo_router_halo_radius: int = 1,
    ):
        # geo_router_local_k, geo_router_use_multi_anchor and geo_router_halo_radius are accepted
        # for config compatibility; the decoder uses exact source-grid lookup only.
        super().__init__(
            in_channels=latent_channels,
            model_channels=model_channels,
            num_blocks=num_blocks,
            num_heads=num_heads,
            num_head_channels=num_head_channels,
            mlp_ratio=mlp_ratio,
            attn_mode=attn_mode,
            window_size=window_size,
            pe_mode=pe_mode,
            use_fp16=use_fp16,
            use_checkpoint=use_checkpoint,
            qk_rms_norm=qk_rms_norm,
        )
        self.resolution = resolution
        self.rep_config = representation_config or {}
        self.dtype = torch.float16 if use_fp16 else torch.float32
        self.use_geo_adapter = bool(use_geo_adapter)
        self.geo_feat_dim = int(geo_feat_dim)
        self.geo_adapter_mlp_ratio = float(geo_adapter_mlp_ratio)
        self.use_geo_router = bool(use_geo_router)
        self.geo_router_region_side = int(geo_router_region_side)
        self.geo_router_local_k = int(geo_router_local_k)
        self.geo_router_use_multi_anchor = bool(geo_router_use_multi_anchor)
        self.geo_router_route_mode = str(geo_router_route_mode)
        self.geo_router_halo_radius = int(geo_router_halo_radius)
        self.num_heads = num_heads or model_channels // num_head_channels
        # Per-forward diagnostics read by the trainer for logging.
        self._last_geo_router_stats = {}

        if self.use_geo_adapter and not self.use_geo_router:
            raise ValueError("SLatMeshDecoder geo adapter currently requires use_geo_router=true")

        self.mesh_extractor = SparseFeatures2Mesh(
            res=self.resolution * 4,
            use_color=self.rep_config.get("use_color", False),
        )
        self.out_channels = self.mesh_extractor.feats_channels
        self.upsample = nn.ModuleList(
            [
                SparseSubdivideBlock3d(
                    channels=model_channels,
                    resolution=resolution,
                    out_channels=model_channels // 4,
                ),
                SparseSubdivideBlock3d(
                    channels=model_channels // 4,
                    resolution=resolution * 2,
                    out_channels=model_channels // 8,
                ),
            ]
        )
        self.out_layer = sp.SparseLinear(model_channels // 8, self.out_channels)

        if self.use_geo_adapter:
            self.geo_dec64_proj = nn.Linear(self.geo_feat_dim, model_channels)
            self.geo_dec64_pos_embedder = AbsolutePositionEmbedder(model_channels)
            self.geo_dec64_ctrl_adapter = SparseGeoFeatureAdapterBlock(
                channels=model_channels,
                mlp_ratio=self.geo_adapter_mlp_ratio,
            )

            self.geo_dec128_proj = nn.Linear(self.geo_feat_dim, model_channels // 4)
            self.geo_dec128_pos_embedder = AbsolutePositionEmbedder(model_channels // 4)
            self.geo_dec128_ctrl_adapter = SparseGeoFeatureAdapterBlock(
                channels=model_channels // 4,
                mlp_ratio=self.geo_adapter_mlp_ratio,
            )

            self.geo_dec256_proj = nn.Linear(self.geo_feat_dim, model_channels // 8)
            self.geo_dec256_pos_embedder = AbsolutePositionEmbedder(model_channels // 8)
            self.geo_dec256_ctrl_adapter = SparseGeoFeatureAdapterBlock(
                channels=model_channels // 8,
                mlp_ratio=self.geo_adapter_mlp_ratio,
            )

        self.initialize_weights()
        if use_fp16:
            self.convert_to_fp16()

    def initialize_weights(self) -> None:
        super().initialize_weights()
        nn.init.constant_(self.out_layer.weight, 0)
        nn.init.constant_(self.out_layer.bias, 0)
        # _basic_init xavier-inits every nn.Linear, including the adapters' zero_out
        # SparseLinear; re-zero them so the pretrained decoder is exact at step 0.
        if getattr(self, "use_geo_adapter", False):
            for name in ("geo_dec64_ctrl_adapter", "geo_dec128_ctrl_adapter", "geo_dec256_ctrl_adapter"):
                getattr(self, name).zero_init()

    def convert_to_fp16(self) -> None:
        super().convert_to_fp16()
        self.upsample.apply(convert_module_to_f16)
        if self.use_geo_adapter:
            convert_module_to_f16(self.geo_dec64_proj)
            convert_module_to_f16(self.geo_dec64_pos_embedder)
            self.geo_dec64_ctrl_adapter.apply(convert_module_to_f16)
            convert_module_to_f16(self.geo_dec128_proj)
            convert_module_to_f16(self.geo_dec128_pos_embedder)
            self.geo_dec128_ctrl_adapter.apply(convert_module_to_f16)
            convert_module_to_f16(self.geo_dec256_proj)
            convert_module_to_f16(self.geo_dec256_pos_embedder)
            self.geo_dec256_ctrl_adapter.apply(convert_module_to_f16)

    def convert_to_fp32(self) -> None:
        super().convert_to_fp32()
        self.upsample.apply(convert_module_to_f32)
        if self.use_geo_adapter:
            convert_module_to_f32(self.geo_dec64_proj)
            convert_module_to_f32(self.geo_dec64_pos_embedder)
            self.geo_dec64_ctrl_adapter.apply(convert_module_to_f32)
            convert_module_to_f32(self.geo_dec128_proj)
            convert_module_to_f32(self.geo_dec128_pos_embedder)
            self.geo_dec128_ctrl_adapter.apply(convert_module_to_f32)
            convert_module_to_f32(self.geo_dec256_proj)
            convert_module_to_f32(self.geo_dec256_pos_embedder)
            self.geo_dec256_ctrl_adapter.apply(convert_module_to_f32)

    def _apply_local_geo_adapter(
        self,
        h: sp.SparseTensor,
        *,
        geo_tokens: Optional[dict],
        query_resolution: int,
        geo_proj: nn.Module,
        geo_pos_embedder: nn.Module,
        geo_ctrl_adapter: SparseGeoFeatureAdapterBlock,
        stats_prefix: str,
    ) -> sp.SparseTensor:
        if not self.use_geo_adapter or geo_tokens is None or h.feats.shape[0] == 0:
            return h

        # SparseTensor batch ids can be non-contiguous inside batch-split microbatches.
        # Rebase them to 0..B-1 so routed geo lookup matches geo_tokens counts/offsets.
        q_batch = torch.unique(h.coords[:, 0].long(), sorted=True, return_inverse=True)[1]
        q_pos_unit = (h.coords[:, 1:].float() + 0.5) / float(query_resolution)

        geo_context = build_geo_router_context(
            geo_tokens=geo_tokens,
            geo_proj=geo_proj,
            geo_pos_embedder=geo_pos_embedder,
            dtype=self.dtype,
            query_resolution=int(query_resolution),
            region_side=int(self.geo_router_region_side),
        )
        if geo_context is None:
            return h

        local_geo_feats, route_stats = gather_local_geo_features(
            q_batch=q_batch,
            q_pos_unit=q_pos_unit,
            geo_context=geo_context,
            query_resolution=int(query_resolution),
            route_mode=self.geo_router_route_mode,
        )

        local_delta = geo_ctrl_adapter(h, local_geo_feats)
        delta_ratio = local_delta.feats.detach().float().norm(dim=-1) / h.feats.detach().float().norm(dim=-1).clamp_min(1e-6)
        route_stats["geo_router_local_delta_ratio_avg"] = float(delta_ratio.mean().item())
        route_stats["geo_router_local_delta_ratio_max"] = float(delta_ratio.max().item())
        h = h + local_delta
        self._last_geo_router_stats.update(
            {f"{stats_prefix}_{key}": float(value) for key, value in route_stats.items()}
        )
        return h

    def to_representation(self, x: sp.SparseTensor) -> List[MeshExtractResult]:
        ret = []
        for i in range(x.shape[0]):
            mesh = self.mesh_extractor(x[i], training=self.training)
            ret.append(mesh)
        return ret

    def _forward_cubefeats(self, x: sp.SparseTensor, geo_tokens: Optional[dict] = None) -> sp.SparseTensor:
        """Decoder trunk with the hull adapter applied at 64^3, 128^3 and 256^3."""
        self._last_geo_router_stats = {}
        h = super().forward(x)
        h = self._apply_local_geo_adapter(
            h,
            geo_tokens=geo_tokens,
            query_resolution=self.resolution,
            geo_proj=self.geo_dec64_proj if self.use_geo_adapter else None,
            geo_pos_embedder=self.geo_dec64_pos_embedder if self.use_geo_adapter else None,
            geo_ctrl_adapter=self.geo_dec64_ctrl_adapter if self.use_geo_adapter else None,
            stats_prefix="geo_dec64",
        )
        h = self.upsample[0](h)
        h = self._apply_local_geo_adapter(
            h,
            geo_tokens=geo_tokens,
            query_resolution=self.resolution * 2,
            geo_proj=self.geo_dec128_proj if self.use_geo_adapter else None,
            geo_pos_embedder=self.geo_dec128_pos_embedder if self.use_geo_adapter else None,
            geo_ctrl_adapter=self.geo_dec128_ctrl_adapter if self.use_geo_adapter else None,
            stats_prefix="geo_dec128",
        )
        h = self.upsample[1](h)
        h = self._apply_local_geo_adapter(
            h,
            geo_tokens=geo_tokens,
            query_resolution=self.resolution * 4,
            geo_proj=self.geo_dec256_proj if self.use_geo_adapter else None,
            geo_pos_embedder=self.geo_dec256_pos_embedder if self.use_geo_adapter else None,
            geo_ctrl_adapter=self.geo_dec256_ctrl_adapter if self.use_geo_adapter else None,
            stats_prefix="geo_dec256",
        )
        h = h.type(x.dtype)
        h = self.out_layer(h)
        return h

    def probe_field(self, x: sp.SparseTensor) -> Dict[str, torch.Tensor]:
        cubefeats = self._forward_cubefeats(x, geo_tokens=None)
        cube_logits = []
        for i in range(cubefeats.shape[0]):
            cube_logits.append(self.mesh_extractor.probe(cubefeats[i])["cube_logits"])
        if len(cube_logits) == 0:
            return {"cube_logits": torch.zeros(0, self.resolution * 4, self.resolution * 4, self.resolution * 4, device=x.device)}
        return {
            "cube_logits": torch.stack(cube_logits, dim=0),
        }

    def forward(self, x: sp.SparseTensor, geo_tokens: Optional[dict] = None) -> List[MeshExtractResult]:
        h = self._forward_cubefeats(x, geo_tokens=geo_tokens)
        return self.to_representation(h)


class ElasticSLatMeshDecoder(SparseTransformerElasticMixin, SLatMeshDecoder):
    """
    Slat VAE Mesh decoder with elastic memory management.
    Used for training with low VRAM.
    """

    pass
