from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

from ...modules import sparse as sp
from ....utils.o_voxel_runtime import ensure_repo_o_voxel_on_path
from .sparse_unet_vae import SparseUnetVaeEncoder, SparseUnetVaeDecoder

ensure_repo_o_voxel_on_path()
from o_voxel.convert import flexible_dual_grid_to_mesh


class FlexiDualGridVaeEncoder(SparseUnetVaeEncoder):
    """TRELLIS.2 shape encoder used to map O-Voxel features to latent tokens."""

    def __init__(
        self,
        model_channels: List[int],
        latent_channels: int,
        num_blocks: List[int],
        block_type: List[str],
        down_block_type: List[str],
        block_args: List[Dict[str, Any]],
        use_fp16: bool = False,
    ):
        super().__init__(
            6,
            model_channels,
            latent_channels,
            num_blocks,
            block_type,
            down_block_type,
            block_args,
            use_fp16,
        )

    def forward(
        self,
        vertices: sp.SparseTensor,
        intersected: sp.SparseTensor,
        sample_posterior: bool = False,
        return_raw: bool = False,
    ):
        x = vertices.replace(
            torch.cat(
                [
                    vertices.feats - 0.5,
                    intersected.feats.float() - 0.5,
                ],
                dim=1,
            )
        )
        return super().forward(x, sample_posterior, return_raw)


class FlexiDualGridVaeDecoder(SparseUnetVaeDecoder):
    """TRELLIS.2 shape decoder that maps latent O-Voxel tokens to mesh tuples.

    In eval mode this returns a list of `(vertices, faces)` tuples per batch item.
    """

    def __init__(
        self,
        resolution: int,
        model_channels: List[int],
        latent_channels: int,
        num_blocks: List[int],
        block_type: List[str],
        up_block_type: List[str],
        block_args: List[Dict[str, Any]],
        voxel_margin: float = 0.5,
        use_fp16: bool = False,
    ):
        self.resolution = resolution
        self.voxel_margin = voxel_margin

        super().__init__(
            7,
            model_channels,
            latent_channels,
            num_blocks,
            block_type,
            up_block_type,
            block_args,
            use_fp16,
        )

    def set_resolution(self, resolution: int) -> None:
        self.resolution = resolution

    def forward(
        self,
        x: sp.SparseTensor,
        gt_intersected: Optional[sp.SparseTensor] = None,
        **kwargs,
    ):
        decoded = super().forward(x, **kwargs)

        if self.training:
            raise NotImplementedError(
                "FlexiDualGridVaeDecoder training-mode path is not used in Arbor. "
                "Switch decoder to eval mode for inference/decode."
            )

        out_list = list(decoded) if isinstance(decoded, tuple) else [decoded]
        h = out_list[0]

        vertices = h.replace((1 + 2 * self.voxel_margin) * F.sigmoid(h.feats[..., 0:3]) - self.voxel_margin)
        intersected = h.replace(h.feats[..., 3:6] > 0)
        quad_lerp = h.replace(F.softplus(h.feats[..., 6:7]))

        meshes = []
        for v, i, q in zip(vertices, intersected, quad_lerp):
            coords = v.coords[:, 1:] if v.coords.shape[-1] == 4 else v.coords
            mesh_tuple = flexible_dual_grid_to_mesh(
                coords,
                v.feats,
                i.feats,
                q.feats,
                aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
                grid_size=self.resolution,
                train=False,
            )
            meshes.append(mesh_tuple)

        out_list[0] = meshes
        return out_list[0] if len(out_list) == 1 else tuple(out_list)
