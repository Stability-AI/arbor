from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from ..modules import sparse as sp


def pick_sparse_num_groups(channels: int) -> int:
    for groups in (32, 16, 8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class SparseGeoPyramidResidualBlock(nn.Module):
    def __init__(self, channels: int, *, resolution: int):
        super().__init__()
        groups = pick_sparse_num_groups(channels)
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
            sp.SparseGroupNorm32(pick_sparse_num_groups(in_channels), in_channels),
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
            sp.SparseGroupNorm32(pick_sparse_num_groups(self.channels_by_level[512]), self.channels_by_level[512]),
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


def unpack_geo_sparse_intersected(intersected: torch.Tensor) -> torch.Tensor:
    if intersected.ndim == 2 and intersected.shape[-1] == 1:
        intersected = intersected[:, 0]
    intersected = intersected.to(dtype=torch.int64)
    bits = [
        ((intersected & 1) != 0).to(torch.float32),
        ((intersected & 2) != 0).to(torch.float32),
        ((intersected & 4) != 0).to(torch.float32),
    ]
    return torch.stack(bits, dim=-1)


def _collect_base_geo_sparse_stats(geo_sparse_memory: Dict[str, Any]) -> Dict[str, float]:
    base_stats = geo_sparse_memory.get("stats", {})
    return {
        str(key): float(value)
        for key, value in base_stats.items()
        if isinstance(value, (int, float, np.integer, np.floating))
    }


def build_geo_sparse_pyramid_input(
    geo_sparse_memory: Dict[str, Any],
    *,
    device: torch.device,
    dtype: torch.dtype,
    use_hermite: bool,
) -> Tuple[Optional[sp.SparseTensor], Dict[str, float], int]:
    samples = geo_sparse_memory.get("samples")
    if not isinstance(samples, list):
        raise ValueError("geo_sparse_memory must contain a 'samples' list")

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
                "geo_sparse_memory signal_attrs must align with voxel_indices: "
                f"coords={tuple(coords.shape)}, attrs={tuple(attrs.shape)}"
            )

        normals = attrs[:, :3] / 127.5 - 1.0
        flags = attrs[:, 3:6].gt(0).to(torch.float32)
        occupancy = torch.ones((coords.shape[0], 1), device=device, dtype=torch.float32)
        feat_parts = [occupancy, normals, flags]

        if use_hermite:
            dual_vertices = sample.get("dual_vertices")
            intersected = sample.get("intersected")
            if dual_vertices is None or intersected is None:
                raise ValueError(
                    "pyramid_v1 sparse encoding requires dual_vertices and intersected attributes"
                )
            dual_vertices = torch.as_tensor(dual_vertices, device=device, dtype=torch.float32)
            if dual_vertices.shape != coords.shape:
                raise ValueError(
                    "geo_sparse_memory dual_vertices must align with voxel_indices: "
                    f"coords={tuple(coords.shape)}, dual_vertices={tuple(dual_vertices.shape)}"
                )
            hermite_offsets = dual_vertices / 127.5 - 1.0
            intersect_bits = unpack_geo_sparse_intersected(torch.as_tensor(intersected, device=device))
            feat_parts.extend([hermite_offsets, intersect_bits])

        voxel_feat = torch.cat(feat_parts, dim=-1).to(dtype=dtype)
        batch_col = torch.full((coords.shape[0], 1), batch_idx, dtype=torch.int32, device=device)
        coord_batches.append(torch.cat([batch_col, coords], dim=-1))
        feat_batches.append(voxel_feat)

    stats = _collect_base_geo_sparse_stats(geo_sparse_memory)
    batch_size = len(samples)
    if len(coord_batches) == 0:
        return None, stats, batch_size

    all_coords = torch.cat(coord_batches, dim=0)
    all_feats = torch.cat(feat_batches, dim=0)
    sparse_input = sp.SparseTensor(all_feats, all_coords, shape=torch.Size([batch_size, all_feats.shape[-1]]))
    stats["geo_sparse_voxels_per_batch"] = float(all_coords.shape[0]) / max(1, batch_size)
    return sparse_input, stats, batch_size


def _linearize_coords(batch_idx: torch.Tensor, coords: torch.Tensor, resolution: int) -> torch.Tensor:
    res = int(resolution)
    x = coords[:, 0].to(torch.long)
    y = coords[:, 1].to(torch.long)
    z = coords[:, 2].to(torch.long)
    b = batch_idx.to(torch.long)
    return (((b * res) + x) * res + y) * res + z


def exact_readout_from_sparse_level(
    source_tensor: sp.SparseTensor,
    *,
    batch_idx: torch.Tensor,
    query_coords: torch.Tensor,
    target_resolution: int,
    source_resolution: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if query_coords.ndim != 2 or query_coords.shape[-1] != 3:
        raise ValueError(f"query_coords must be [N,3], got {tuple(query_coords.shape)}")
    if batch_idx.ndim != 1 or batch_idx.shape[0] != query_coords.shape[0]:
        raise ValueError(
            "batch_idx must be [N] and align with query_coords: "
            f"batch_idx={tuple(batch_idx.shape)}, query_coords={tuple(query_coords.shape)}"
        )

    device = source_tensor.feats.device
    dtype = source_tensor.feats.dtype
    batch_idx = batch_idx.to(device=device, dtype=torch.long)
    query_coords = query_coords.to(device=device, dtype=torch.long)
    source_resolution = int(source_resolution)
    target_resolution = int(target_resolution)
    if target_resolution <= 0 or source_resolution <= 0:
        raise ValueError(
            f"target_resolution and source_resolution must be positive, got {target_resolution}, {source_resolution}"
        )

    mapped = torch.div(
        query_coords * int(source_resolution),
        int(target_resolution),
        rounding_mode="floor",
    ).clamp(0, int(source_resolution) - 1)

    out = torch.zeros((query_coords.shape[0], source_tensor.feats.shape[-1]), device=device, dtype=dtype)
    present = torch.zeros((query_coords.shape[0],), device=device, dtype=torch.bool)
    if source_tensor.coords.numel() == 0 or query_coords.shape[0] == 0:
        return out, present

    source_batch = source_tensor.coords[:, 0].to(torch.long)
    source_coords = source_tensor.coords[:, 1:].to(torch.long)
    source_keys = _linearize_coords(source_batch, source_coords, source_resolution)
    sort_idx = torch.argsort(source_keys)
    sorted_keys = source_keys[sort_idx]
    query_keys = _linearize_coords(batch_idx, mapped, source_resolution)
    pos = torch.searchsorted(sorted_keys, query_keys)
    in_range = pos < sorted_keys.shape[0]
    if bool(in_range.any().item()):
        matched = in_range.clone()
        matched[in_range] = sorted_keys[pos[in_range]] == query_keys[in_range]
        if bool(matched.any().item()):
            source_sel = sort_idx[pos[matched]]
            out[matched] = source_tensor.feats[source_sel]
            present[matched] = True
    return out, present
