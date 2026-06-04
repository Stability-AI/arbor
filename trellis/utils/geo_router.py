from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn.functional as F

from ..modules.sparse.attention import full_attn as sparse_full_attn


@dataclass
class GeoRouterContext:
    feats: torch.Tensor
    raw_pos_unit: torch.Tensor
    raw_batch_index: torch.Tensor
    raw_batch_sorted_indices: torch.Tensor
    raw_batch_offsets: torch.Tensor
    raw_counts: torch.Tensor
    raw_grid_coords: torch.Tensor
    raw_grid_sizes: torch.Tensor
    global_indices: torch.Tensor
    global_offsets: torch.Tensor
    dummy_indices: torch.Tensor
    batch_size: int
    query_resolution: int
    region_side: int
    region_shift: int
    region_grid_resolution: int
    num_regions_per_batch: int
    num_global_tokens: int
    stats: Dict[str, float]


@dataclass
class GeoRouterPlan:
    q_sorted_indices: torch.Tensor
    q_offsets: torch.Tensor
    kv_indices: torch.Tensor
    kv_offsets: torch.Tensor
    q_seqlen: torch.Tensor
    kv_seqlen: torch.Tensor
    batch_index: torch.Tensor
    region_ids: torch.Tensor
    group_centers: torch.Tensor
    group_bbox_min: torch.Tensor
    group_bbox_max: torch.Tensor
    stats: Dict[str, float]


def _unit_to_grid(pos_unit: torch.Tensor, grid_resolution: int) -> torch.Tensor:
    eps = torch.finfo(pos_unit.dtype).eps if pos_unit.is_floating_point() else 1e-6
    pos_unit = pos_unit.clamp(min=0.0, max=1.0 - eps)
    return torch.floor(pos_unit * float(grid_resolution)).long().clamp_(0, grid_resolution - 1)


def _encode_grid(grid_coords: torch.Tensor, grid_resolution: int) -> torch.Tensor:
    return (
        grid_coords[:, 0] * (grid_resolution * grid_resolution)
        + grid_coords[:, 1] * grid_resolution
        + grid_coords[:, 2]
    )


def _decode_grid(region_ids: torch.Tensor, grid_resolution: int) -> torch.Tensor:
    xy = grid_resolution * grid_resolution
    x = torch.div(region_ids, xy, rounding_mode="floor")
    rem = region_ids - x * xy
    y = torch.div(rem, grid_resolution, rounding_mode="floor")
    z = rem - y * grid_resolution
    return torch.stack([x, y, z], dim=-1)


def _compute_region_grid_resolution(query_resolution: int, region_side: int) -> int:
    region_side = max(1, int(region_side))
    return max(1, int(math.ceil(float(query_resolution) / float(region_side))))


def _compute_region_ids_from_unit_pos(
    pos_unit: torch.Tensor,
    *,
    query_resolution: int,
    region_side: int,
    region_shift: int,
) -> torch.Tensor:
    region_grid_resolution = _compute_region_grid_resolution(query_resolution, region_side)
    grid_coords = _unit_to_grid(pos_unit, query_resolution)
    if query_resolution > 1 and region_shift:
        grid_coords = (grid_coords + int(region_shift)) % int(query_resolution)
    region_coords = torch.div(grid_coords, int(region_side), rounding_mode="floor").clamp_(0, region_grid_resolution - 1)
    return _encode_grid(region_coords, region_grid_resolution)


def flatten_geo_tokens(geo_tokens: Optional[dict]):
    if geo_tokens is None:
        return None

    if "flat_feats" in geo_tokens and "flat_pos" in geo_tokens and "flat_batch_index" in geo_tokens:
        feats = geo_tokens["flat_feats"]
        pos = geo_tokens["flat_pos"]
        batch_index = geo_tokens["flat_batch_index"].long()
        counts = geo_tokens.get("counts")
        if counts is None:
            batch_size = int(batch_index.max().item()) + 1 if batch_index.numel() > 0 else 0
            counts = torch.bincount(batch_index, minlength=batch_size)
        else:
            counts = counts.long()
        pos_scale = geo_tokens.get("pos_scale")
        return {
            "feats": feats,
            "pos": pos,
            "coords": geo_tokens.get("flat_coords"),
            "batch_index": batch_index,
            "counts": counts,
            "pos_scale": pos_scale,
        }

    feats = geo_tokens.get("feats")
    pos = geo_tokens.get("pos")
    if feats is None or pos is None:
        return None

    mask = geo_tokens.get("mask")
    if mask is None:
        mask = torch.ones(feats.shape[:2], dtype=torch.bool, device=feats.device)
    else:
        mask = mask.bool()

    valid = mask.nonzero(as_tuple=False)
    batch_size = int(mask.shape[0])
    if valid.numel() == 0:
        feat_dim = int(feats.shape[-1])
        return {
            "feats": feats.new_zeros((0, feat_dim)),
            "pos": pos.new_zeros((0, pos.shape[-1])),
            "batch_index": torch.zeros(0, dtype=torch.long, device=feats.device),
            "counts": torch.zeros(batch_size, dtype=torch.long, device=feats.device),
            "pos_scale": geo_tokens.get("pos_scale"),
        }

    batch_index = valid[:, 0].long()
    token_index = valid[:, 1].long()
    coords = geo_tokens.get("coords")
    flat_coords = coords[batch_index, token_index] if coords is not None else None
    return {
        "feats": feats[batch_index, token_index],
        "pos": pos[batch_index, token_index],
        "coords": flat_coords,
        "batch_index": batch_index,
        "counts": torch.bincount(batch_index, minlength=batch_size),
        "pos_scale": geo_tokens.get("pos_scale"),
    }


def _counts_to_offsets(counts: torch.Tensor) -> torch.Tensor:
    if counts.numel() == 0:
        return torch.zeros(1, dtype=torch.long, device=counts.device)
    offsets = torch.zeros(counts.shape[0] + 1, dtype=torch.long, device=counts.device)
    offsets[1:] = torch.cumsum(counts.long(), dim=0)
    return offsets


def _expand_ranges(starts: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    if starts.numel() == 0:
        return torch.zeros(0, dtype=torch.long, device=starts.device)

    starts = starts.long()
    lengths = lengths.long()
    total = int(lengths.sum().item())
    if total <= 0:
        return torch.zeros(0, dtype=torch.long, device=starts.device)

    offsets = torch.cumsum(lengths, dim=0) - lengths
    row_ids = torch.repeat_interleave(
        torch.arange(starts.shape[0], device=starts.device, dtype=torch.long),
        lengths,
    )
    rel = torch.arange(total, device=starts.device, dtype=torch.long) - torch.repeat_interleave(offsets, lengths)
    return starts[row_ids] + rel


def build_query_cell_source_index(
    *,
    raw_batch_index: torch.Tensor,
    raw_grid_coords: torch.Tensor,
    raw_grid_sizes: torch.Tensor,
    query_resolution: int,
):
    index_device = torch.device("cpu")
    if raw_grid_coords.numel() == 0:
        empty = torch.zeros(0, dtype=torch.long, device=index_device)
        return empty, empty, torch.zeros(1, dtype=torch.long, device=index_device), empty

    grid_resolution = int(query_resolution)
    num_cells_per_batch = int(grid_resolution ** 3)
    expanded_cell_ids = []
    expanded_source_indices = []

    raw_batch_index = raw_batch_index.to(device=index_device, dtype=torch.long)
    raw_grid_coords = raw_grid_coords.to(device=index_device, dtype=torch.long)
    raw_grid_sizes = raw_grid_sizes.to(device=index_device, dtype=torch.long).clamp_min_(1)

    for idx in range(int(raw_grid_coords.shape[0])):
        src_res = int(raw_grid_sizes[idx].item())
        bx = int(raw_batch_index[idx].item())
        gx, gy, gz = raw_grid_coords[idx].tolist()
        qmin = torch.tensor([(gx * grid_resolution) // src_res, (gy * grid_resolution) // src_res, (gz * grid_resolution) // src_res], dtype=torch.long, device=index_device)
        qmax = torch.tensor([(((gx + 1) * grid_resolution) + src_res - 1) // src_res - 1, (((gy + 1) * grid_resolution) + src_res - 1) // src_res - 1, (((gz + 1) * grid_resolution) + src_res - 1) // src_res - 1], dtype=torch.long, device=index_device).clamp_(0, grid_resolution - 1)
        xs = torch.arange(int(qmin[0].item()), int(qmax[0].item()) + 1, dtype=torch.long, device=index_device)
        ys = torch.arange(int(qmin[1].item()), int(qmax[1].item()) + 1, dtype=torch.long, device=index_device)
        zs = torch.arange(int(qmin[2].item()), int(qmax[2].item()) + 1, dtype=torch.long, device=index_device)
        coords = torch.cartesian_prod(xs, ys, zs)
        cell_ids = bx * num_cells_per_batch + _encode_grid(coords, grid_resolution)
        expanded_cell_ids.append(cell_ids)
        expanded_source_indices.append(torch.full((cell_ids.shape[0],), idx, dtype=torch.long, device=index_device))

    expanded_cell_ids = torch.cat(expanded_cell_ids, dim=0)
    expanded_source_indices = torch.cat(expanded_source_indices, dim=0)
    order = torch.argsort(expanded_cell_ids)
    sorted_cell_ids = expanded_cell_ids[order]
    sorted_source_indices = expanded_source_indices[order]
    unique_cell_ids, cell_counts = torch.unique_consecutive(sorted_cell_ids, return_counts=True)
    cell_offsets = _counts_to_offsets(cell_counts.long())
    return unique_cell_ids.long(), cell_counts.long(), cell_offsets.long(), sorted_source_indices.long()


def build_geo_router_context(
    geo_tokens: Optional[dict],
    geo_proj,
    geo_pos_embedder,
    dtype: torch.dtype,
    query_resolution: int,
    region_side: int,
    num_global_tokens: int,
    region_shift: int = 0,
) -> Optional[GeoRouterContext]:
    flat = flatten_geo_tokens(geo_tokens)
    if flat is None:
        return None

    real_flat_feats = flat["feats"]
    real_flat_pos = flat["pos"]
    real_batch_index = flat["batch_index"]
    counts = flat["counts"].long()
    pos_scale = flat.get("pos_scale")
    batch_size = int(counts.shape[0])
    if batch_size == 0:
        return None

    counts_for_stats = counts.clone()
    empty_batch_ids = torch.nonzero(counts == 0, as_tuple=False).flatten()

    proj_flat_feats = real_flat_feats
    proj_flat_pos = real_flat_pos
    proj_batch_index = real_batch_index
    projected_empty_indices = torch.zeros(0, dtype=torch.long, device=torch.device("cpu"))
    real_token_count = int(real_flat_feats.shape[0])

    if empty_batch_ids.numel() > 0:
        feat_dim = int(real_flat_feats.shape[-1]) if real_flat_feats.ndim == 2 else int(geo_proj.in_features)
        pos_dim = int(real_flat_pos.shape[-1]) if real_flat_pos.ndim == 2 else 3
        dummy_feats = torch.zeros(
            (empty_batch_ids.numel(), feat_dim),
            dtype=real_flat_feats.dtype if real_flat_feats.numel() > 0 else torch.float32,
            device=counts.device,
        )
        dummy_pos = torch.zeros(
            (empty_batch_ids.numel(), pos_dim),
            dtype=real_flat_pos.dtype if real_flat_pos.numel() > 0 else torch.float32,
            device=counts.device,
        )
        proj_flat_feats = torch.cat([proj_flat_feats, dummy_feats], dim=0)
        proj_flat_pos = torch.cat([proj_flat_pos, dummy_pos], dim=0)
        proj_batch_index = torch.cat(
            [
                proj_batch_index,
                empty_batch_ids.to(device=proj_batch_index.device, dtype=proj_batch_index.dtype),
            ],
            dim=0,
        )
        projected_empty_indices = torch.arange(
            real_token_count,
            real_token_count + empty_batch_ids.numel(),
            device=torch.device("cpu"),
            dtype=torch.long,
        )

    region_grid_resolution = _compute_region_grid_resolution(query_resolution, region_side)
    num_regions_per_batch = region_grid_resolution**3
    index_device = torch.device("cpu")

    real_pos_unit = (real_flat_pos.detach().to(device=index_device, dtype=torch.float32) + 0.5).clamp(0.0, 1.0)
    real_batch_index_cpu = real_batch_index.detach().to(device=index_device, dtype=torch.long)
    flat_coords = flat.get("coords")
    if flat_coords is not None:
        real_grid_coords = flat_coords.detach().to(device=index_device, dtype=torch.long)
    else:
        real_grid_coords = torch.floor(real_pos_unit * float(query_resolution)).long().clamp_(0, int(query_resolution) - 1)

    if pos_scale is None:
        real_grid_sizes = torch.full((real_token_count,), int(query_resolution), dtype=torch.long, device=index_device)
    else:
        pos_scale_cpu = pos_scale.detach().to(device=index_device, dtype=torch.float32)
        if pos_scale_cpu.ndim == 0:
            pos_scale_cpu = pos_scale_cpu.unsqueeze(0).expand(batch_size)
        elif pos_scale_cpu.ndim > 1:
            pos_scale_cpu = pos_scale_cpu.view(pos_scale_cpu.shape[0])
        real_grid_sizes = pos_scale_cpu[real_batch_index_cpu].round().long().clamp_min_(1) if real_token_count > 0 else torch.zeros(0, dtype=torch.long, device=index_device)

    if real_token_count > 0:
        raw_batch_order = torch.argsort(real_batch_index_cpu)
        raw_batch_sorted_indices = torch.arange(real_token_count, device=index_device, dtype=torch.long)[raw_batch_order]
        raw_batch_counts = torch.bincount(real_batch_index_cpu, minlength=batch_size)
    else:
        raw_batch_sorted_indices = torch.zeros(0, dtype=torch.long, device=index_device)
        raw_batch_counts = torch.zeros(batch_size, dtype=torch.long, device=index_device)
    raw_batch_offsets = _counts_to_offsets(raw_batch_counts)

    if proj_flat_feats.numel() > 0:
        geo_feats = geo_proj(proj_flat_feats.type(dtype))
        if pos_scale is None:
            pos_scaled = (proj_flat_pos + 0.5) * float(query_resolution)
        else:
            if not torch.is_tensor(pos_scale):
                pos_scale = torch.tensor(pos_scale, device=proj_flat_pos.device, dtype=proj_flat_pos.dtype)
            pos_scale = pos_scale.to(device=proj_flat_pos.device, dtype=proj_flat_pos.dtype)
            if pos_scale.ndim == 0:
                pos_scale = pos_scale.unsqueeze(0).expand(batch_size)
            elif pos_scale.ndim > 1:
                pos_scale = pos_scale.view(pos_scale.shape[0])
            pos_scaled = (proj_flat_pos + 0.5) * pos_scale[proj_batch_index].unsqueeze(-1)
        pos_emb = geo_pos_embedder(pos_scaled.reshape(-1, proj_flat_pos.shape[-1]))
        geo_feats = geo_feats + pos_emb.type(dtype)
    else:
        geo_feats = torch.zeros((0, geo_proj.out_features), dtype=dtype, device=counts.device)

    dummy_indices = torch.empty(batch_size, dtype=torch.long, device=index_device)
    dummy_feats = torch.zeros((batch_size, geo_feats.shape[-1]), dtype=dtype, device=geo_feats.device)
    dummy_start = int(geo_feats.shape[0])
    geo_feats = torch.cat([geo_feats, dummy_feats], dim=0)
    generic_dummy_indices = torch.arange(dummy_start, dummy_start + batch_size, device=index_device, dtype=torch.long)
    dummy_indices.copy_(generic_dummy_indices)
    if empty_batch_ids.numel() > 0:
        dummy_indices[empty_batch_ids.cpu()] = projected_empty_indices

    stats = {
        "batch_size": float(batch_size),
        "geo_router_query_resolution": float(query_resolution),
        "geo_router_region_side": float(region_side),
        "geo_router_region_shift": float(region_shift),
        "geo_router_region_grid_resolution": float(region_grid_resolution),
        "geo_router_global_tokens_avg": 0.0,
        "geo_router_tokens_per_batch_avg": float(counts_for_stats.float().mean().item()) if counts_for_stats.numel() > 0 else 0.0,
        "geo_router_empty_batch_count": float(empty_batch_ids.numel()),
    }
    return GeoRouterContext(
        feats=geo_feats,
        raw_pos_unit=real_pos_unit,
        raw_batch_index=real_batch_index_cpu,
        raw_batch_sorted_indices=raw_batch_sorted_indices,
        raw_batch_offsets=raw_batch_offsets,
        raw_counts=counts_for_stats.detach().to(device=index_device, dtype=torch.long),
        raw_grid_coords=real_grid_coords,
        raw_grid_sizes=real_grid_sizes,
        global_indices=torch.zeros(0, dtype=torch.long, device=index_device),
        global_offsets=torch.zeros(batch_size + 1, dtype=torch.long, device=index_device),
        dummy_indices=dummy_indices,
        batch_size=batch_size,
        query_resolution=int(query_resolution),
        region_side=int(region_side),
        region_shift=int(region_shift),
        region_grid_resolution=int(region_grid_resolution),
        num_regions_per_batch=int(num_regions_per_batch),
        num_global_tokens=int(num_global_tokens),
        stats=stats,
    )


def append_global_summary_tokens(
    geo_context: Optional[GeoRouterContext],
    global_feats: Optional[torch.Tensor],
) -> Optional[GeoRouterContext]:
    if geo_context is None or global_feats is None or global_feats.numel() == 0:
        return geo_context

    if global_feats.ndim != 3:
        raise ValueError(f"global_feats must be [B, S, C], got {tuple(global_feats.shape)}")
    if int(global_feats.shape[0]) != int(geo_context.batch_size):
        raise ValueError(
            f"global summary batch mismatch: got {tuple(global_feats.shape)}, expected batch_size={geo_context.batch_size}"
        )

    batch_size, num_global_tokens, channels = global_feats.shape
    flat_global = global_feats.reshape(batch_size * num_global_tokens, channels)
    start = int(geo_context.feats.shape[0])
    feats = torch.cat([geo_context.feats, flat_global], dim=0)
    global_indices = torch.arange(
        start,
        start + batch_size * num_global_tokens,
        dtype=torch.long,
        device=torch.device("cpu"),
    )
    global_offsets = torch.arange(
        0,
        (batch_size + 1) * num_global_tokens,
        num_global_tokens,
        dtype=torch.long,
        device=torch.device("cpu"),
    )
    stats = dict(geo_context.stats)
    stats["geo_router_global_tokens_avg"] = float(num_global_tokens)
    return GeoRouterContext(
        feats=feats,
        raw_pos_unit=geo_context.raw_pos_unit,
        raw_batch_index=geo_context.raw_batch_index,
        raw_batch_sorted_indices=geo_context.raw_batch_sorted_indices,
        raw_batch_offsets=geo_context.raw_batch_offsets,
        raw_counts=geo_context.raw_counts,
        raw_grid_coords=geo_context.raw_grid_coords,
        raw_grid_sizes=geo_context.raw_grid_sizes,
        global_indices=global_indices,
        global_offsets=global_offsets,
        dummy_indices=geo_context.dummy_indices,
        batch_size=geo_context.batch_size,
        query_resolution=geo_context.query_resolution,
        region_side=geo_context.region_side,
        region_shift=geo_context.region_shift,
        region_grid_resolution=geo_context.region_grid_resolution,
        num_regions_per_batch=geo_context.num_regions_per_batch,
        num_global_tokens=int(num_global_tokens),
        stats=stats,
    )


def lookup_source_grid_assignments(
    *,
    q_batch: torch.Tensor,
    q_pos_unit: torch.Tensor,
    raw_batch_index: torch.Tensor,
    raw_grid_coords: torch.Tensor,
    raw_grid_sizes: torch.Tensor,
) -> Dict[str, torch.Tensor | float]:
    index_device = torch.device("cpu")
    q_batch_cpu = q_batch.detach().to(device=index_device, dtype=torch.long)
    q_pos_unit_cpu = q_pos_unit.detach().to(device=index_device, dtype=torch.float32)
    raw_batch_index_cpu = raw_batch_index.detach().to(device=index_device, dtype=torch.long)
    raw_grid_coords_cpu = raw_grid_coords.detach().to(device=index_device, dtype=torch.long)
    raw_grid_sizes_cpu = raw_grid_sizes.detach().to(device=index_device, dtype=torch.long).clamp_min_(1)

    q_count = int(q_batch_cpu.shape[0])
    repr_source_indices = torch.full((q_count,), -1, dtype=torch.long, device=index_device)
    source_counts = torch.zeros((q_count,), dtype=torch.long, device=index_device)
    source_grid_coords = torch.full((q_count, 3), -1, dtype=torch.long, device=index_device)
    source_grid_res = torch.full((q_count,), -1, dtype=torch.long, device=index_device)

    if q_count == 0 or raw_grid_coords_cpu.numel() == 0:
        return {
            "repr_source_indices": repr_source_indices,
            "source_counts": source_counts,
            "source_grid_coords": source_grid_coords,
            "source_grid_res": source_grid_res,
            "stats": {
                "geo_router_local_feature_queries": float(q_count),
                "geo_router_local_feature_exact_queries": 0.0,
                "geo_router_local_feature_halo_queries": 0.0,
                "geo_router_local_feature_empty_queries": float(q_count),
                "geo_router_local_feature_exact_rate": 0.0,
                "geo_router_local_feature_halo_rate": 0.0,
                "geo_router_local_feature_empty_rate": 1.0 if q_count > 0 else 0.0,
                "geo_router_local_feature_mean_source_tokens": 0.0,
                "geo_router_local_feature_p50_source_tokens": 0.0,
                "geo_router_local_feature_p90_source_tokens": 0.0,
                "geo_router_local_feature_max_source_tokens": 0.0,
                "geo_router_local_feature_duplicate_source_buckets": 0.0,
                "geo_router_local_feature_mixed_src_res_batches": 0.0,
            },
        }

    duplicate_source_buckets = 0
    mixed_src_res_batches = 0
    eps = torch.finfo(q_pos_unit_cpu.dtype).eps
    q_pos_unit_cpu = q_pos_unit_cpu.clamp(0.0, 1.0 - eps)

    for batch_idx in torch.unique(q_batch_cpu).tolist():
        q_ids = torch.nonzero(q_batch_cpu == int(batch_idx), as_tuple=False).flatten()
        raw_ids = torch.nonzero(raw_batch_index_cpu == int(batch_idx), as_tuple=False).flatten()
        if raw_ids.numel() == 0:
            continue

        batch_res_vals, batch_res_counts = torch.unique(raw_grid_sizes_cpu[raw_ids], return_counts=True)
        src_res = int(batch_res_vals[torch.argmax(batch_res_counts)].item())
        if batch_res_vals.numel() > 1:
            mixed_src_res_batches += 1
            raw_ids = raw_ids[raw_grid_sizes_cpu[raw_ids] == src_res]

        batch_src_coords = raw_grid_coords_cpu[raw_ids]
        batch_cell_ids = _encode_grid(batch_src_coords, src_res)
        order = torch.argsort(batch_cell_ids)
        sorted_cell_ids = batch_cell_ids[order]
        sorted_raw_ids = raw_ids[order]
        unique_cell_ids, cell_counts = torch.unique_consecutive(sorted_cell_ids, return_counts=True)
        cell_offsets = _counts_to_offsets(cell_counts.long())
        rep_raw_ids = sorted_raw_ids[cell_offsets[:-1]]
        duplicate_source_buckets += int((cell_counts > 1).sum().item())

        q_src_coords = _unit_to_grid(q_pos_unit_cpu[q_ids], src_res)
        q_cell_ids = _encode_grid(q_src_coords, src_res)
        lookup = torch.searchsorted(unique_cell_ids, q_cell_ids)
        valid = (
            (lookup >= 0)
            & (lookup < unique_cell_ids.shape[0])
            & (unique_cell_ids[lookup.clamp_max(max(int(unique_cell_ids.shape[0]) - 1, 0))] == q_cell_ids)
        )
        if bool(valid.any()):
            matched_q_ids = q_ids[valid]
            cell_idx = lookup[valid]
            repr_source_indices[matched_q_ids] = rep_raw_ids[cell_idx]
            source_counts[matched_q_ids] = cell_counts[cell_idx]
            source_grid_coords[matched_q_ids] = q_src_coords[valid]
            source_grid_res[matched_q_ids] = int(src_res)

    exact_queries = int((repr_source_indices >= 0).sum().item())
    empty_queries = int(q_count - exact_queries)
    source_counts_f = source_counts.float()
    stats = {
        "geo_router_local_feature_queries": float(q_count),
        "geo_router_local_feature_exact_queries": float(exact_queries),
        "geo_router_local_feature_halo_queries": 0.0,
        "geo_router_local_feature_empty_queries": float(empty_queries),
        "geo_router_local_feature_exact_rate": float(exact_queries) / float(max(q_count, 1)),
        "geo_router_local_feature_halo_rate": 0.0,
        "geo_router_local_feature_empty_rate": float(empty_queries) / float(max(q_count, 1)),
        "geo_router_local_feature_mean_source_tokens": float(source_counts_f.mean().item()) if source_counts_f.numel() > 0 else 0.0,
        "geo_router_local_feature_p50_source_tokens": float(source_counts_f.quantile(0.5).item()) if source_counts_f.numel() > 0 else 0.0,
        "geo_router_local_feature_p90_source_tokens": float(source_counts_f.quantile(0.9).item()) if source_counts_f.numel() > 0 else 0.0,
        "geo_router_local_feature_max_source_tokens": float(source_counts_f.max().item()) if source_counts_f.numel() > 0 else 0.0,
        "geo_router_local_feature_duplicate_source_buckets": float(duplicate_source_buckets),
        "geo_router_local_feature_mixed_src_res_batches": float(mixed_src_res_batches),
    }
    return {
        "repr_source_indices": repr_source_indices,
        "source_counts": source_counts,
        "source_grid_coords": source_grid_coords,
        "source_grid_res": source_grid_res,
        "stats": stats,
    }


def _canonicalize_local_feature_route_mode(route_mode: str) -> str:
    route_mode = str(route_mode).strip().lower()
    aliases = {
        "cell_halo": "source_grid_exact",
        "source_grid_exact": "source_grid_exact",
        "source_grid_bucket": "source_grid_exact",
    }
    if route_mode not in aliases:
        raise ValueError(
            "Decoder local geo feature injection only supports exact source-grid bucket lookup; "
            f"got route_mode={route_mode!r}"
        )
    return aliases[route_mode]


def gather_local_geo_features(
    *,
    q_batch: torch.Tensor,
    q_pos_unit: torch.Tensor,
    geo_context: Optional[GeoRouterContext],
    query_resolution: int,
    route_mode: str = "source_grid_exact",
    halo_radius: int = 1,
) -> tuple[torch.Tensor, Dict[str, float]]:
    if geo_context is None or q_batch.numel() == 0:
        channels = int(geo_context.feats.shape[-1]) if geo_context is not None else 0
        device = geo_context.feats.device if geo_context is not None else q_pos_unit.device
        return (
            torch.zeros((q_batch.shape[0], channels), dtype=geo_context.feats.dtype if geo_context is not None else q_pos_unit.dtype, device=device),
            {
                "geo_router_local_feature_queries": float(q_batch.shape[0]),
                "geo_router_local_feature_exact_queries": 0.0,
                "geo_router_local_feature_halo_queries": 0.0,
                "geo_router_local_feature_empty_queries": float(q_batch.shape[0]),
                "geo_router_local_feature_mean_source_tokens": 0.0,
                "geo_router_local_feature_max_source_tokens": 0.0,
            },
        )

    route_mode = _canonicalize_local_feature_route_mode(route_mode)

    feature_device = geo_context.feats.device
    channels = int(geo_context.feats.shape[-1])
    q_count = int(q_batch.shape[0])
    out = torch.zeros((q_count, channels), dtype=geo_context.feats.dtype, device=feature_device)
    real_token_count = int(geo_context.raw_pos_unit.shape[0])
    if real_token_count == 0:
        return out, {
            "geo_router_local_feature_queries": float(q_count),
            "geo_router_local_feature_exact_queries": 0.0,
            "geo_router_local_feature_halo_queries": 0.0,
            "geo_router_local_feature_empty_queries": float(q_count),
            "geo_router_local_feature_mean_source_tokens": 0.0,
            "geo_router_local_feature_max_source_tokens": 0.0,
        }

    assign = lookup_source_grid_assignments(
        q_batch=q_batch,
        q_pos_unit=q_pos_unit,
        raw_batch_index=geo_context.raw_batch_index,
        raw_grid_coords=geo_context.raw_grid_coords,
        raw_grid_sizes=geo_context.raw_grid_sizes,
    )
    valid = assign["repr_source_indices"] >= 0
    if bool(valid.any()):
        out[torch.nonzero(valid, as_tuple=False).flatten().to(device=feature_device)] = geo_context.feats[
            assign["repr_source_indices"][valid].to(device=feature_device)
        ]
    return out, assign["stats"]


def build_query_region_plan(
    q_batch: torch.Tensor,
    q_pos_unit: torch.Tensor,
    query_resolution: int,
    region_side: int,
    region_shift: int = 0,
) -> Optional[GeoRouterPlan]:
    if q_batch.numel() == 0:
        return None

    index_device = torch.device("cpu")
    q_batch = q_batch.detach().to(device=index_device, dtype=torch.long)
    q_pos_unit = q_pos_unit.detach().to(device=index_device, dtype=torch.float32)
    region_grid_resolution = _compute_region_grid_resolution(query_resolution, region_side)
    num_regions_per_batch = region_grid_resolution**3
    region_ids = _compute_region_ids_from_unit_pos(
        q_pos_unit,
        query_resolution=int(query_resolution),
        region_side=int(region_side),
        region_shift=int(region_shift),
    )
    global_region_ids = q_batch.long() * num_regions_per_batch + region_ids
    q_indices = torch.arange(q_batch.shape[0], device=index_device, dtype=torch.long)
    order = torch.argsort(global_region_ids)
    q_sorted_indices = q_indices[order]
    q_pos_sorted = q_pos_unit[q_sorted_indices]
    sorted_global_region_ids = global_region_ids[order]
    unique_group_ids, q_seqlen = torch.unique_consecutive(sorted_global_region_ids, return_counts=True)
    q_offsets = _counts_to_offsets(q_seqlen)

    group_centers = torch.zeros((unique_group_ids.shape[0], q_pos_unit.shape[-1]), dtype=q_pos_unit.dtype, device=index_device)
    group_bbox_min = torch.zeros_like(group_centers)
    group_bbox_max = torch.zeros_like(group_centers)
    for group_idx in range(unique_group_ids.shape[0]):
        start = int(q_offsets[group_idx].item())
        end = int(q_offsets[group_idx + 1].item())
        group_points = q_pos_sorted[start:end]
        group_centers[group_idx] = group_points.mean(dim=0)
        group_bbox_min[group_idx] = group_points.min(dim=0).values
        group_bbox_max[group_idx] = group_points.max(dim=0).values

    return GeoRouterPlan(
        q_sorted_indices=q_sorted_indices,
        q_offsets=q_offsets,
        kv_indices=torch.zeros(0, dtype=torch.long, device=index_device),
        kv_offsets=torch.zeros(q_seqlen.shape[0] + 1, dtype=torch.long, device=index_device),
        q_seqlen=q_seqlen.long(),
        kv_seqlen=torch.zeros_like(q_seqlen.long()),
        batch_index=(unique_group_ids // num_regions_per_batch).long(),
        region_ids=(unique_group_ids % num_regions_per_batch).long(),
        group_centers=group_centers,
        group_bbox_min=group_bbox_min,
        group_bbox_max=group_bbox_max,
        stats={},
    )


def build_geo_route_plan(
    query_plan: Optional[GeoRouterPlan],
    geo_context: Optional[GeoRouterContext],
    local_k: int,
    use_multi_anchor: bool = False,
    route_mode: str = "knn",
    halo_radius: int = 1,
) -> Optional[GeoRouterPlan]:
    if query_plan is None or geo_context is None or query_plan.q_seqlen.numel() == 0:
        return query_plan

    timing_t0 = time.perf_counter()
    device = geo_context.feats.device
    index_device = torch.device("cpu")
    num_groups = int(query_plan.q_seqlen.shape[0])
    group_batch = query_plan.batch_index.to(dtype=torch.long, device=index_device)
    group_centers = query_plan.group_centers.to(dtype=torch.float32, device=index_device)
    route_mode = str(route_mode)
    halo_radius = max(0, int(halo_radius))

    local_counts = torch.zeros(num_groups, dtype=torch.long, device=index_device)
    local_group_ids_parts = []
    local_token_indices_parts = []
    local_k = max(0, int(local_k))
    multi_anchor = bool(use_multi_anchor)
    anchor_count = 1
    exact_group_count = 0
    halo_group_count = 0
    empty_group_count = 0

    def _build_group_anchors(center: torch.Tensor, bbox_min: torch.Tensor, bbox_max: torch.Tensor) -> torch.Tensor:
        if not multi_anchor:
            return center.unsqueeze(0)
        corners = torch.cartesian_prod(
            torch.tensor([0.0, 1.0], dtype=center.dtype, device=center.device),
            torch.tensor([0.0, 1.0], dtype=center.dtype, device=center.device),
            torch.tensor([0.0, 1.0], dtype=center.dtype, device=center.device),
        )
        corner_points = bbox_min.unsqueeze(0) * (1.0 - corners) + bbox_max.unsqueeze(0) * corners
        return torch.cat([center.unsqueeze(0), corner_points], dim=0)

    if route_mode == "cell_halo":
        raw_region_ids = _compute_region_ids_from_unit_pos(
            geo_context.raw_pos_unit,
            query_resolution=int(geo_context.query_resolution),
            region_side=int(geo_context.region_side),
            region_shift=int(geo_context.region_shift),
        )
        raw_global_region_ids = geo_context.raw_batch_index * geo_context.num_regions_per_batch + raw_region_ids
        raw_order = torch.argsort(raw_global_region_ids)
        raw_sorted_global_region_ids = raw_global_region_ids[raw_order]
        raw_sorted_token_indices = torch.arange(
            geo_context.raw_pos_unit.shape[0],
            dtype=torch.long,
            device=index_device,
        )[raw_order]
        unique_raw_region_ids, raw_region_counts = torch.unique_consecutive(
            raw_sorted_global_region_ids,
            return_counts=True,
        )
        raw_region_offsets = _counts_to_offsets(raw_region_counts.long())
        group_region_coords = _decode_grid(
            query_plan.region_ids.to(dtype=torch.long, device=index_device),
            int(geo_context.region_grid_resolution),
        )

        def _lookup_cell_tokens(global_region_id: int) -> torch.Tensor:
            lookup = torch.searchsorted(unique_raw_region_ids, torch.tensor([global_region_id], dtype=torch.long, device=index_device))
            if lookup.numel() == 0:
                return torch.zeros(0, dtype=torch.long, device=index_device)
            idx = int(lookup.item())
            if idx >= int(unique_raw_region_ids.shape[0]) or int(unique_raw_region_ids[idx].item()) != int(global_region_id):
                return torch.zeros(0, dtype=torch.long, device=index_device)
            start = int(raw_region_offsets[idx].item())
            end = int(raw_region_offsets[idx + 1].item())
            return raw_sorted_token_indices[start:end]

        for group_idx in range(num_groups):
            batch_idx = int(group_batch[group_idx].item())
            region_id = int(query_plan.region_ids[group_idx].item())
            global_region_id = batch_idx * geo_context.num_regions_per_batch + region_id

            selected = _lookup_cell_tokens(global_region_id)
            if selected.numel() > 0:
                exact_group_count += 1
            elif halo_radius > 0:
                region_coord = group_region_coords[group_idx]
                halo_parts = []
                for dx in range(-halo_radius, halo_radius + 1):
                    for dy in range(-halo_radius, halo_radius + 1):
                        for dz in range(-halo_radius, halo_radius + 1):
                            if dx == 0 and dy == 0 and dz == 0:
                                continue
                            nbr = region_coord + torch.tensor([dx, dy, dz], dtype=torch.long, device=index_device)
                            if bool(((nbr < 0) | (nbr >= geo_context.region_grid_resolution)).any()):
                                continue
                            nbr_region_id = int(_encode_grid(nbr.view(1, 3), geo_context.region_grid_resolution).item())
                            nbr_global_region_id = batch_idx * geo_context.num_regions_per_batch + nbr_region_id
                            nbr_tokens = _lookup_cell_tokens(nbr_global_region_id)
                            if nbr_tokens.numel() > 0:
                                halo_parts.append(nbr_tokens)
                if halo_parts:
                    selected = torch.cat(halo_parts, dim=0)
                    halo_group_count += 1

            if selected.numel() == 0:
                empty_group_count += 1
                continue

            if local_k > 0 and selected.numel() > local_k:
                selected = selected[:local_k]
            local_group_ids_parts.append(torch.full((selected.numel(),), group_idx, dtype=torch.long, device=index_device))
            local_token_indices_parts.append(selected)
            local_counts[group_idx] = int(selected.numel())
        anchor_count = 1
    elif route_mode == "knn":
        for batch_idx in range(geo_context.batch_size):
            group_ids = torch.nonzero(group_batch == batch_idx, as_tuple=False).flatten()
            if group_ids.numel() == 0 or local_k <= 0:
                continue

            raw_start = int(geo_context.raw_batch_offsets[batch_idx].item())
            raw_end = int(geo_context.raw_batch_offsets[batch_idx + 1].item())
            if raw_end <= raw_start:
                continue

            raw_token_indices = geo_context.raw_batch_sorted_indices[raw_start:raw_end]
            raw_pos = geo_context.raw_pos_unit[raw_token_indices]
            k = min(local_k, int(raw_token_indices.numel()))
            if k <= 0:
                continue

            if not multi_anchor:
                dists = torch.cdist(group_centers[group_ids], raw_pos)
                nearest_local = torch.topk(dists, k=k, largest=False, dim=1).indices
                local_group_ids_parts.append(group_ids.repeat_interleave(k))
                local_token_indices_parts.append(raw_token_indices[nearest_local.reshape(-1)])
                local_counts[group_ids] = k
                anchor_count = 1
                continue

            batch_bbox_min = query_plan.group_bbox_min[group_ids]
            batch_bbox_max = query_plan.group_bbox_max[group_ids]
            batch_centers = group_centers[group_ids]
            anchor_count = 9
            anchors = torch.stack(
                [
                    _build_group_anchors(center=center, bbox_min=bmin, bbox_max=bmax)
                    for center, bmin, bmax in zip(batch_centers, batch_bbox_min, batch_bbox_max)
                ],
                dim=0,
            )
            dists = torch.cdist(anchors.reshape(-1, anchors.shape[-1]), raw_pos)
            dists = dists.reshape(anchors.shape[0], anchor_count, raw_pos.shape[0])
            min_anchor_dists = dists.min(dim=1).values
            nearest_local = torch.topk(min_anchor_dists, k=k, largest=False, dim=1).indices
            local_group_ids_parts.append(group_ids.repeat_interleave(k))
            local_token_indices_parts.append(raw_token_indices[nearest_local.reshape(-1)])
            local_counts[group_ids] = k
    else:
        raise ValueError(f"Unsupported geo router route_mode: {route_mode}")
    t_after_knn = time.perf_counter()

    summary_starts = geo_context.global_offsets[group_batch]
    summary_ends = geo_context.global_offsets[group_batch + 1]
    summary_counts = summary_ends - summary_starts

    kv_seqlen = local_counts + summary_counts
    empty_groups = kv_seqlen == 0
    kv_seqlen = kv_seqlen.clone()
    kv_seqlen[empty_groups] = 1
    kv_offsets = _counts_to_offsets(kv_seqlen)
    kv_indices = torch.empty(int(kv_offsets[-1].item()), dtype=torch.long, device=index_device)

    if local_group_ids_parts:
        local_group_ids = torch.cat(local_group_ids_parts, dim=0)
        local_token_indices = torch.cat(local_token_indices_parts, dim=0)
        local_group_offsets = _counts_to_offsets(
            torch.bincount(local_group_ids, minlength=num_groups).to(dtype=torch.long, device=index_device)
        )
        local_rel = torch.arange(local_group_ids.shape[0], device=index_device, dtype=torch.long) - local_group_offsets[local_group_ids]
        dst = kv_offsets[:-1][local_group_ids] + local_rel
        kv_indices[dst] = local_token_indices
    t_after_local_pack = time.perf_counter()

    valid_summary = summary_counts > 0
    if bool(valid_summary.any()):
        valid_group_ids = torch.nonzero(valid_summary, as_tuple=False).flatten()
        expanded_summary_src = _expand_ranges(summary_starts[valid_summary], summary_counts[valid_summary])
        expanded_summary_group_ids = torch.repeat_interleave(valid_group_ids, summary_counts[valid_summary])
        summary_group_offsets = _counts_to_offsets(
            torch.bincount(expanded_summary_group_ids, minlength=num_groups).to(dtype=torch.long, device=index_device)
        )
        summary_rel = (
            torch.arange(expanded_summary_group_ids.shape[0], device=index_device, dtype=torch.long)
            - summary_group_offsets[expanded_summary_group_ids]
        )
        dst = kv_offsets[:-1][expanded_summary_group_ids] + local_counts[expanded_summary_group_ids] + summary_rel
        kv_indices[dst] = geo_context.global_indices[expanded_summary_src]
    t_after_summary_pack = time.perf_counter()

    if bool(empty_groups.any()):
        kv_indices[kv_offsets[:-1][empty_groups]] = geo_context.dummy_indices[group_batch[empty_groups]]
    t_after_dummy = time.perf_counter()

    q_sorted_indices_dev = query_plan.q_sorted_indices.to(device=device)
    q_offsets_dev = query_plan.q_offsets.to(device=device)
    kv_indices_dev = kv_indices.to(device=device)
    kv_offsets_dev = kv_offsets.to(device=device)
    q_seqlen_dev = query_plan.q_seqlen.to(device=device)
    kv_seqlen_dev = kv_seqlen.to(device=device)
    batch_index_dev = query_plan.batch_index.to(device=device)
    region_ids_dev = query_plan.region_ids.to(device=device)
    group_centers_dev = query_plan.group_centers.to(device=device)
    t_after_transfer = time.perf_counter()

    stats = {
        **geo_context.stats,
        "geo_router_region_groups": float(num_groups),
        "geo_router_route_groups": float(num_groups),
        "geo_router_multi_anchor": float(1.0 if multi_anchor else 0.0),
        "geo_router_anchor_count": float(anchor_count),
        "geo_router_route_mode_cell_halo": float(1.0 if route_mode == "cell_halo" else 0.0),
        "geo_router_exact_groups": float(exact_group_count),
        "geo_router_halo_groups": float(halo_group_count),
        "geo_router_empty_groups": float(empty_group_count),
        "geo_router_halo_radius": float(halo_radius),
        "geo_router_queries_per_group_avg": float(query_plan.q_seqlen.float().mean().item()),
        "geo_router_kv_tokens_per_group_avg": float(kv_seqlen.float().mean().item()),
        "geo_router_local_tokens_per_group_avg": float(local_counts.float().mean().item()),
        "geo_router_global_tokens_per_group_avg": float(summary_counts.float().mean().item()),
        "geo_router_kv_tokens_max": float(kv_seqlen.max().item() if kv_seqlen.numel() > 0 else 0),
        "geo_router_local_k": float(local_k),
        "geo_router_knn_s": float(t_after_knn - timing_t0),
        "geo_router_local_pack_s": float(t_after_local_pack - t_after_knn),
        "geo_router_global_pack_s": float(t_after_summary_pack - t_after_local_pack),
        "geo_router_finalize_s": float(t_after_dummy - t_after_summary_pack),
        "geo_router_transfer_s": float(t_after_transfer - t_after_dummy),
    }
    return GeoRouterPlan(
        q_sorted_indices=q_sorted_indices_dev,
        q_offsets=q_offsets_dev,
        kv_indices=kv_indices_dev,
        kv_offsets=kv_offsets_dev,
        q_seqlen=q_seqlen_dev,
        kv_seqlen=kv_seqlen_dev,
        batch_index=batch_index_dev,
        region_ids=region_ids_dev,
        group_centers=group_centers_dev,
        group_bbox_min=query_plan.group_bbox_min.to(device=device),
        group_bbox_max=query_plan.group_bbox_max.to(device=device),
        stats=stats,
    )


def _packed_varlen_kv_attention(
    q: torch.Tensor,
    kv: torch.Tensor,
    q_seqlen: torch.Tensor,
    kv_seqlen: torch.Tensor,
) -> torch.Tensor:
    if q.numel() == 0:
        return q

    device = q.device
    if sparse_full_attn.ATTN == "xformers":
        block_diag_mask_ctor = getattr(sparse_full_attn.xops.fmha, "BlockDiagonalMask", None)
        if block_diag_mask_ctor is None:
            from xformers.ops.fmha.attn_bias import BlockDiagonalMask as block_diag_mask_ctor
        q_x = q.unsqueeze(0)
        k_x, v_x = kv.unbind(dim=1)
        k_x = k_x.unsqueeze(0)
        v_x = v_x.unsqueeze(0)
        mask = block_diag_mask_ctor.from_seqlens(
            q_seqlen.tolist(),
            kv_seqlen.tolist(),
        )
        return sparse_full_attn.xops.memory_efficient_attention(q_x, k_x, v_x, mask)[0]

    if sparse_full_attn.ATTN == "flash_attn":
        q_seqlen_t = q_seqlen.to(dtype=torch.int32, device=device)
        kv_seqlen_t = kv_seqlen.to(dtype=torch.int32, device=device)
        cu_seqlens_q = torch.cat(
            [
                torch.zeros(1, dtype=torch.int32, device=device),
                torch.cumsum(q_seqlen_t, dim=0).to(torch.int32),
            ],
            dim=0,
        )
        cu_seqlens_kv = torch.cat(
            [
                torch.zeros(1, dtype=torch.int32, device=device),
                torch.cumsum(kv_seqlen_t, dim=0).to(torch.int32),
            ],
            dim=0,
        )
        try:
            return sparse_full_attn.flash_attn.flash_attn_varlen_kvpacked_func(
                q.contiguous(),
                kv.contiguous(),
                cu_seqlens_q,
                cu_seqlens_kv,
                int(q_seqlen_t.max().item()),
                int(kv_seqlen_t.max().item()),
            )
        except RuntimeError as exc:
            if "invalid configuration argument" not in str(exc):
                raise
            out_chunks = []
            q_start = 0
            kv_start = 0
            for q_len, kv_len in zip(q_seqlen.tolist(), kv_seqlen.tolist()):
                q_chunk = q[q_start:q_start + q_len]
                kv_chunk = kv[kv_start:kv_start + kv_len]
                k_chunk, v_chunk = kv_chunk.unbind(dim=1)
                q_chunk = q_chunk.permute(1, 0, 2).unsqueeze(0)
                k_chunk = k_chunk.permute(1, 0, 2).unsqueeze(0)
                v_chunk = v_chunk.permute(1, 0, 2).unsqueeze(0)
                out_chunk = F.scaled_dot_product_attention(q_chunk, k_chunk, v_chunk)
                out_chunks.append(out_chunk.squeeze(0).permute(1, 0, 2))
                q_start += q_len
                kv_start += kv_len
            return torch.cat(out_chunks, dim=0)

    raise ValueError(f"Unknown attention module: {sparse_full_attn.ATTN}")


def routed_geo_cross_attention(
    q_input: torch.Tensor,
    route_plan: Optional[GeoRouterPlan],
    geo_context: Optional[GeoRouterContext],
    attn,
    extra_ctx: Optional[torch.Tensor] = None,
    extra_mask: Optional[torch.Tensor] = None,
    local_ctx_bias: Optional[torch.Tensor] = None,
) -> (torch.Tensor, Dict[str, float]):
    out = torch.zeros_like(q_input)
    if route_plan is None or geo_context is None or route_plan.q_seqlen.numel() == 0:
        return out, {
            "geo_router_region_groups": 0.0,
            "geo_router_route_groups": 0.0,
            "geo_router_queries_per_group_avg": 0.0,
            "geo_router_kv_tokens_per_group_avg": 0.0,
            "geo_router_local_tokens_per_group_avg": 0.0,
            "geo_router_global_tokens_per_group_avg": 0.0,
            "geo_router_kv_tokens_max": 0.0,
        }

    head_dim = q_input.shape[-1] // attn.num_heads
    q = attn.to_q(q_input).reshape(q_input.shape[0], attn.num_heads, head_dim)

    local_feats = geo_context.feats
    if local_ctx_bias is not None:
        local_ctx_bias = local_ctx_bias.to(device=local_feats.device, dtype=local_feats.dtype)
        if local_ctx_bias.ndim == 1:
            local_feats = local_feats + local_ctx_bias.unsqueeze(0)
        else:
            local_feats = local_feats + local_ctx_bias
    kv_all = attn.to_kv(local_feats).reshape(local_feats.shape[0], 2, attn.num_heads, head_dim)

    extra_kv = None
    if extra_ctx is not None:
        if extra_ctx.ndim != 3:
            raise ValueError(f"extra_ctx must be [B,S,C], got {tuple(extra_ctx.shape)}")
        if int(extra_ctx.shape[0]) != int(geo_context.batch_size):
            raise ValueError(
                f"extra_ctx batch mismatch: got {tuple(extra_ctx.shape)}, expected batch_size={geo_context.batch_size}"
            )
        extra_ctx = extra_ctx.to(device=local_feats.device, dtype=local_feats.dtype)
        if extra_mask is None:
            extra_mask = torch.ones(extra_ctx.shape[:2], dtype=torch.bool, device=extra_ctx.device)
        else:
            extra_mask = extra_mask.to(device=extra_ctx.device, dtype=torch.bool)
            if tuple(extra_mask.shape) != tuple(extra_ctx.shape[:2]):
                raise ValueError(
                    f"extra_mask shape mismatch: got {tuple(extra_mask.shape)}, expected {tuple(extra_ctx.shape[:2])}"
                )
        extra_kv = attn.to_kv(extra_ctx.reshape(-1, extra_ctx.shape[-1])).reshape(
            extra_ctx.shape[0], extra_ctx.shape[1], 2, attn.num_heads, head_dim
        )

    if attn.qk_rms_norm:
        q = attn.q_rms_norm(q)
        k, v = kv_all.unbind(dim=1)
        k = attn.k_rms_norm(k)
        kv_all = torch.stack([k, v], dim=1)
        if extra_kv is not None:
            extra_k, extra_v = extra_kv.unbind(dim=2)
            extra_k = attn.k_rms_norm(extra_k)
            extra_kv = torch.stack([extra_k, extra_v], dim=2)

    packed_q = q[route_plan.q_sorted_indices]
    local_packed_kv = kv_all[route_plan.kv_indices]

    if extra_kv is None:
        packed_kv = local_packed_kv
        kv_seqlen = route_plan.kv_seqlen
        extra_avg = 0.0
        extra_max = 0.0
    else:
        extra_ctx_len = int(extra_ctx.shape[1])
        combined_kv = torch.cat([kv_all, extra_kv.reshape(-1, 2, attn.num_heads, head_dim)], dim=0)

        local_seqlen = route_plan.kv_seqlen.detach().to(device=torch.device("cpu"), dtype=torch.long)
        local_offsets = route_plan.kv_offsets.detach().to(device=torch.device("cpu"), dtype=torch.long)
        batch_index = route_plan.batch_index.detach().to(device=torch.device("cpu"), dtype=torch.long)
        extra_mask_cpu = extra_mask.detach().to(device=torch.device("cpu"), dtype=torch.bool)

        index_device = route_plan.kv_indices.device
        index_dtype = route_plan.kv_indices.dtype
        extra_indices_per_batch = []
        extra_counts_per_batch = []
        for batch_idx in range(int(extra_mask_cpu.shape[0])):
            extra_valid = torch.nonzero(extra_mask_cpu[batch_idx], as_tuple=False).flatten()
            extra_indices_per_batch.append(extra_valid.to(device=index_device, dtype=index_dtype))
            extra_counts_per_batch.append(int(extra_valid.shape[0]))

        kv_seqlen_list = []
        extra_counts_per_group = []
        for group_idx in range(int(route_plan.q_seqlen.shape[0])):
            batch_idx = int(batch_index[group_idx].item())
            extra_len = extra_counts_per_batch[batch_idx]
            kv_seqlen_list.append(int(local_seqlen[group_idx].item()) + extra_len)
            extra_counts_per_group.append(extra_len)

        kv_seqlen = torch.tensor(kv_seqlen_list, dtype=route_plan.kv_seqlen.dtype, device=route_plan.kv_seqlen.device)
        kv_offsets = _counts_to_offsets(kv_seqlen)
        packed_indices = torch.empty(int(kv_offsets[-1].item()), dtype=index_dtype, device=index_device)

        source_base = int(kv_all.shape[0])
        for group_idx in range(int(route_plan.q_seqlen.shape[0])):
            dst_start = int(kv_offsets[group_idx].item())
            local_start = int(local_offsets[group_idx].item())
            local_len = int(local_seqlen[group_idx].item())
            if local_len > 0:
                packed_indices[dst_start:dst_start + local_len] = route_plan.kv_indices[local_start:local_start + local_len]
            batch_idx = int(batch_index[group_idx].item())
            extra_idx = extra_indices_per_batch[batch_idx]
            if extra_idx.numel() > 0:
                extra_start = source_base + batch_idx * extra_ctx_len
                packed_indices[dst_start + local_len:dst_start + local_len + extra_idx.shape[0]] = extra_start + extra_idx

        packed_kv = combined_kv[packed_indices]
        if extra_counts_per_group:
            extra_counts_t = torch.tensor(extra_counts_per_group, dtype=torch.float32)
            extra_avg = float(extra_counts_t.mean().item())
            extra_max = float(extra_counts_t.max().item())
        else:
            extra_avg = 0.0
            extra_max = 0.0

    packed_out = _packed_varlen_kv_attention(
        packed_q,
        packed_kv,
        route_plan.q_seqlen,
        kv_seqlen,
    )
    packed_out = attn.to_out(packed_out.reshape(packed_out.shape[0], -1))
    out[route_plan.q_sorted_indices] = packed_out
    stats = dict(route_plan.stats)
    if extra_kv is not None:
        stats['geo_router_joint_extra_tokens_per_group_avg'] = float(extra_avg)
        stats['geo_router_joint_extra_tokens_max'] = float(extra_max)
    return out, stats
