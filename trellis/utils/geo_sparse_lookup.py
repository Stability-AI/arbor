import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from .o_voxel_runtime import ensure_repo_o_voxel_on_path


_OVX_EXT = None
_VALID_LOOKUP_MODES = {"probe", "exact_bucket"}


def _get_ovoxel_ext():
    global _OVX_EXT
    if _OVX_EXT is None:
        ensure_repo_o_voxel_on_path()
        import o_voxel  # type: ignore

        _OVX_EXT = o_voxel._C
    return _OVX_EXT


def _validate_lookup_mode(mode: Optional[str]) -> str:
    lookup_mode = str(mode or "probe").strip().lower()
    if lookup_mode not in _VALID_LOOKUP_MODES:
        raise ValueError(
            f"Unsupported geo sparse lookup mode '{mode}'. Expected one of {sorted(_VALID_LOOKUP_MODES)}"
        )
    return lookup_mode


def _init_hashmap_3d(grid_size: int, capacity: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    vol = int(grid_size) * int(grid_size) * int(grid_size)
    if vol < 2**32:
        keys = torch.full((capacity,), torch.iinfo(torch.uint32).max, dtype=torch.uint32, device=device)
    elif vol < 2**64:
        keys = torch.full((capacity,), torch.iinfo(torch.uint64).max, dtype=torch.uint64, device=device)
    else:
        raise ValueError(f"Sparse lookup grid too large for hashmap: {grid_size}^3")
    vals = torch.empty((capacity,), dtype=torch.uint32, device=device)
    return keys, vals


def _build_query_cell_occupancy_masks(
    coords: torch.Tensor,
    attrs: torch.Tensor,
    *,
    resolution: int,
    query_resolution: int,
) -> Dict[str, torch.Tensor]:
    if query_resolution <= 0:
        raise ValueError(f"query_resolution must be positive, got {query_resolution}")
    if resolution % query_resolution != 0:
        raise ValueError(
            "Sparse lookup query grid must divide the source O-Voxel grid exactly: "
            f"resolution={resolution}, query_resolution={query_resolution}"
        )

    cell_span = int(resolution // query_resolution)
    num_cells = int(query_resolution**3)
    cell_coords = torch.div(coords, cell_span, rounding_mode="floor").clamp(0, query_resolution - 1)
    linear = (
        cell_coords[:, 0].to(torch.long) * (query_resolution * query_resolution)
        + cell_coords[:, 1].to(torch.long) * query_resolution
        + cell_coords[:, 2].to(torch.long)
    )

    masks = {
        "query_cell_any": torch.zeros((num_cells,), dtype=torch.bool, device=coords.device),
        "query_cell_hull": torch.zeros((num_cells,), dtype=torch.bool, device=coords.device),
        "query_cell_avoidance": torch.zeros((num_cells,), dtype=torch.bool, device=coords.device),
        "query_cell_touchable": torch.zeros((num_cells,), dtype=torch.bool, device=coords.device),
    }
    masks["query_cell_any"][linear] = True

    if attrs.ndim == 2 and attrs.shape[-1] >= 6:
        hull_mask = attrs[:, 3].gt(0)
        if bool(hull_mask.any().item()):
            masks["query_cell_hull"][linear[hull_mask]] = True
        avoidance_mask = attrs[:, 4].gt(0)
        if bool(avoidance_mask.any().item()):
            masks["query_cell_avoidance"][linear[avoidance_mask]] = True
        touchable_mask = attrs[:, 5].gt(0)
        if bool(touchable_mask.any().item()):
            masks["query_cell_touchable"][linear[touchable_mask]] = True

    return masks


def _build_probe_geo_sparse_memory(
    ovx_packs: Sequence[Dict[str, Any]],
    *,
    device: torch.device,
    resolution: int,
    query_resolution: Optional[int] = None,
) -> Tuple[Dict[str, Any], Dict[str, float]]:
    ext = _get_ovoxel_ext()
    samples: List[Optional[Dict[str, torch.Tensor]]] = []
    active_voxel_counts: List[float] = []
    query_nonempty_cell_rates: List[float] = []
    query_hull_cell_rates: List[float] = []
    query_avoidance_cell_rates: List[float] = []
    query_touchable_cell_rates: List[float] = []

    t0 = time.perf_counter()
    for ovx in ovx_packs:
        coords = ovx.get("voxel_indices")
        attrs = ovx.get("signal_attrs")
        if coords is None or attrs is None:
            samples.append(None)
            active_voxel_counts.append(0.0)
            continue

        coords = torch.as_tensor(coords, dtype=torch.int32, device=device)
        attrs = torch.as_tensor(attrs, device=device)
        if coords.ndim != 2 or coords.shape[-1] != 3:
            raise ValueError(f"constraint_ovoxel voxel_indices must be [N,3], got {tuple(coords.shape)}")
        if attrs.ndim != 2 or attrs.shape[0] != coords.shape[0]:
            raise ValueError(
                "constraint_ovoxel signal_attrs must align with voxel_indices: "
                f"coords={tuple(coords.shape)}, attrs={tuple(attrs.shape)}"
            )

        n = int(coords.shape[0])
        active_voxel_counts.append(float(n))
        if n <= 0:
            samples.append(None)
            continue

        capacity = max(1, int(n * 2))
        hashmap_keys, hashmap_values = _init_hashmap_3d(int(resolution), capacity, device)
        batch_coords = torch.cat(
            [torch.zeros((n, 1), dtype=torch.int32, device=device), coords],
            dim=-1,
        )
        ext.hashmap_insert_3d_idx_as_val_cuda(
            hashmap_keys,
            hashmap_values,
            batch_coords,
            int(resolution),
            int(resolution),
            int(resolution),
        )
        sample = {
            "hashmap_keys": hashmap_keys,
            "hashmap_values": hashmap_values,
            "signal_attrs": attrs.contiguous(),
            "active_voxels": torch.tensor(float(n), device=device),
        }

        if query_resolution is not None:
            query_masks = _build_query_cell_occupancy_masks(
                coords,
                attrs,
                resolution=int(resolution),
                query_resolution=int(query_resolution),
            )
            sample.update(query_masks)
            query_nonempty_cell_rates.append(float(query_masks["query_cell_any"].float().mean().item()))
            query_hull_cell_rates.append(float(query_masks["query_cell_hull"].float().mean().item()))
            query_avoidance_cell_rates.append(float(query_masks["query_cell_avoidance"].float().mean().item()))
            query_touchable_cell_rates.append(float(query_masks["query_cell_touchable"].float().mean().item()))

        samples.append(sample)

    build_s = float(time.perf_counter() - t0)
    perf = {
        "geo_sparse_hash_build_s": build_s,
        "geo_sparse_active_voxels_avg": float(sum(active_voxel_counts) / max(1, len(active_voxel_counts))),
    }
    if query_resolution is not None:
        perf.update(
            {
                "geo_sparse_query_nonempty_cell_rate": float(sum(query_nonempty_cell_rates) / max(1, len(query_nonempty_cell_rates)))
                if query_nonempty_cell_rates
                else 0.0,
                "geo_sparse_query_hull_cell_rate": float(sum(query_hull_cell_rates) / max(1, len(query_hull_cell_rates)))
                if query_hull_cell_rates
                else 0.0,
                "geo_sparse_query_avoidance_cell_rate": float(sum(query_avoidance_cell_rates) / max(1, len(query_avoidance_cell_rates)))
                if query_avoidance_cell_rates
                else 0.0,
                "geo_sparse_query_touchable_cell_rate": float(sum(query_touchable_cell_rates) / max(1, len(query_touchable_cell_rates)))
                if query_touchable_cell_rates
                else 0.0,
            }
        )
    memory = {"mode": "probe", "resolution": int(resolution), "samples": samples, "stats": dict(perf)}
    return memory, perf


def _build_exact_bucket_geo_sparse_memory(
    ovx_packs: Sequence[Dict[str, Any]],
    *,
    device: torch.device,
    resolution: int,
    query_resolution: Optional[int] = None,
) -> Tuple[Dict[str, Any], Dict[str, float]]:
    if query_resolution is None or int(query_resolution) <= 0:
        raise ValueError("exact_bucket sparse lookup requires a positive query_resolution")
    if int(resolution) % int(query_resolution) != 0:
        raise ValueError(
            "Exact-bucket sparse lookup requires the SS query resolution to divide the source O-Voxel grid exactly: "
            f"resolution={resolution}, query_resolution={query_resolution}"
        )

    query_resolution = int(query_resolution)
    resolution = int(resolution)
    cell_span = int(resolution // query_resolution)
    num_cells = int(query_resolution**3)
    bucket_volume = float(cell_span**3)

    samples: List[Optional[Dict[str, torch.Tensor]]] = []
    active_voxel_counts: List[float] = []
    assignment_rates: List[float] = []
    coverage_rates: List[float] = []
    query_nonempty_cell_rates: List[float] = []
    query_hull_cell_rates: List[float] = []
    query_avoidance_cell_rates: List[float] = []
    query_touchable_cell_rates: List[float] = []
    avg_active_voxels_per_nonempty_bucket: List[float] = []
    max_active_voxels_per_bucket: List[float] = []
    device_copy_s = 0.0

    t0 = time.perf_counter()
    for ovx in ovx_packs:
        coords = ovx.get("voxel_indices")
        attrs = ovx.get("signal_attrs")
        shape_attrs = ovx.get("attributes") or {}
        dual_vertices = shape_attrs.get("dual_vertices")
        intersected = shape_attrs.get("intersected")
        if coords is None or attrs is None:
            samples.append(None)
            active_voxel_counts.append(0.0)
            assignment_rates.append(0.0)
            coverage_rates.append(0.0)
            query_nonempty_cell_rates.append(0.0)
            query_hull_cell_rates.append(0.0)
            query_avoidance_cell_rates.append(0.0)
            query_touchable_cell_rates.append(0.0)
            avg_active_voxels_per_nonempty_bucket.append(0.0)
            max_active_voxels_per_bucket.append(0.0)
            continue

        t_device = time.perf_counter()
        coords = torch.as_tensor(coords, dtype=torch.int32, device=device)
        attrs = torch.as_tensor(attrs, device=device)
        dual_vertices = None if dual_vertices is None else torch.as_tensor(dual_vertices, device=device)
        intersected = None if intersected is None else torch.as_tensor(intersected, device=device)
        device_copy_s += float(time.perf_counter() - t_device)
        if coords.ndim != 2 or coords.shape[-1] != 3:
            raise ValueError(f"constraint_ovoxel voxel_indices must be [N,3], got {tuple(coords.shape)}")
        if attrs.ndim != 2 or attrs.shape[0] != coords.shape[0]:
            raise ValueError(
                "constraint_ovoxel signal_attrs must align with voxel_indices: "
                f"coords={tuple(coords.shape)}, attrs={tuple(attrs.shape)}"
            )
        if dual_vertices is not None and (dual_vertices.ndim != 2 or dual_vertices.shape != coords.shape):
            raise ValueError(
                "constraint_ovoxel dual_vertices must align with voxel_indices: "
                f"coords={tuple(coords.shape)}, dual_vertices={tuple(dual_vertices.shape)}"
            )
        if intersected is not None and (intersected.ndim != 2 or intersected.shape[0] != coords.shape[0]):
            raise ValueError(
                "constraint_ovoxel intersected must align with voxel_indices: "
                f"coords={tuple(coords.shape)}, intersected={tuple(intersected.shape)}"
            )

        n = int(coords.shape[0])
        active_voxel_counts.append(float(n))
        if n <= 0:
            samples.append(None)
            assignment_rates.append(0.0)
            coverage_rates.append(0.0)
            query_nonempty_cell_rates.append(0.0)
            query_hull_cell_rates.append(0.0)
            query_avoidance_cell_rates.append(0.0)
            query_touchable_cell_rates.append(0.0)
            avg_active_voxels_per_nonempty_bucket.append(0.0)
            max_active_voxels_per_bucket.append(0.0)
            continue

        valid_mask = ((coords >= 0) & (coords < resolution)).all(dim=-1)
        assignment_rate = float(valid_mask.float().mean().item()) if n > 0 else 0.0
        assignment_rates.append(assignment_rate)
        coords = coords[valid_mask]
        attrs = attrs[valid_mask]
        if dual_vertices is not None:
            dual_vertices = dual_vertices[valid_mask]
        if intersected is not None:
            intersected = intersected[valid_mask]
        assigned_n = int(coords.shape[0])
        coverage_rates.append(float(assigned_n) / float(max(1, n)))
        if assigned_n <= 0:
            samples.append(None)
            query_nonempty_cell_rates.append(0.0)
            query_hull_cell_rates.append(0.0)
            query_avoidance_cell_rates.append(0.0)
            query_touchable_cell_rates.append(0.0)
            avg_active_voxels_per_nonempty_bucket.append(0.0)
            max_active_voxels_per_bucket.append(0.0)
            continue

        query_masks = _build_query_cell_occupancy_masks(
            coords,
            attrs,
            resolution=resolution,
            query_resolution=query_resolution,
        )
        bucket_coords = torch.div(coords, cell_span, rounding_mode="floor").clamp(0, query_resolution - 1)
        linear = (
            bucket_coords[:, 0].to(torch.long) * (query_resolution * query_resolution)
            + bucket_coords[:, 1].to(torch.long) * query_resolution
            + bucket_coords[:, 2].to(torch.long)
        )
        counts = torch.bincount(linear, minlength=num_cells)
        nonempty = counts.gt(0)

        query_nonempty_cell_rates.append(float(query_masks["query_cell_any"].float().mean().item()))
        query_hull_cell_rates.append(float(query_masks["query_cell_hull"].float().mean().item()))
        query_avoidance_cell_rates.append(float(query_masks["query_cell_avoidance"].float().mean().item()))
        query_touchable_cell_rates.append(float(query_masks["query_cell_touchable"].float().mean().item()))
        if bool(nonempty.any().item()):
            avg_active_voxels_per_nonempty_bucket.append(float(counts[nonempty].float().mean().item()))
        else:
            avg_active_voxels_per_nonempty_bucket.append(0.0)
        max_active_voxels_per_bucket.append(float(counts.max().item()) if counts.numel() > 0 else 0.0)

        sample = {
            "voxel_indices": coords.contiguous(),
            "signal_attrs": attrs.contiguous(),
            "bucket_indices": linear.contiguous(),
            "active_voxels": torch.tensor(float(assigned_n), device=device),
        }
        if dual_vertices is not None:
            sample["dual_vertices"] = dual_vertices.contiguous()
        if intersected is not None:
            sample["intersected"] = intersected.contiguous()
        sample.update(query_masks)
        samples.append(sample)

    build_s = float(time.perf_counter() - t0)
    perf = {
        "geo_sparse_hash_build_s": 0.0,
        "geo_sparse_bucket_build_s": build_s,
        "geo_sparse_input_to_device_s": float(device_copy_s),
        "geo_sparse_active_voxels_avg": float(sum(active_voxel_counts) / max(1, len(active_voxel_counts))),
        "geo_sparse_assignment_rate": float(sum(assignment_rates) / max(1, len(assignment_rates))),
        "geo_sparse_active_voxel_coverage_rate": float(sum(coverage_rates) / max(1, len(coverage_rates))),
        "geo_sparse_query_nonempty_cell_rate": float(sum(query_nonempty_cell_rates) / max(1, len(query_nonempty_cell_rates))),
        "geo_sparse_query_hull_cell_rate": float(sum(query_hull_cell_rates) / max(1, len(query_hull_cell_rates))),
        "geo_sparse_query_avoidance_cell_rate": float(sum(query_avoidance_cell_rates) / max(1, len(query_avoidance_cell_rates))),
        "geo_sparse_query_touchable_cell_rate": float(sum(query_touchable_cell_rates) / max(1, len(query_touchable_cell_rates))),
        "geo_sparse_nonempty_bucket_rate": float(sum(query_nonempty_cell_rates) / max(1, len(query_nonempty_cell_rates))),
        "geo_sparse_hull_nonempty_bucket_rate": float(sum(query_hull_cell_rates) / max(1, len(query_hull_cell_rates))),
        "geo_sparse_avoidance_nonempty_bucket_rate": float(sum(query_avoidance_cell_rates) / max(1, len(query_avoidance_cell_rates))),
        "geo_sparse_touchable_nonempty_bucket_rate": float(sum(query_touchable_cell_rates) / max(1, len(query_touchable_cell_rates))),
        "geo_sparse_avg_active_voxels_per_nonempty_bucket": float(
            sum(avg_active_voxels_per_nonempty_bucket) / max(1, len(avg_active_voxels_per_nonempty_bucket))
        ),
        "geo_sparse_max_active_voxels_per_bucket": float(
            sum(max_active_voxels_per_bucket) / max(1, len(max_active_voxels_per_bucket))
        ),
    }
    memory = {
        "mode": "exact_bucket",
        "resolution": resolution,
        "query_resolution": query_resolution,
        "bucket_cell_span": cell_span,
        "bucket_volume": bucket_volume,
        "samples": samples,
        "stats": dict(perf),
    }
    return memory, perf


def build_geo_sparse_memory(
    ovx_packs: Sequence[Dict[str, Any]],
    *,
    device: torch.device,
    resolution: int,
    query_resolution: Optional[int] = None,
    mode: Optional[str] = None,
) -> Tuple[Dict[str, Any], Dict[str, float]]:
    lookup_mode = _validate_lookup_mode(mode)
    if lookup_mode == "exact_bucket":
        return _build_exact_bucket_geo_sparse_memory(
            ovx_packs,
            device=device,
            resolution=resolution,
            query_resolution=query_resolution,
        )
    return _build_probe_geo_sparse_memory(
        ovx_packs,
        device=device,
        resolution=resolution,
        query_resolution=query_resolution,
    )


def lookup_geo_sparse_samples(
    geo_sparse_memory: Dict[str, Any],
    sample_coords: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    ext = _get_ovoxel_ext()
    if sample_coords.ndim != 3 or sample_coords.shape[-1] != 3:
        raise ValueError(f"sample_coords must be [Q,S,3], got {tuple(sample_coords.shape)}")

    resolution = int(geo_sparse_memory.get("resolution", 0))
    if resolution <= 0:
        raise ValueError(f"Invalid sparse lookup resolution: {resolution}")

    samples = geo_sparse_memory.get("samples")
    if not isinstance(samples, list):
        raise ValueError("geo_sparse_memory must contain a 'samples' list")

    q_count, sample_count = int(sample_coords.shape[0]), int(sample_coords.shape[1])
    flat_sample_coords = sample_coords.reshape(-1, 3).to(dtype=torch.int32)
    lookup_coords = torch.cat(
        [torch.zeros((flat_sample_coords.shape[0], 1), dtype=torch.int32, device=flat_sample_coords.device), flat_sample_coords],
        dim=-1,
    )

    attr_batches: List[torch.Tensor] = []
    hit_batches: List[torch.Tensor] = []
    hit_rates: List[float] = []
    query_any_hit_rates: List[float] = []
    hull_rates: List[float] = []
    avoidance_rates: List[float] = []
    touchable_rates: List[float] = []
    query_nonempty_cell_rates: List[float] = []
    query_nonempty_cell_hit_rates: List[float] = []
    query_hull_cell_rates: List[float] = []
    query_hull_cell_hit_rates: List[float] = []
    query_avoidance_cell_rates: List[float] = []
    query_avoidance_cell_hit_rates: List[float] = []
    query_touchable_cell_rates: List[float] = []
    query_touchable_cell_hit_rates: List[float] = []

    t0 = time.perf_counter()
    lookup_kernel_s = 0.0
    for sample in samples:
        if sample is None:
            attrs = torch.zeros((q_count * sample_count, 6), dtype=torch.float32, device=flat_sample_coords.device)
            hit = torch.zeros((q_count * sample_count, 1), dtype=torch.float32, device=flat_sample_coords.device)
        else:
            t_lookup = time.perf_counter()
            lookup_idx = ext.hashmap_lookup_3d_cuda(
                sample["hashmap_keys"],
                sample["hashmap_values"],
                lookup_coords,
                resolution,
                resolution,
                resolution,
            )
            lookup_kernel_s += float(time.perf_counter() - t_lookup)
            sentinel = torch.iinfo(lookup_idx.dtype).max
            hit_mask = lookup_idx != sentinel
            hit = hit_mask.float().unsqueeze(-1)
            safe_idx = torch.where(hit_mask, lookup_idx.to(torch.long), torch.zeros_like(lookup_idx, dtype=torch.long))
            attrs = sample["signal_attrs"][safe_idx].float()
            attrs = attrs * hit

            hit_rates.append(float(hit.mean().item()))
            query_hit = hit.view(q_count, sample_count).any(dim=1)
            query_any_hit_rates.append(float(query_hit.float().mean().item()))
            hull_rates.append(float((hit.squeeze(-1) * attrs[:, 3].gt(0).float()).mean().item()))
            avoidance_rates.append(float((hit.squeeze(-1) * attrs[:, 4].gt(0).float()).mean().item()))
            touchable_rates.append(float((hit.squeeze(-1) * attrs[:, 5].gt(0).float()).mean().item()))

            for key, rate_store, hit_store in [
                ("query_cell_any", query_nonempty_cell_rates, query_nonempty_cell_hit_rates),
                ("query_cell_hull", query_hull_cell_rates, query_hull_cell_hit_rates),
                ("query_cell_avoidance", query_avoidance_cell_rates, query_avoidance_cell_hit_rates),
                ("query_cell_touchable", query_touchable_cell_rates, query_touchable_cell_hit_rates),
            ]:
                cell_mask = sample.get(key)
                if isinstance(cell_mask, torch.Tensor) and cell_mask.numel() == q_count:
                    cell_mask = cell_mask.to(device=query_hit.device, dtype=torch.bool)
                    rate_store.append(float(cell_mask.float().mean().item()))
                    if bool(cell_mask.any().item()):
                        hit_store.append(float(query_hit[cell_mask].float().mean().item()))
                    else:
                        hit_store.append(0.0)

        attr_batches.append(attrs.view(q_count, sample_count, -1))
        hit_batches.append(hit.view(q_count, sample_count, 1))

    total_lookup_s = float(time.perf_counter() - t0)
    stats = {
        "geo_sparse_lookup_s": total_lookup_s,
        "geo_sparse_lookup_kernel_s": lookup_kernel_s,
        "geo_sparse_lookup_post_s": max(total_lookup_s - lookup_kernel_s, 0.0),
        "geo_sparse_sample_point_hit_rate": float(sum(hit_rates) / max(1, len(hit_rates))) if hit_rates else 0.0,
        "geo_sparse_query_hit_rate": float(sum(hit_rates) / max(1, len(hit_rates))) if hit_rates else 0.0,
        "geo_sparse_query_any_hit_rate": float(sum(query_any_hit_rates) / max(1, len(query_any_hit_rates)))
        if query_any_hit_rates
        else 0.0,
        "geo_sparse_query_hull_hit_rate": float(sum(hull_rates) / max(1, len(hull_rates))) if hull_rates else 0.0,
        "geo_sparse_query_avoidance_hit_rate": float(sum(avoidance_rates) / max(1, len(avoidance_rates))) if avoidance_rates else 0.0,
        "geo_sparse_query_touchable_hit_rate": float(sum(touchable_rates) / max(1, len(touchable_rates))) if touchable_rates else 0.0,
        "geo_sparse_query_nonempty_cell_rate": float(sum(query_nonempty_cell_rates) / max(1, len(query_nonempty_cell_rates)))
        if query_nonempty_cell_rates
        else 0.0,
        "geo_sparse_query_nonempty_cell_hit_rate": float(sum(query_nonempty_cell_hit_rates) / max(1, len(query_nonempty_cell_hit_rates)))
        if query_nonempty_cell_hit_rates
        else 0.0,
        "geo_sparse_query_hull_cell_rate": float(sum(query_hull_cell_rates) / max(1, len(query_hull_cell_rates)))
        if query_hull_cell_rates
        else 0.0,
        "geo_sparse_query_hull_cell_hit_rate": float(sum(query_hull_cell_hit_rates) / max(1, len(query_hull_cell_hit_rates)))
        if query_hull_cell_hit_rates
        else 0.0,
        "geo_sparse_query_avoidance_cell_rate": float(sum(query_avoidance_cell_rates) / max(1, len(query_avoidance_cell_rates)))
        if query_avoidance_cell_rates
        else 0.0,
        "geo_sparse_query_avoidance_cell_hit_rate": float(sum(query_avoidance_cell_hit_rates) / max(1, len(query_avoidance_cell_hit_rates)))
        if query_avoidance_cell_hit_rates
        else 0.0,
        "geo_sparse_query_touchable_cell_rate": float(sum(query_touchable_cell_rates) / max(1, len(query_touchable_cell_rates)))
        if query_touchable_cell_rates
        else 0.0,
        "geo_sparse_query_touchable_cell_hit_rate": float(sum(query_touchable_cell_hit_rates) / max(1, len(query_touchable_cell_hit_rates)))
        if query_touchable_cell_hit_rates
        else 0.0,
    }
    return torch.stack(attr_batches, dim=0), torch.stack(hit_batches, dim=0), stats
