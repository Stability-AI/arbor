"""Shared Trellis2 dual-latent geometry-token conditioning helpers."""

from typing import Any, Dict, List, Optional, Sequence, Tuple

from collections import OrderedDict
import json
import os
import re
import time

import numpy as np
import torch

from ..utils import trellis2_local
from ..utils.constraint_signal_builder import (
    align_features_by_coords,
    build_constraint_signal_attrs_for_ovoxel,
    build_constraint_signal_cache,
)
from .geometry_constraint_latent_base import coords_to_unit_pos


class GeometryTokenConditioningMixin:
    """Builds geometry tokens from frozen Trellis2 shape+signal latents.

    Constraint meshes are voxelized to O-Voxels in collate_fn (CPU); the trainer calls
    prepare_batch_for_trainer, which runs the TRELLIS.2 shape/signal encoders on the GPU
    and packs the latents into geo_tokens.
    """

    def __init__(
        self,
        *args,
        max_geo_tokens: int = 1024,
        max_empty_voxel_retries: int = 8,
        snapshot_mesh_resolution: int = 256,
        trellis2_encode_in_trainer: bool = True,
        use_geo_router: bool = False,
        trellis2_latent_downsample: int = 16,
        enable_geo_tokens: bool = True,
        enable_geo_token_semantics: bool = False,
        semantic_region_min_confidence: float = 0.0,
        max_semantic_labels_per_sample: int = 3,
        p_semantic_enable: float = 1.0,
        p_semantic_dropout: float = 0.0,
        semantic_sidecar_cache_size: int = 256,
        **kwargs,
    ):
        if not trellis2_encode_in_trainer:
            raise ValueError("trellis2_encode_in_trainer must be True (TRELLIS.2 encoding runs in the trainer)")
        self.max_geo_tokens = int(max_geo_tokens)
        self.snapshot_mesh_resolution = int(snapshot_mesh_resolution)
        self.enable_snapshot_mesh_views = False
        self.max_empty_voxel_retries = max(0, int(max_empty_voxel_retries))
        self.use_geo_router = bool(use_geo_router)
        self.trellis2_latent_downsample = max(1, int(trellis2_latent_downsample))
        self._geo_truncation_warned = False
        self._empty_voxel_warned = False
        self.trellis2_encode_in_trainer = bool(trellis2_encode_in_trainer)
        self.enable_geo_tokens = bool(enable_geo_tokens)
        self.enable_geo_token_semantics = bool(enable_geo_token_semantics)
        self.semantic_region_min_confidence = float(semantic_region_min_confidence)
        self.max_semantic_labels_per_sample = max(0, int(max_semantic_labels_per_sample))
        self.p_semantic_enable = float(p_semantic_enable)
        self.p_semantic_dropout = float(p_semantic_dropout)
        self.semantic_sidecar_cache_size = max(1, int(semantic_sidecar_cache_size))
        self._semantic_sidecar_cache: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        super().__init__(*args, **kwargs)

    @staticmethod
    def _iter_aux_dicts(payload: Any):
        if isinstance(payload, dict):
            yield payload
            for value in payload.values():
                yield from GeometryTokenConditioningMixin._iter_aux_dicts(value)
        elif isinstance(payload, (list, tuple)):
            for value in payload:
                yield from GeometryTokenConditioningMixin._iter_aux_dicts(value)

    @staticmethod
    def _semantic_label_color(index: int) -> np.ndarray:
        palette = np.asarray(
            [
                [26, 112, 52],
                [34, 128, 88],
                [68, 124, 44],
            ],
            dtype=np.uint8,
        )
        return palette[int(index) % len(palette)].copy()

    def _iter_constraint_aux_dicts(self, pack: Dict):
        gc = pack.get("geometry_constraint")
        if not isinstance(gc, dict):
            return
        for aux_dict in self._iter_aux_dicts(gc.get("aux")):
            if isinstance(aux_dict, dict):
                yield aux_dict
        components = gc.get("components")
        if isinstance(components, list):
            for component in components:
                if not isinstance(component, dict):
                    continue
                for aux_dict in self._iter_aux_dicts(component.get("aux")):
                    if isinstance(aux_dict, dict):
                        yield aux_dict

    def _find_parts_hull_aux(self, pack: Dict) -> Optional[Dict[str, Any]]:
        for aux_dict in self._iter_constraint_aux_dicts(pack):
            if str(aux_dict.get("constraint_type", "")).strip().lower() == "parts_hull":
                return aux_dict
        return None

    def _resolve_semantic_regions_path(self, pack: Dict) -> Optional[str]:
        context = pack.get("_constraint_context")
        if not isinstance(context, dict):
            return None
        metadata = context.get("metadata") if isinstance(context.get("metadata"), dict) else {}
        rel_path = metadata.get("semantic_regions_path")
        if not isinstance(rel_path, str) or not rel_path:
            return None
        if metadata.get("semantic_regions_available") is False:
            return None
        candidates: List[str] = []
        if os.path.isabs(rel_path):
            candidates.append(rel_path)
        root = context.get("root")
        if isinstance(root, str) and root:
            candidates.append(os.path.join(root, rel_path))
        for candidate in candidates:
            if os.path.isfile(candidate):
                return candidate
        return None

    def _load_semantic_regions_sidecar(self, pack: Dict) -> Optional[Dict[str, Any]]:
        sidecar_path = self._resolve_semantic_regions_path(pack)
        if sidecar_path is None:
            return None
        cached = self._semantic_sidecar_cache.get(sidecar_path)
        if cached is not None:
            self._semantic_sidecar_cache.move_to_end(sidecar_path)
            return cached
        try:
            with open(sidecar_path, "r", encoding="utf-8") as handle:
                sidecar = json.load(handle)
        except Exception:
            return None
        regions = sidecar.get("regions")
        if not isinstance(regions, list):
            return None
        by_rgb: Dict[Tuple[int, int, int], Dict[str, Any]] = {}
        for region in regions:
            if not isinstance(region, dict):
                continue
            rgb = region.get("segment_rgb")
            if not isinstance(rgb, (list, tuple)) or len(rgb) < 3:
                continue
            by_rgb[tuple(int(v) for v in rgb[:3])] = region
        payload = {
            "path": sidecar_path,
            "regions": regions,
            "by_rgb": by_rgb,
            "summary": sidecar.get("summary") if isinstance(sidecar.get("summary"), dict) else {},
        }
        self._semantic_sidecar_cache[sidecar_path] = payload
        self._semantic_sidecar_cache.move_to_end(sidecar_path)
        while len(self._semantic_sidecar_cache) > self.semantic_sidecar_cache_size:
            self._semantic_sidecar_cache.popitem(last=False)
        return payload

    @staticmethod
    def _semantic_mesh_tensors_from_payload(payload: Optional[Dict[str, Any]]) -> Optional[Dict[str, torch.Tensor]]:
        if not isinstance(payload, dict):
            return None
        verts = payload.get("verts")
        faces = payload.get("faces")
        if verts is None or faces is None:
            return None
        verts_np = np.asarray(verts, dtype=np.float32)
        faces_np = np.asarray(faces, dtype=np.int64)
        if verts_np.ndim != 2 or faces_np.ndim != 2 or verts_np.shape[0] == 0 or faces_np.shape[0] == 0:
            return None
        return {
            "verts": torch.from_numpy(np.ascontiguousarray(verts_np)),
            "faces": torch.from_numpy(np.ascontiguousarray(faces_np)),
        }

    def prepare_geo_token_semantics_pack(self, pack: Dict) -> Dict:
        if not self.enable_geo_token_semantics:
            return pack

        perf = pack.setdefault("_perf", {})
        parts_aux = self._find_parts_hull_aux(pack)
        sidecar = self._load_semantic_regions_sidecar(pack)
        semantic_sample = {
            "label_texts": [],
            "label_confidences": [],
            "label_colors": [],
            "label_mesh_payloads": [],
        }
        pack["geo_token_semantics"] = semantic_sample

        if isinstance(perf, dict):
            perf["semantic_regions_available"] = 1.0 if sidecar is not None else 0.0
            perf["semantic_parts_hull_present"] = 1.0 if isinstance(parts_aux, dict) else 0.0

        if not isinstance(parts_aux, dict):
            if isinstance(perf, dict):
                perf["semantic_selected_labeled_frac"] = 0.0
                perf["semantic_selected_part_count"] = 0.0
                perf["semantic_eligible_part_count"] = 0.0
                perf["semantic_num_labels"] = 0.0
                perf["semantic_active_label_count"] = 0.0
                perf["semantic_label_confidence_avg"] = 0.0
                perf["semantic_zero_label"] = 1.0
                perf["semantic_active_given_eligible"] = 0.0
            return pack

        selected_records = parts_aux.get("selected_part_records")
        if not isinstance(selected_records, list):
            selected_records = []

        eligible: List[Dict[str, Any]] = []
        region_by_rgb = {} if sidecar is None else sidecar.get("by_rgb", {})
        for record in selected_records:
            if not isinstance(record, dict):
                continue
            rgb = record.get("color_rgb")
            if not isinstance(rgb, (list, tuple)) or len(rgb) < 3:
                continue
            rgb_key = tuple(int(v) for v in rgb[:3])
            region = region_by_rgb.get(rgb_key)
            if not isinstance(region, dict):
                continue
            phrase_raw = region.get("canonical_phrase")
            phrase = str(phrase_raw).strip() if phrase_raw is not None else ""
            conf_raw = region.get("canonical_confidence")
            confidence = float(conf_raw) if conf_raw is not None else None
            mesh_payload = record.get("patch_mesh_payload")
            if not phrase or confidence is None or confidence < self.semantic_region_min_confidence:
                continue
            if self._semantic_mesh_tensors_from_payload(mesh_payload) is None:
                continue
            eligible.append(
                {
                    "part_id": int(record.get("part_id", -1)),
                    "color_rgb": [int(v) for v in rgb[:3]],
                    "label_text": phrase,
                    "label_confidence": float(confidence),
                    "label_mesh_payload": mesh_payload,
                }
            )

        if isinstance(perf, dict):
            perf["semantic_selected_part_count"] = float(len(selected_records))
            perf["semantic_eligible_part_count"] = float(len(eligible))
            perf["semantic_selected_labeled_frac"] = float(len(eligible)) / max(1, len(selected_records)) if len(selected_records) > 0 else 0.0

        active: List[Dict[str, Any]] = []
        if eligible and self.max_semantic_labels_per_sample > 0 and np.random.random() < self.p_semantic_enable:
            shuffled = list(eligible)
            np.random.shuffle(shuffled)
            kept = [item for item in shuffled if np.random.random() >= self.p_semantic_dropout]
            if kept:
                keep_cap = min(self.max_semantic_labels_per_sample, len(kept))
                keep_count = int(np.random.randint(1, keep_cap + 1))
                active = kept[:keep_count]

        active_rgbs = []
        active_labels = []
        active_colors = []
        active_part_colors = []
        for slot, item in enumerate(active):
            color_rgb = self._semantic_label_color(slot).tolist()
            part_color_rgb = [int(v) for v in item["color_rgb"]]
            semantic_sample["label_texts"].append(str(item["label_text"]))
            semantic_sample["label_confidences"].append(float(item["label_confidence"]))
            semantic_sample["label_colors"].append([int(v) for v in color_rgb])
            semantic_sample["label_mesh_payloads"].append(item["label_mesh_payload"])
            active_rgbs.append(part_color_rgb)
            active_labels.append(str(item["label_text"]))
            active_colors.append([int(v) for v in color_rgb])
            active_part_colors.append(part_color_rgb)

        parts_aux["semantic_active_part_rgbs"] = active_rgbs
        parts_aux["semantic_active_label_texts"] = active_labels
        parts_aux["semantic_active_label_colors"] = active_colors
        parts_aux["semantic_active_part_colors"] = active_part_colors

        if isinstance(perf, dict):
            perf["semantic_num_labels"] = float(len(active))
            perf["semantic_active_label_count"] = float(len(active))
            perf["semantic_label_confidence_avg"] = float(np.mean([item["label_confidence"] for item in active])) if active else 0.0
            perf["semantic_zero_label"] = 1.0 if len(active) == 0 else 0.0
            perf["semantic_active_given_eligible"] = float(len(active) > 0) if len(eligible) > 0 else 0.0
        return pack

    @staticmethod
    def _coords_to_keys(coords: torch.Tensor, grid_size: int) -> torch.Tensor:
        coords = coords.long()
        stride = int(max(1, grid_size))
        return coords[:, 0] * (stride * stride) + coords[:, 1] * stride + coords[:, 2]

    def _build_token_label_slots(self, token_coords: torch.Tensor, semantic_sample: Optional[Dict[str, Any]]) -> torch.Tensor:
        token_coords_cpu = token_coords.detach().long().cpu()
        slots_cpu = torch.full((int(token_coords_cpu.shape[0]),), -1, dtype=torch.long)
        if token_coords_cpu.numel() == 0 or not isinstance(semantic_sample, dict):
            return slots_cpu.to(device=token_coords.device)

        mesh_payloads = semantic_sample.get("label_mesh_payloads")
        if not isinstance(mesh_payloads, list) or len(mesh_payloads) == 0:
            return slots_cpu.to(device=token_coords.device)

        mesh_pairs: List[Tuple[int, Dict[str, torch.Tensor]]] = []
        for slot, payload in enumerate(mesh_payloads):
            mesh_tensors = self._semantic_mesh_tensors_from_payload(payload)
            if mesh_tensors is not None:
                mesh_pairs.append((slot, mesh_tensors))
        if len(mesh_pairs) == 0:
            return slots_cpu.to(device=token_coords.device)

        try:
            ovx_list = trellis2_local.mesh_to_ovoxel_batch_local(
                [mesh["verts"] for _, mesh in mesh_pairs],
                [mesh["faces"] for _, mesh in mesh_pairs],
                resolution=int(getattr(self, "constraint_latent_resolution", 512)),
                voxelize_workers=min(int(getattr(self, "trellis2_batch_voxelize_workers", 0) or 0), len(mesh_pairs)),
                return_timing=False,
            )
        except Exception:
            return slots_cpu.to(device=token_coords.device)

        latent_grid = max(
            1,
            int(round(float(getattr(self, "constraint_latent_resolution", self.trellis2_latent_downsample)) / float(self.trellis2_latent_downsample))),
        )
        if token_coords_cpu.numel() > 0:
            latent_grid = max(latent_grid, int(token_coords_cpu.max().item()) + 1)
        token_keys = self._coords_to_keys(token_coords_cpu, latent_grid)
        downsample = max(1, int(self.trellis2_latent_downsample))

        for (slot, _mesh), ovx in zip(mesh_pairs, ovx_list):
            voxel_indices = ovx.get("voxel_indices") if isinstance(ovx, dict) else None
            if voxel_indices is None or voxel_indices.numel() == 0:
                continue
            bucket_coords = torch.unique((voxel_indices.long().cpu() // downsample), dim=0)
            if bucket_coords.numel() == 0:
                continue
            label_keys = self._coords_to_keys(bucket_coords, latent_grid)
            hit = torch.isin(token_keys, label_keys)
            slots_cpu[(slots_cpu < 0) & hit] = int(slot)

        return slots_cpu.to(device=token_coords.device)

    def _materialize_geo_token_semantics_from_samples(
        self,
        semantic_samples: Sequence[Optional[Dict[str, Any]]],
        shape_coords_list: Sequence[torch.Tensor],
    ) -> Tuple[Optional[Dict[str, Any]], Dict[str, float]]:
        perf = {
            "semantic_labeled_token_frac": 0.0,
            "semantic_labeled_token_count_avg": 0.0,
        }
        if not self.enable_geo_token_semantics or len(semantic_samples) == 0 or len(shape_coords_list) == 0:
            return None, perf

        target_device = shape_coords_list[0].device
        batch_size = min(len(semantic_samples), len(shape_coords_list))
        label_texts_batch: List[List[str]] = []
        label_conf_batch: List[List[float]] = []
        label_colors_batch: List[List[List[int]]] = []
        total_labeled = 0.0
        total_tokens = 0.0

        if self.use_geo_router:
            flat_slots: List[torch.Tensor] = []
            for sample_idx in range(batch_size):
                semantic_sample = semantic_samples[sample_idx] if isinstance(semantic_samples[sample_idx], dict) else None
                label_texts_batch.append(list(semantic_sample.get("label_texts", [])) if semantic_sample else [])
                label_conf_batch.append([float(v) for v in semantic_sample.get("label_confidences", [])] if semantic_sample else [])
                label_colors_batch.append([list(map(int, rgb)) for rgb in semantic_sample.get("label_colors", [])] if semantic_sample else [])
                token_coords = shape_coords_list[sample_idx][:, 1:].long()
                slots = self._build_token_label_slots(token_coords, semantic_sample)
                flat_slots.append(slots)
                total_labeled += float((slots >= 0).sum().item())
                total_tokens += float(slots.numel())
            token_label_slot = torch.cat(flat_slots, dim=0) if flat_slots else torch.empty((0,), dtype=torch.long, device=target_device)
            final = {
                "label_texts": label_texts_batch,
                "label_confidences": label_conf_batch,
                "label_colors": label_colors_batch,
                "flat_token_label_slot": token_label_slot.to(device=target_device),
            }
        else:
            max_n = int(self.max_geo_tokens)
            token_label_slot = torch.full((batch_size, max_n), -1, dtype=torch.long, device=target_device)
            for sample_idx in range(batch_size):
                semantic_sample = semantic_samples[sample_idx] if isinstance(semantic_samples[sample_idx], dict) else None
                label_texts_batch.append(list(semantic_sample.get("label_texts", [])) if semantic_sample else [])
                label_conf_batch.append([float(v) for v in semantic_sample.get("label_confidences", [])] if semantic_sample else [])
                label_colors_batch.append([list(map(int, rgb)) for rgb in semantic_sample.get("label_colors", [])] if semantic_sample else [])
                token_coords = shape_coords_list[sample_idx][:, 1:].long()
                slots = self._build_token_label_slots(token_coords, semantic_sample)
                keep = min(max_n, int(slots.shape[0]))
                if keep > 0:
                    token_label_slot[sample_idx, :keep] = slots[:keep].to(device=target_device)
                total_labeled += float((slots[:keep] >= 0).sum().item())
                total_tokens += float(keep)
            final = {
                "label_texts": label_texts_batch,
                "label_confidences": label_conf_batch,
                "label_colors": label_colors_batch,
                "token_label_slot": token_label_slot,
            }

        if not any(len(items) > 0 for items in label_texts_batch):
            return None, perf

        perf["semantic_labeled_token_frac"] = float(total_labeled / max(1.0, total_tokens))
        perf["semantic_labeled_token_count_avg"] = float(total_labeled / max(1, batch_size))
        return final, perf

    @staticmethod
    def _build_dual_latent_tokens(
        shape_feats: torch.Tensor,
        shape_coords: torch.Tensor,
        signal_feats: torch.Tensor,
        signal_coords: torch.Tensor,
    ):
        signal_aligned, signal_match = align_features_by_coords(
            target_coords=shape_coords,
            source_coords=signal_coords,
            source_feats=signal_feats,
            default_value=0.0,
        )
        dual_feats = torch.cat([shape_feats, signal_aligned], dim=-1)
        return dual_feats, signal_match

    def _latent_grid_size_from_coords(self, coords: torch.Tensor) -> int:
        fixed_input_resolution = getattr(self, "constraint_latent_resolution", None)
        if fixed_input_resolution is not None:
            return max(1, int(round(float(fixed_input_resolution) / float(self.trellis2_latent_downsample))))
        if coords is None or coords.numel() == 0:
            return 1
        return max(1, int(coords[:, 1:].max().item()) + 1)

    def _pack_geo_tokens_from_latents(
        self,
        shape_feats_list,
        shape_coords_list,
        signal_feats_list,
        signal_coords_list,
    ):
        if len(shape_feats_list) == 0:
            raise RuntimeError("Empty latent list")

        dual_list = []
        pos_list = []
        signal_match_sum = 0.0
        for shape_feats, shape_coords, signal_feats, signal_coords in zip(
            shape_feats_list,
            shape_coords_list,
            signal_feats_list,
            signal_coords_list,
        ):
            dual_feats, signal_match = self._build_dual_latent_tokens(
                shape_feats=shape_feats,
                shape_coords=shape_coords,
                signal_feats=signal_feats,
                signal_coords=signal_coords,
            )
            dual_list.append(dual_feats)
            pos_list.append(coords_to_unit_pos(shape_coords[:, 1:], self._latent_grid_size_from_coords(shape_coords)))
            signal_match_sum += float(signal_match.float().mean().item()) if signal_match.numel() > 0 else 0.0

        feat_dim = int(dual_list[0].shape[1])
        target_device = dual_list[0].device
        raw_count = 0.0
        truncated_count = 0.0

        if self.use_geo_router:
            counts = torch.tensor([int(feat.shape[0]) for feat in dual_list], dtype=torch.long, device=target_device)
            total_tokens = int(counts.sum().item())
            if total_tokens > 0:
                flat_feats = torch.cat(dual_list, dim=0)
                flat_pos = torch.cat(pos_list, dim=0)
                flat_coords = torch.cat([shape_coords[:, 1:].long() for shape_coords in shape_coords_list], dim=0)
                flat_batch_index = torch.repeat_interleave(
                    torch.arange(len(dual_list), device=target_device, dtype=torch.long),
                    counts,
                )
            else:
                flat_feats = torch.zeros((0, feat_dim), device=target_device, dtype=dual_list[0].dtype)
                flat_pos = torch.zeros((0, 3), device=target_device, dtype=pos_list[0].dtype)
                flat_coords = torch.zeros((0, 3), device=target_device, dtype=torch.long)
                flat_batch_index = torch.zeros((0,), device=target_device, dtype=torch.long)

            for feat in dual_list:
                raw_count += float(int(feat.shape[0]))

            latent_grid_sizes = torch.tensor(
                [float(self._latent_grid_size_from_coords(shape_coords)) for shape_coords in shape_coords_list],
                dtype=torch.float32,
                device=target_device,
            )
            pos_scale = latent_grid_sizes
            geo_tokens = {
                "flat_feats": flat_feats,
                "flat_pos": flat_pos,
                "flat_coords": flat_coords,
                "flat_batch_index": flat_batch_index,
                "counts": counts,
                "pos_scale": pos_scale,
            }
            return (
                geo_tokens,
                raw_count / max(1, len(dual_list)),
                truncated_count / max(1, len(dual_list)),
                signal_match_sum / max(1, len(dual_list)),
            )

        max_n = int(self.max_geo_tokens)
        feats = torch.zeros(len(dual_list), max_n, feat_dim, device=target_device)
        pos = torch.zeros(len(dual_list), max_n, 3, device=target_device)
        coords = torch.zeros(len(dual_list), max_n, 3, dtype=torch.long, device=target_device)
        mask = torch.zeros(len(dual_list), max_n, dtype=torch.bool, device=target_device)

        for i, (feat, p, shape_coords) in enumerate(zip(dual_list, pos_list, shape_coords_list)):
            n_raw = int(feat.shape[0])
            n = min(n_raw, max_n)
            if n > 0:
                feats[i, :n] = feat[:n]
                pos[i, :n] = p[:n]
                coords[i, :n] = shape_coords[:n, 1:].long()
                mask[i, :n] = True
            raw_count += float(n_raw)
            truncated_count += float(max(0, n_raw - max_n))

        if truncated_count > 0 and not self._geo_truncation_warned:
            print(
                f"[GEO TOKENS] Truncating to max_geo_tokens={self.max_geo_tokens}. "
                f"batch_avg_truncated={truncated_count / max(1, len(dual_list)):.2f}"
            )
            self._geo_truncation_warned = True

        pos_scale = torch.tensor(
            [float(self._latent_grid_size_from_coords(shape_coords)) for shape_coords in shape_coords_list],
            dtype=torch.float32,
            device=target_device,
        )

        geo_tokens = {
            "feats": feats,
            "pos": pos,
            "coords": coords,
            "mask": mask,
            "pos_scale": pos_scale,
        }
        return (
            geo_tokens,
            raw_count / max(1, len(dual_list)),
            truncated_count / max(1, len(dual_list)),
            signal_match_sum / max(1, len(dual_list)),
        )

    def _sample_replacement_instance(self) -> Dict:
        for _ in range(32):
            idx = int(np.random.randint(0, len(self.instances)))
            root, instance = self.instances[idx]
            try:
                return self.get_instance(root, instance)
            except Exception:
                continue
        raise RuntimeError("Failed to sample replacement instance for empty voxelization")

    @staticmethod
    def _extract_empty_voxel_batch_index(exc: Exception) -> Optional[int]:
        if isinstance(exc, trellis2_local.EmptyVoxelizationError):
            return int(exc.batch_index)
        match = re.search(r"batch index\s+(\d+)", str(exc))
        if match is not None:
            return int(match.group(1))
        return None

    def _voxelize_batch_constraint_meshes(self, batch):
        retries = 0
        while True:
            verts_list = [item["_constraint_mesh_tensors"]["verts"] for item in batch]
            faces_list = [item["_constraint_mesh_tensors"]["faces"] for item in batch]
            try:
                ovx_list, timing = trellis2_local.mesh_to_ovoxel_batch_local(
                    verts_list,
                    faces_list,
                    resolution=self.constraint_latent_resolution,
                    voxelize_workers=self.trellis2_batch_voxelize_workers,
                    return_timing=True,
                )

                signal_build_t0 = time.perf_counter()
                signal_attrs_list = []
                signal_stats_list = []
                for item, ovx in zip(batch, ovx_list):
                    signal_cache = item.get("_constraint_signal_cache")
                    if signal_cache is None:
                        signal_cache = build_constraint_signal_cache(
                            item.get("geometry_constraint"),
                            resolution=self.constraint_latent_resolution,
                        )
                        item["_constraint_signal_cache"] = signal_cache
                    signal_attrs, signal_stats = build_constraint_signal_attrs_for_ovoxel(
                        voxel_indices=ovx["voxel_indices"],
                        geometry_constraint=item.get("geometry_constraint"),
                        resolution=self.constraint_latent_resolution,
                        signal_cache=signal_cache,
                    )
                    signal_attrs_list.append(signal_attrs)
                    signal_stats_list.append(signal_stats)
                signal_build_s = float(time.perf_counter() - signal_build_t0)

                timing = {
                    **timing,
                    "signal_build_s": signal_build_s,
                    "signal_normal_match_ratio_avg": float(
                        np.mean([s.normal_match_ratio for s in signal_stats_list])
                        if len(signal_stats_list) > 0
                        else 0.0
                    ),
                    "signal_hull_voxel_count_avg": float(
                        np.mean([s.hull_voxel_count for s in signal_stats_list])
                        if len(signal_stats_list) > 0
                        else 0.0
                    ),
                    "signal_avoidance_voxel_count_avg": float(
                        np.mean([s.avoidance_voxel_count for s in signal_stats_list])
                        if len(signal_stats_list) > 0
                        else 0.0
                    ),
                }

                return ovx_list, signal_attrs_list, signal_stats_list, timing, retries
            except Exception as exc:
                bad_idx = self._extract_empty_voxel_batch_index(exc)
                if bad_idx is None:
                    raise
                if retries >= self.max_empty_voxel_retries:
                    raise RuntimeError(
                        "Exceeded max_empty_voxel_retries while replacing empty-voxelized constraints. "
                        f"Last failing index={bad_idx}, retries={retries}"
                    ) from exc
                if not self._empty_voxel_warned:
                    print(
                        "[GEO TOKENS] Encountered empty constraint voxelization; "
                        "replacing batch items with new sampled instances."
                    )
                    self._empty_voxel_warned = True
                batch[bad_idx] = self._sample_replacement_instance()
                retries += 1

    def prepare_batch_for_trainer(self, batch, device):
        prepare_t0 = time.perf_counter()
        if isinstance(batch, list):
            prepared = []
            perf_updates = []
            for sub_batch in batch:
                sub_prepared, sub_perf = self.prepare_batch_for_trainer(sub_batch, device)
                prepared.append(sub_prepared)
                if isinstance(sub_perf, dict):
                    perf_updates.append(sub_perf)
            if len(perf_updates) == 0:
                return prepared, {}

            merged = {}
            keys = set().union(*(perf.keys() for perf in perf_updates))
            for key in keys:
                values = [
                    float(perf[key])
                    for perf in perf_updates
                    if key in perf and isinstance(perf[key], (int, float, np.integer, np.floating))
                ]
                if len(values) > 0:
                    merged[key] = float(sum(values) / len(values))
            merged["prepare_batch_for_trainer_s"] = float(time.perf_counter() - prepare_t0)
            return prepared, merged

        if not isinstance(batch, dict):
            return batch, {}

        ovx_packs = batch.get("constraint_ovoxel")
        if ovx_packs is None:
            return batch, {}

        perf_update = {}
        device_obj = torch.device(device)

        if self.enable_geo_tokens and batch.get("geo_tokens") is None:
            voxel_indices_list = [ovx["voxel_indices"] for ovx in ovx_packs]
            shape_attributes_list = [ovx["attributes"] for ovx in ovx_packs]
            signal_attrs_list = [ovx.get("signal_attrs") for ovx in ovx_packs]
            if any(v is None for v in signal_attrs_list):
                raise RuntimeError("Missing signal_attrs in constraint_ovoxel pack; cannot build dual Trellis2 latents")

            (
                shape_feats_list,
                shape_coords_list,
                signal_feats_list,
                signal_coords_list,
                enc_timing,
            ) = trellis2_local.encode_dual_ovoxel_batch_local(
                voxel_indices_list,
                shape_attributes_list,
                signal_attrs_list,
                device=str(device_obj),
                model_name=self.trellis2_model_name,
                return_timing=True,
            )

            geo_tokens, geo_tokens_raw_avg, geo_tokens_truncated_avg, geo_signal_match_ratio = (
                self._pack_geo_tokens_from_latents(
                    shape_feats_list,
                    shape_coords_list,
                    signal_feats_list,
                    signal_coords_list,
                )
            )
            batch["geo_tokens"] = geo_tokens

            semantic_payload = batch.get("geo_token_semantics")
            semantic_samples = semantic_payload.get("samples") if isinstance(semantic_payload, dict) else None
            if isinstance(semantic_samples, list):
                geo_token_semantics, semantic_perf = self._materialize_geo_token_semantics_from_samples(
                    semantic_samples,
                    shape_coords_list,
                )
                batch["geo_token_semantics"] = geo_token_semantics
                perf_update.update(semantic_perf)

            perf_update.update({
                "trellis2_total_s": float(enc_timing.get("total_s", 0.0)),
                "trellis2_shape_encoder_forward_s": float(enc_timing.get("shape_encoder_forward_s", 0.0)),
                "trellis2_signal_encoder_forward_s": float(enc_timing.get("tex_encoder_forward_s", 0.0)),
                "trellis2_encoder_forward_s": float(
                    enc_timing.get("shape_encoder_forward_s", 0.0)
                    + enc_timing.get("tex_encoder_forward_s", 0.0)
                ),
                "trellis2_num_shape_latent_tokens": float(enc_timing.get("shape_num_latent_tokens", 0.0)),
                "trellis2_num_signal_latent_tokens": float(enc_timing.get("tex_num_latent_tokens", 0.0)),
                "trellis2_num_latent_tokens": float(
                    enc_timing.get("shape_num_latent_tokens", 0.0)
                    + enc_timing.get("tex_num_latent_tokens", 0.0)
                ),
                "geo_tokens_raw_avg": float(geo_tokens_raw_avg),
                "geo_tokens_truncated_avg": float(geo_tokens_truncated_avg),
                "geo_signal_match_ratio": float(geo_signal_match_ratio),
            })

            base_perf = batch.get("_perf")
            if isinstance(base_perf, dict):
                if "trellis2_total_s" in base_perf:
                    perf_update["trellis2_total_s"] += float(base_perf.get("trellis2_total_s", 0.0))
                if "trellis2_mesh_to_ovoxel_total_s" in base_perf:
                    perf_update["trellis2_mesh_to_ovoxel_total_s"] = float(
                        base_perf.get("trellis2_mesh_to_ovoxel_total_s", 0.0)
                    )
                if "trellis2_mesh_to_ovoxel_wall_s" in base_perf:
                    perf_update["trellis2_mesh_to_ovoxel_wall_s"] = float(
                        base_perf.get("trellis2_mesh_to_ovoxel_wall_s", 0.0)
                    )
                if "trellis2_empty_voxel_retries" in base_perf:
                    perf_update["trellis2_empty_voxel_retries"] = float(
                        base_perf.get("trellis2_empty_voxel_retries", 0.0)
                    )

        batch.pop("constraint_ovoxel", None)
        perf_update["prepare_batch_for_trainer_s"] = float(time.perf_counter() - prepare_t0)
        return batch, perf_update
