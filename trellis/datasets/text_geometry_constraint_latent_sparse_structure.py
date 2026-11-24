"""Text-conditioned sparse-structure dataset with geometry-token conditioning."""

from typing import Any, Dict, Optional, Sequence

import re
import time

import numpy as np
import torch

from .geometry import GeometryMeshMixin, GeometryMeshVisMixin
from .geometry_constraint_latent_base import GeometryConstraintLatentMixin, GeometryConstraintLatentVisMixin
from .geometry_constraint_surface_eval import GeometryConstraintSurfaceEvalMixin
from .geometry_constraints import GeometryConstraintMixin, GeometryConstraintVisMixin
from .geometry_token_conditioning import GeometryTokenConditioningMixin
from .sparse_structure_latent import TextConditionedSparseStructureLatent


def _semantic_metric_slug(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", str(text).strip().lower()).strip("_")
    return slug[:64]


class TextGeometryConstraintLatentSparseStructure(
    GeometryConstraintSurfaceEvalMixin,
    GeometryTokenConditioningMixin,
    GeometryConstraintLatentMixin,
    GeometryConstraintLatentVisMixin,
    GeometryConstraintMixin,
    GeometryConstraintVisMixin,
    GeometryMeshMixin,
    GeometryMeshVisMixin,
    TextConditionedSparseStructureLatent,
):
    """Text-conditioned sparse-structure latent dataset with geometry tokens."""

    def __init__(
        self,
        *args,
        constraint_latent_resolution: int = 512,
        constraint_eval_resolution: int = 64,
        constraints: Optional[Sequence[Dict[str, Any]]] = None,
        trellis2_model_name: str = "microsoft/TRELLIS.2-4B",
        trellis2_device: str = "cuda",
        encode_constraint_in_collate: bool = True,
        trellis2_batch_voxelize_workers: Optional[int] = None,
        enable_geo_tokens: bool = True,
        **kwargs,
    ):
        if constraints is None:
            constraints = [
                {
                    "name": "HullConstraint",
                    "args": {
                        "surface_area_ratio": 0.4,
                        "max_patch_surface_area_ratio": 0.15,
                    },
                }
            ]

        super().__init__(
            *args,
            constraints=constraints,
            constraint_latent_resolution=constraint_latent_resolution,
            constraint_eval_resolution=constraint_eval_resolution,
            trellis2_model_name=trellis2_model_name,
            trellis2_device=trellis2_device,
            encode_constraint_in_collate=encode_constraint_in_collate,
            trellis2_batch_voxelize_workers=trellis2_batch_voxelize_workers,
            enable_geo_tokens=enable_geo_tokens,
            **kwargs,
        )

    def get_instance(self, root, instance):
        pack = super().get_instance(root, instance)
        if self.enable_geo_token_semantics:
            self.prepare_geo_token_semantics_pack(pack)
        return pack

    def _stack_snapshot_mesh_views(self, batch):
        gt = torch.stack(
            [self.get_mesh_snapshot(item, resolution=self.snapshot_mesh_resolution) for item in batch],
            dim=0,
        )
        parts_full = torch.stack(
            [
                self.get_constraint_parts_snapshot(
                    item,
                    resolution=self.snapshot_mesh_resolution,
                    mode="full",
                )
                for item in batch
            ],
            dim=0,
        )
        parts_semantic = torch.stack(
            [self.get_constraint_semantic_parts_snapshot(item, resolution=self.snapshot_mesh_resolution) for item in batch],
            dim=0,
        )
        semantic_labels = torch.stack(
            [self.get_constraint_semantic_labels_snapshot(item, resolution=self.snapshot_mesh_resolution) for item in batch],
            dim=0,
        )
        constraint = torch.stack(
            [self.get_constraint_geometry_snapshot(item, resolution=self.snapshot_mesh_resolution) for item in batch],
            dim=0,
        )
        constraint_decoded = torch.stack(
            [self.get_constraint_decode_summary_snapshot(item, resolution=self.snapshot_mesh_resolution) for item in batch],
            dim=0,
        )
        constraint_signal = torch.stack(
            [self.get_constraint_signal_snapshot(item, resolution=self.snapshot_mesh_resolution) for item in batch],
            dim=0,
        )
        constraint_signal_decoded = torch.stack(
            [self.get_constraint_signal_mask_snapshot(item, resolution=self.snapshot_mesh_resolution) for item in batch],
            dim=0,
        )
        return (
            gt,
            parts_full,
            parts_semantic,
            semantic_labels,
            constraint,
            constraint_decoded,
            constraint_signal,
            constraint_signal_decoded,
        )

    def collate_fn(self, batch):
        collate_t0 = time.perf_counter()

        # Voxelize the constraint meshes here (CPU, dataloader worker); the trainer's
        # prepare_batch_for_trainer runs the CUDA TRELLIS.2 encode and builds geo_tokens.
        ovx_list, signal_attrs_list, signal_stats_list, timing, empty_voxel_retries = (
            self._voxelize_batch_constraint_meshes(batch)
        )
        batch_timing = {
            "trellis2_total_s": float(timing.get("total_s", 0.0)),
            "trellis2_mesh_to_ovoxel_total_s": float(timing.get("mesh_to_ovoxel_total_s", 0.0)),
            "trellis2_mesh_to_ovoxel_wall_s": float(timing.get("mesh_to_ovoxel_wall_s", 0.0)),
            "trellis2_empty_voxel_retries": float(empty_voxel_retries),
            "signal_normal_match_ratio_avg": float(timing.get("signal_normal_match_ratio_avg", 0.0)),
            "signal_hull_voxel_count_avg": float(timing.get("signal_hull_voxel_count_avg", 0.0)),
            "signal_avoidance_voxel_count_avg": float(timing.get("signal_avoidance_voxel_count_avg", 0.0)),
            "signal_build_s": float(timing.get("signal_build_s", 0.0)),
        }
        for item, ovx, signal_attrs in zip(batch, ovx_list, signal_attrs_list):
            item["constraint_ovoxel"] = self._pack_constraint_ovoxel(ovx, signal_attrs=signal_attrs)

        mesh_load_s = 0.0
        mesh_simplify_s = 0.0
        constraint_apply_s = 0.0
        constraint_targets_build_s = 0.0
        getitem_total_s = 0.0
        mesh_faces_in = []
        mesh_faces_out = []
        mesh_simplified = 0
        input_faces = []
        working_faces = []
        simplified = 0

        for item in batch:
            perf_item = item.get("_perf", {})
            if isinstance(perf_item, dict):
                mesh_load_s += float(perf_item.get("mesh_load_s", 0.0))
                mesh_simplify_s += float(perf_item.get("mesh_simplify_s", 0.0))
                constraint_apply_s += float(perf_item.get("constraint_apply_s", 0.0))
                constraint_targets_build_s += float(perf_item.get("constraint_targets_build_s", 0.0))
                getitem_total_s += float(perf_item.get("getitem_total_s", 0.0))
                if "mesh_faces_in" in perf_item:
                    mesh_faces_in.append(float(perf_item.get("mesh_faces_in", 0.0)))
                if "mesh_faces_out" in perf_item:
                    mesh_faces_out.append(float(perf_item.get("mesh_faces_out", 0.0)))
                mesh_simplified += int(bool(perf_item.get("mesh_simplified", 0.0)))

            gc = item.get("geometry_constraint", {})
            aux = gc.get("aux", {}) if isinstance(gc, dict) else {}
            aux_candidates = []
            if isinstance(aux, dict):
                if "input_face_count" in aux:
                    aux_candidates.append(aux)
                else:
                    aux_candidates.extend(v for v in aux.values() if isinstance(v, dict) and "input_face_count" in v)

            for aux_item in aux_candidates:
                try:
                    input_faces.append(float(aux_item.get("input_face_count", 0.0)))
                    working_faces.append(float(aux_item.get("working_face_count", 0.0)))
                    simplified += int(bool(aux_item.get("mesh_simplified_for_constraint", False)))
                except Exception:
                    pass

        x_0 = torch.stack([item["x_0"] for item in batch], dim=0)
        cond = [item["cond"] for item in batch]

        has_dense_targets = all(
            item.get("constraint_surface") is not None
            and item.get("constraint_avoidance_surface") is not None
            and item.get("constraint_avoidance_volume") is not None
            and item.get("constraint_touchable_surface") is not None
            and item.get("constraint_touchable_forbidden_volume") is not None
            for item in batch
        )

        semantic_samples = None
        semantic_label_hist_metrics: Dict[str, float] = {}
        semantic_unique_labels_active = 0.0
        if self.enable_geo_token_semantics:
            semantic_samples = []
            semantic_label_counts: Dict[str, float] = {}
            for item in batch:
                semantic_sample = item.get("geo_token_semantics")
                semantic_samples.append(semantic_sample)
                if isinstance(semantic_sample, dict):
                    for label in semantic_sample.get("label_texts", []):
                        slug = _semantic_metric_slug(label)
                        if slug:
                            semantic_label_counts[slug] = semantic_label_counts.get(slug, 0.0) + 1.0
            batch_denom = float(max(1, len(batch)))
            semantic_unique_labels_active = float(len(semantic_label_counts))
            semantic_label_hist_metrics = {
                f"semantic_label_count__{slug}": float(count)
                for slug, count in sorted(semantic_label_counts.items())
            }
            semantic_label_hist_metrics.update(
                {
                    f"semantic_label_frac__{slug}": float(count / batch_denom)
                    for slug, count in sorted(semantic_label_counts.items())
                }
            )

        constraint_surface = None
        constraint_avoidance_surface = None
        constraint_avoidance_volume = None
        constraint_touchable_surface = None
        constraint_touchable_forbidden_volume = None
        if has_dense_targets:
            constraint_surface = torch.stack([item["constraint_surface"] for item in batch], dim=0)
            constraint_avoidance_surface = torch.stack([item["constraint_avoidance_surface"] for item in batch], dim=0)
            constraint_avoidance_volume = torch.stack([item["constraint_avoidance_volume"] for item in batch], dim=0)
            constraint_touchable_surface = torch.stack([item["constraint_touchable_surface"] for item in batch], dim=0)
            constraint_touchable_forbidden_volume = torch.stack(
                [item["constraint_touchable_forbidden_volume"] for item in batch],
                dim=0,
            )

        # Semantic samples are materialized per token in prepare_batch_for_trainer.
        geo_token_semantics = None
        if semantic_samples is not None and any(
            isinstance(sample, dict) and len(sample.get("label_texts", [])) > 0 for sample in semantic_samples
        ):
            geo_token_semantics = {"samples": semantic_samples}

        packed = {
            "x_0": x_0,
            "cond": cond,
            "geo_tokens": None,
            "geo_token_semantics": geo_token_semantics,
            "_perf": {
                **batch_timing,
                "mesh_load_s": mesh_load_s / max(1, len(batch)),
                "mesh_simplify_s": mesh_simplify_s / max(1, len(batch)),
                "getitem_total_s_avg": getitem_total_s / max(1, len(batch)),
                "getitem_total_s_sum": float(getitem_total_s),
                "mesh_faces_in_avg": (sum(mesh_faces_in) / len(mesh_faces_in)) if len(mesh_faces_in) > 0 else 0.0,
                "mesh_faces_out_avg": (sum(mesh_faces_out) / len(mesh_faces_out)) if len(mesh_faces_out) > 0 else 0.0,
                "mesh_simplified_frac": float(mesh_simplified) / max(1, len(batch)),
                "constraint_apply_s": constraint_apply_s / max(1, len(batch)),
                "constraint_input_faces_avg": (sum(input_faces) / len(input_faces)) if len(input_faces) > 0 else 0.0,
                "constraint_working_faces_avg": (sum(working_faces) / len(working_faces))
                if len(working_faces) > 0
                else 0.0,
                "constraint_mesh_simplified_frac": float(simplified) / max(1, len(input_faces)),
                "constraint_targets_build_s_avg": constraint_targets_build_s / max(1, len(batch)),
                "constraint_targets_build_s_sum": float(constraint_targets_build_s),
                "constraint_has_avoidance_frac": float(
                    sum(float(item.get("_perf", {}).get("constraint_has_avoidance", 0.0)) for item in batch)
                ) / max(1, len(batch)),
                "constraint_has_touchable_frac": float(
                    sum(float(item.get("_perf", {}).get("constraint_has_touchable", 0.0)) for item in batch)
                ) / max(1, len(batch)),
                "part_constraint_fallback_frac": float(
                    sum(float(item.get("_perf", {}).get("part_constraint_fallback", 0.0)) for item in batch)
                ) / max(1, len(batch)),
                "part_constraint_missing_segmented_frac": float(
                    sum(float(item.get("_perf", {}).get("part_constraint_missing_segmented", 0.0)) for item in batch)
                ) / max(1, len(batch)),
                "semantic_regions_available_frac": float(
                    sum(float(item.get("_perf", {}).get("semantic_regions_available", 0.0)) for item in batch)
                ) / max(1, len(batch)),
                "semantic_parts_hull_present_frac": float(
                    sum(float(item.get("_perf", {}).get("semantic_parts_hull_present", 0.0)) for item in batch)
                ) / max(1, len(batch)),
                "semantic_selected_part_count_avg": float(
                    sum(float(item.get("_perf", {}).get("semantic_selected_part_count", 0.0)) for item in batch)
                ) / max(1, len(batch)),
                "semantic_eligible_part_count_avg": float(
                    sum(float(item.get("_perf", {}).get("semantic_eligible_part_count", 0.0)) for item in batch)
                ) / max(1, len(batch)),
                "semantic_selected_labeled_frac": float(
                    sum(float(item.get("_perf", {}).get("semantic_selected_labeled_frac", 0.0)) for item in batch)
                ) / max(1, len(batch)),
                "semantic_num_labels_avg": float(
                    sum(float(item.get("_perf", {}).get("semantic_num_labels", 0.0)) for item in batch)
                ) / max(1, len(batch)),
                "semantic_active_label_count_avg": float(
                    sum(float(item.get("_perf", {}).get("semantic_active_label_count", 0.0)) for item in batch)
                ) / max(1, len(batch)),
                "semantic_active_given_eligible_frac": float(
                    sum(float(item.get("_perf", {}).get("semantic_active_given_eligible", 0.0)) for item in batch)
                ) / max(1, len(batch)),
                "semantic_label_confidence_avg": float(
                    sum(float(item.get("_perf", {}).get("semantic_label_confidence_avg", 0.0)) for item in batch)
                ) / max(1, len(batch)),
                "semantic_zero_label_frac": float(
                    sum(float(item.get("_perf", {}).get("semantic_zero_label", 0.0)) for item in batch)
                ) / max(1, len(batch)),
                "semantic_labeled_sample_frac": float(
                    sum(1.0 - float(item.get("_perf", {}).get("semantic_zero_label", 0.0)) for item in batch)
                ) / max(1, len(batch)),
                "semantic_unique_labels_active": float(semantic_unique_labels_active),
                **semantic_label_hist_metrics,
                "collate_total_s": float(time.perf_counter() - collate_t0),
            },
        }

        if has_dense_targets:
            packed["constraint_surface"] = constraint_surface
            packed["constraint_avoidance_surface"] = constraint_avoidance_surface
            packed["constraint_avoidance_volume"] = constraint_avoidance_volume
            packed["constraint_touchable_surface"] = constraint_touchable_surface
            packed["constraint_touchable_forbidden_volume"] = constraint_touchable_forbidden_volume

        packed["constraint_ovoxel"] = [item["constraint_ovoxel"] for item in batch]

        if self.enable_snapshot_mesh_views:
            try:
                (
                    gt_mesh,
                    partsam,
                    semantic_parts,
                    semantic_labels,
                    constraint,
                    constraint_decoded,
                    constraint_signal,
                    constraint_signal_decoded,
                ) = self._stack_snapshot_mesh_views(batch)
                packed["gt_mesh"] = gt_mesh
                packed["partsam"] = partsam
                packed["semantic_parts"] = semantic_parts
                packed["semantic_labels"] = semantic_labels
                packed["constraint"] = constraint
                packed["constraint_decoded"] = constraint_decoded
                packed["constraint_signal"] = constraint_signal
                packed["constraint_signal_decoded"] = constraint_signal_decoded
            except RuntimeError as exc:
                msg = str(exc).lower()
                if "cuda" in msg or "cudamalloc" in msg:
                    self.enable_snapshot_mesh_views = False
                    h = int(self.snapshot_mesh_resolution) * 2
                    zeros = torch.zeros(len(batch), 3, h, h)
                    packed["gt_mesh"] = zeros.clone()
                    packed["partsam"] = zeros.clone()
                    packed["semantic_parts"] = zeros.clone()
                    packed["semantic_labels"] = zeros.clone()
                    packed["constraint"] = zeros.clone()
                    packed["constraint_decoded"] = zeros.clone()
                    packed["constraint_signal"] = zeros.clone()
                    packed["constraint_signal_decoded"] = zeros
                else:
                    raise

        return packed

    @torch.no_grad()
    def sample_constraint_snapshots(
        self,
        num_samples: int = 4,
        resolution: int = 256,
    ) -> Dict[str, torch.Tensor]:
        if len(self.instances) == 0:
            return {}

        n = max(1, min(num_samples, len(self.instances)))
        ids = np.random.choice(len(self.instances), size=n, replace=False)

        mesh_images = []
        constraint_images = []
        signal_normals_images = []
        signal_mask_images = []

        for idx in ids:
            root, instance = self.instances[int(idx)]
            pack = self.get_instance(root, instance)
            mesh_images.append(self.get_mesh_snapshot(pack, resolution=resolution))
            constraint_images.append(self.get_constraint_geometry_snapshot(pack, resolution=resolution))
            signal_normals_images.append(self.get_constraint_signal_snapshot(pack, resolution=resolution))
            signal_mask_images.append(self.get_constraint_signal_mask_snapshot(pack, resolution=resolution))

        return {
            "mesh": torch.stack(mesh_images),
            "constraint": torch.stack(constraint_images),
            "constraint_signal": torch.stack(signal_normals_images),
            "constraint_signal_decoded": torch.stack(signal_mask_images),
        }
