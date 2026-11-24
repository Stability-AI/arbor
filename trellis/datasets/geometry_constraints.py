"""
Geometry constraint processing and visualization.

GeometryConstraintMixin applies constraints to the loaded mesh (from GeometryMeshMixin)
and adds geometry_constraint = {mesh, source_mesh, components, aux} to the pack.

GeometryConstraintVisMixin provides snapshot and video rendering of the constraint mesh.
The source mesh is rendered by GeometryMeshVisMixin; combining is done in viz scripts.
"""

from typing import Any, Dict, List, Optional, Sequence

import hashlib
import os
import time
import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw, ImageFont
import torch

from ..constraints import ConstraintComponent, GeometryConstraint
from ..constraints.registry import build_constraint
from ..utils.constraint_signal_builder import build_constraint_signal_cache
from ..utils.constraint_targets import build_tag_colored_constraint_mesh


class GeometryConstraintMixin:
    """Applies geometry constraints to loaded mesh.

    Reads pack[mesh] (from GeometryMeshMixin) and adds
    pack[geometry_constraint] = {
        mesh: merged,
        source_mesh: mesh,
        components: [{name, tag, mesh, aux}],
        aux: aggregated aux,
    }.

    If constraint_seed is set, the RNG used for constraint application is deterministic
    per (dataset folder name, instance), so the same sample always yields the same constraint.
    """

    def __init__(
        self,
        roots,
        constraints: Optional[Sequence[Dict[str, Any]]] = None,
        constraint_seed: Optional[int] = None,
        **kwargs,
    ):
        self.constraints = self._build_constraints(constraints)
        self.constraint_seed = constraint_seed
        super().__init__(roots, **kwargs)

    @staticmethod
    def _build_constraint(spec: Dict[str, Any]) -> GeometryConstraint:
        return build_constraint(spec)

    @classmethod
    def _build_constraints(cls, specs: Optional[Sequence[Dict[str, Any]]]) -> List[GeometryConstraint]:
        if specs is None:
            return []
        return [cls._build_constraint(spec) for spec in specs]

    def _instance_metadata(self, instance: str) -> Dict[str, Any]:
        try:
            row = self.metadata.loc[instance]
        except Exception:
            return {}

        try:
            if getattr(row, "ndim", 1) == 2:
                row = row.iloc[0]
            out = row.to_dict()
            if isinstance(out, dict):
                return out
        except Exception:
            pass
        return {}

    def _append_component(self, components: List[Dict[str, Any]], component: ConstraintComponent, fallback_name: str) -> None:
        mesh = component.mesh
        if mesh is None or not mesh.has_vertices() or len(mesh.vertices) == 0:
            return
        components.append(
            {
                "name": str(component.name or fallback_name),
                "tag": str(component.tag or "hull").lower(),
                "mesh": mesh,
                "aux": component.aux or {},
            }
        )

    def _build_constraint_components(self, constraints: List[GeometryConstraint], results) -> List[Dict[str, Any]]:
        components: List[Dict[str, Any]] = []
        for constraint, result in zip(constraints, results):
            if getattr(result, "components", None):
                for component in result.components:
                    self._append_component(components, component, constraint.__class__.__name__)
                continue
            mesh = result.mesh
            if mesh is None or not mesh.has_vertices() or len(mesh.vertices) == 0:
                continue
            components.append(
                {
                    "name": constraint.__class__.__name__,
                    "tag": str(getattr(constraint, "constraint_tag", "hull")).lower(),
                    "mesh": mesh,
                    "aux": result.aux or {},
                }
            )
        return components

    def _aggregate_aux(self, constraints: List[GeometryConstraint], results) -> Dict[str, Any]:
        payloads = []
        for constraint, result in zip(constraints, results):
            aux = result.aux if isinstance(result.aux, dict) else None
            if aux:
                payloads.append((constraint.__class__.__name__, aux))
        if len(payloads) == 1:
            return dict(payloads[0][1])
        return {name: aux for name, aux in payloads}

    @staticmethod
    def _iter_aux_dicts(payload: Any):
        if isinstance(payload, dict):
            yield payload
            for value in payload.values():
                yield from GeometryConstraintMixin._iter_aux_dicts(value)
        elif isinstance(payload, (list, tuple)):
            for value in payload:
                yield from GeometryConstraintMixin._iter_aux_dicts(value)

    @staticmethod
    def _constraint_availability_perf(components: List[Dict[str, Any]], aux: Dict[str, Any]) -> Dict[str, float]:
        has_avoidance = any(str(component.get("tag", "")).lower() == "avoidance" for component in components)
        has_touchable = any(str(component.get("tag", "")).lower() == "touchable" for component in components)

        fallback_reason = None
        for aux_dict in GeometryConstraintMixin._iter_aux_dicts(aux):
            reason = aux_dict.get("part_constraint_fallback")
            if isinstance(reason, str) and reason:
                fallback_reason = reason
                break

        return {
            "constraint_has_avoidance": 1.0 if has_avoidance else 0.0,
            "constraint_has_touchable": 1.0 if has_touchable else 0.0,
            "part_constraint_fallback": 1.0 if fallback_reason is not None else 0.0,
            "part_constraint_missing_segmented": 1.0 if fallback_reason == "missing_segmented_mesh" else 0.0,
        }

    def get_instance(self, root, instance):
        pack = super().get_instance(root, instance)
        mesh = pack["mesh"]
        context = {
            "root": root,
            "instance": instance,
            "pack": pack,
            "metadata": self._instance_metadata(instance),
        }

        t0 = time.perf_counter()
        if not self.constraints:
            merged = o3d.geometry.TriangleMesh()
            aux = {}
            components: List[Dict[str, Any]] = []
        else:
            if self.constraint_seed is not None:
                # Keyed by the dataset folder name (not its absolute path) so fixed snapshot
                # constraints are the same on every machine.
                root_key = os.path.basename(os.path.normpath(str(root)))
                seed_key = f"{self.constraint_seed}|{root_key}|{instance}".encode("utf-8")
                seed = int.from_bytes(hashlib.blake2b(seed_key, digest_size=8).digest(), "little") % (2**32)
                rng = np.random.default_rng(seed)
            else:
                rng = np.random.default_rng()

            results = [constraint.apply(mesh, rng=rng, context=context) for constraint in self.constraints]
            components = self._build_constraint_components(self.constraints, results)
            comp_meshes = [component["mesh"] for component in components]
            if comp_meshes:
                from ..utils.render_utils import merge_meshes_o3d

                merged = merge_meshes_o3d(comp_meshes)
            else:
                merged = o3d.geometry.TriangleMesh()
            aux = self._aggregate_aux(self.constraints, results)

        pack["geometry_constraint"] = {
            "mesh": merged,
            "source_mesh": mesh,
            "components": components,
            "aux": aux,
        }
        if components:
            pack["_constraint_signal_cache"] = build_constraint_signal_cache(
                pack["geometry_constraint"],
                resolution=int(getattr(self, "constraint_latent_resolution", 512)),
            )
        pack["_constraint_context"] = context
        perf = pack.setdefault("_perf", {})
        perf["constraint_apply_s"] = perf.get("constraint_apply_s", 0.0) + (time.perf_counter() - t0)
        perf.update(self._constraint_availability_perf(components, aux))
        return pack


class GeometryConstraintVisMixin:
    """Visualization for constraints.

    Source mesh viz is handled by GeometryMeshVisMixin (get_mesh_snapshot / get_mesh_video).
    """

    @staticmethod
    def _part_palette_color(index: int) -> np.ndarray:
        palette = np.asarray(
            [
                [0.95, 0.35, 0.35],
                [0.20, 0.85, 0.95],
                [0.95, 0.80, 0.20],
                [0.65, 0.45, 0.95],
                [0.20, 0.90, 0.45],
                [0.95, 0.55, 0.15],
                [0.95, 0.25, 0.75],
                [0.60, 0.90, 0.25],
                [0.25, 0.55, 0.95],
                [0.95, 0.65, 0.55],
                [0.55, 0.95, 0.85],
                [0.85, 0.85, 0.30],
            ],
            dtype=np.float64,
        )
        return palette[int(index) % len(palette)]

    @staticmethod
    def _recolor_parts_meshes(parts) -> List[o3d.geometry.TriangleMesh]:
        recolored: List[o3d.geometry.TriangleMesh] = []
        for i, part in enumerate(parts):
            mesh = o3d.geometry.TriangleMesh(part["mesh"])
            if mesh.has_vertices() and len(mesh.vertices) > 0:
                mesh.paint_uniform_color(GeometryConstraintVisMixin._part_palette_color(i).tolist())
            recolored.append(mesh)
        return recolored

    @staticmethod
    def _load_partsam_source_parts(pack):
        context = pack.get("_constraint_context")
        if not isinstance(context, dict):
            return None
        try:
            from ..constraints.parts_hull import PartSegmentHullConstraint
        except Exception:
            return None

        helper = PartSegmentHullConstraint(
            preserve_full_selected_parts=True,
            store_part_visual_meshes=False,
            max_selected_parts=4,
        )
        segmented_mesh_path = helper._resolve_segmented_path(context, helper.segmented_subdir)
        if segmented_mesh_path is None and not (
            isinstance(pack.get("_mesh_source"), dict)
            and pack["_mesh_source"].get("mode") == "segmented_v2"
        ):
            return None
        parts = helper._load_parts_from_context(context, segmented_mesh_path)
        if len(parts) == 0:
            return None
        return parts

    @staticmethod
    def _build_partsam_display_color_map(parts) -> Dict[tuple, tuple]:
        display_map: Dict[tuple, tuple] = {}
        if not isinstance(parts, list):
            return display_map
        for i, part in enumerate(parts):
            rgb = part.get("color_rgb") if isinstance(part, dict) else None
            if not isinstance(rgb, (list, tuple, np.ndarray)) or len(rgb) < 3:
                continue
            display = tuple(int(round(float(v) * 255.0)) for v in GeometryConstraintVisMixin._part_palette_color(i).tolist())
            display_map[tuple(int(v) for v in rgb[:3])] = display
        return display_map

    @staticmethod
    def _build_partsam_visual_mesh_from_source(pack):
        try:
            from ..utils.render_utils import merge_meshes_o3d
        except Exception:
            return None
        parts = GeometryConstraintVisMixin._load_partsam_source_parts(pack)
        if not isinstance(parts, list) or len(parts) == 0:
            return None
        recolored = GeometryConstraintVisMixin._recolor_parts_meshes(parts)
        return merge_meshes_o3d(recolored, preserve_vertex_colors=True)

    @staticmethod
    def _constraint_aux_candidates(pack) -> List[Dict[str, Any]]:
        gc = pack.get("geometry_constraint", {})
        if not isinstance(gc, dict):
            return []

        def walk_dicts(payload):
            if isinstance(payload, dict):
                yield payload
                for value in payload.values():
                    yield from walk_dicts(value)
            elif isinstance(payload, (list, tuple)):
                for value in payload:
                    yield from walk_dicts(value)

        candidates: List[Dict[str, Any]] = []
        seen = set()

        def add_payload(payload):
            for entry in walk_dicts(payload):
                if not isinstance(entry, dict):
                    continue
                key = id(entry)
                if key in seen:
                    continue
                seen.add(key)
                candidates.append(entry)

        add_payload(gc.get("aux"))
        components = gc.get("components")
        if isinstance(components, list):
            for component in components:
                if isinstance(component, dict):
                    add_payload(component.get("aux"))
        return candidates

    @staticmethod
    def _get_part_visual_mesh(pack, mode: str = "full"):
        candidates = GeometryConstraintVisMixin._constraint_aux_candidates(pack)
        if len(candidates) == 0:
            return None

        mode = str(mode or "full").lower()
        if mode not in {"full", "selected", "auto"}:
            mode = "full"

        def _find(key: str):
            for entry in candidates:
                mesh = entry.get(key)
                if mesh is not None and mesh.has_vertices() and len(mesh.vertices) > 0:
                    return mesh
            return None

        if mode in {"full", "auto"}:
            mesh = GeometryConstraintVisMixin._build_partsam_visual_mesh_from_source(pack)
            if mesh is not None:
                return mesh
            mesh = _find("parts_colored_mesh")
            if mesh is not None:
                return mesh

        if mode in {"selected", "auto"}:
            mesh = _find("selected_parts_colored_mesh")
            if mesh is not None:
                return mesh

        return None

    @staticmethod
    def _get_constraint_geometry_mesh(pack):
        gc = pack.get("geometry_constraint", {})
        if not isinstance(gc, dict):
            return o3d.geometry.TriangleMesh()

        mesh = gc.get("mesh")
        if mesh is None:
            mesh = o3d.geometry.TriangleMesh()
        return mesh

    @staticmethod
    def _get_constraint_signal_mesh(pack):
        gc = pack.get("geometry_constraint", {})
        if not isinstance(gc, dict):
            return o3d.geometry.TriangleMesh()
        return build_tag_colored_constraint_mesh(gc)

    @staticmethod
    def _semantic_unlabeled_selected_color() -> np.ndarray:
        return np.asarray([0.20, 0.86, 0.34], dtype=np.float64)

    @staticmethod
    def _mesh_from_payload(payload: Optional[Dict[str, Any]]) -> Optional[o3d.geometry.TriangleMesh]:
        if not isinstance(payload, dict):
            return None
        verts = payload.get("verts")
        faces = payload.get("faces")
        if verts is None or faces is None:
            return None
        verts_np = np.asarray(verts, dtype=np.float64)
        faces_np = np.asarray(faces, dtype=np.int32)
        if verts_np.ndim != 2 or faces_np.ndim != 2 or verts_np.shape[0] == 0 or faces_np.shape[0] == 0:
            return None
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(verts_np)
        mesh.triangles = o3d.utility.Vector3iVector(faces_np)
        return mesh

    @staticmethod
    def _build_selected_semantic_visual_mesh(pack):
        try:
            from ..utils.render_utils import merge_meshes_o3d
        except Exception:
            return None
        for entry in GeometryConstraintVisMixin._constraint_aux_candidates(pack):
            records = entry.get("selected_part_records")
            if not isinstance(records, list) or len(records) == 0:
                continue
            active_rgbs = entry.get("semantic_active_part_rgbs") if isinstance(entry.get("semantic_active_part_rgbs"), list) else []
            active_colors = entry.get("semantic_active_label_colors") if isinstance(entry.get("semantic_active_label_colors"), list) else []
            active_map = {}
            for rgb, color in zip(active_rgbs, active_colors):
                if isinstance(rgb, (list, tuple)) and len(rgb) >= 3 and isinstance(color, (list, tuple)) and len(color) >= 3:
                    active_map[tuple(int(v) for v in rgb[:3])] = np.asarray(color[:3], dtype=np.float64) / 255.0
            meshes: List[o3d.geometry.TriangleMesh] = []
            for record in records:
                if not isinstance(record, dict):
                    continue
                mesh = GeometryConstraintVisMixin._mesh_from_payload(record.get("patch_mesh_payload"))
                if mesh is None or not mesh.has_vertices() or len(mesh.vertices) == 0:
                    continue
                rgb = record.get("color_rgb")
                rgb_key = tuple(int(v) for v in rgb[:3]) if isinstance(rgb, (list, tuple)) and len(rgb) >= 3 else None
                if rgb_key in active_map:
                    mesh.paint_uniform_color(active_map[rgb_key].tolist())
                else:
                    mesh.paint_uniform_color(GeometryConstraintVisMixin._semantic_unlabeled_selected_color().tolist())
                meshes.append(mesh)
            if len(meshes) > 0:
                return merge_meshes_o3d(meshes, preserve_vertex_colors=True)
        return None

    @staticmethod
    def _get_semantic_label_entries(pack) -> List[Dict[str, Any]]:
        display_color_map = GeometryConstraintVisMixin._build_partsam_display_color_map(
            GeometryConstraintVisMixin._load_partsam_source_parts(pack)
        )
        for entry in GeometryConstraintVisMixin._constraint_aux_candidates(pack):
            labels = entry.get("semantic_active_label_texts")
            active_rgbs = entry.get("semantic_active_part_rgbs")
            if not isinstance(labels, list) or len(labels) == 0:
                continue
            rgb_list = active_rgbs if isinstance(active_rgbs, list) else []
            out = []
            for idx, label in enumerate(labels):
                rgb = rgb_list[idx] if idx < len(rgb_list) else None
                rgb_key = tuple(int(v) for v in rgb[:3]) if isinstance(rgb, (list, tuple, np.ndarray)) and len(rgb) >= 3 else None
                display_color = display_color_map.get(rgb_key, (255, 255, 255))
                out.append({
                    "text": str(label),
                    "display_color": tuple(int(v) for v in display_color[:3]),
                })
            return out
        return []

    @staticmethod
    def _load_label_font(size: int):
        for font_path in (
            '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
            '/usr/share/fonts/dejavu/DejaVuSans.ttf',
        ):
            try:
                return ImageFont.truetype(font_path, size=size)
            except Exception:
                pass
        return ImageFont.load_default()

    @torch.no_grad()
    def get_constraint_semantic_parts_snapshot(self, pack, resolution=512):
        mesh = self._build_selected_semantic_visual_mesh(pack)
        if mesh is None:
            return torch.zeros(3, resolution * 2, resolution * 2)
        from ..utils.render_utils import render_mesh_o3d_snapshot

        return render_mesh_o3d_snapshot(mesh, resolution=resolution, mesh_channel='color')

    @torch.no_grad()
    def get_constraint_semantic_labels_snapshot(self, pack, resolution=512):
        entries = self._get_semantic_label_entries(pack)
        size = int(resolution) * 2
        canvas = Image.new('RGB', (size, size), color=(0, 0, 0))
        draw = ImageDraw.Draw(canvas)
        title_font = self._load_label_font(max(16, size // 18))
        line_font = self._load_label_font(max(14, size // 22))
        draw.text((12, 10), 'semantic labels', fill=(255, 255, 255), font=title_font)
        if len(entries) == 0:
            draw.text((12, size // 2 - 10), 'none', fill=(160, 160, 160), font=line_font)
        else:
            y = 48
            swatch = max(18, size // 16)
            text_x = 12 + swatch + 12
            for entry in entries[:3]:
                display_color = tuple(int(v) for v in entry.get("display_color", (255, 255, 255)))
                draw.rectangle([12, y, 12 + swatch, y + swatch], fill=display_color)
                draw.text((text_x, y), str(entry["text"]), fill=(255, 255, 255), font=line_font)
                y += swatch + 12
        arr = np.asarray(canvas, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1)

    @torch.no_grad()
    def get_constraint_geometry_snapshot(self, pack, resolution=512):
        mesh = self._get_constraint_geometry_mesh(pack)
        from ..utils.render_utils import render_mesh_o3d_snapshot

        return render_mesh_o3d_snapshot(mesh, resolution=resolution, mesh_channel="default")

    @torch.no_grad()
    def get_constraint_geometry_video(self, pack, num_frames=120, resolution=512):
        mesh = self._get_constraint_geometry_mesh(pack)
        from ..utils.render_utils import render_mesh_o3d_to_video_frames

        from ..utils.render_utils import render_mesh_o3d_to_video_frames

        from ..utils.render_utils import render_mesh_o3d_to_video_frames

        return render_mesh_o3d_to_video_frames(
            mesh,
            num_frames=num_frames,
            resolution=resolution,
            mesh_channel="default",
        )

    @torch.no_grad()
    def get_constraint_signal_snapshot(self, pack, resolution=512):
        mesh = self._get_constraint_signal_mesh(pack)
        from ..utils.render_utils import render_mesh_o3d_snapshot

        from ..utils.render_utils import render_mesh_o3d_snapshot

        return render_mesh_o3d_snapshot(mesh, resolution=resolution, mesh_channel="color")

    @torch.no_grad()
    def get_constraint_signal_video(self, pack, num_frames=120, resolution=512):
        mesh = self._get_constraint_signal_mesh(pack)
        from ..utils.render_utils import render_mesh_o3d_to_video_frames

        return render_mesh_o3d_to_video_frames(
            mesh,
            num_frames=num_frames,
            resolution=resolution,
            mesh_channel="color",
        )

    @torch.no_grad()
    def get_constraint_snapshot(self, pack, resolution=512):
        return self.get_constraint_geometry_snapshot(pack, resolution=resolution)

    @torch.no_grad()
    def get_constraint_video(self, pack, num_frames=120, resolution=512):
        return self.get_constraint_geometry_video(pack, num_frames=num_frames, resolution=resolution)

    @torch.no_grad()
    def get_constraint_parts_snapshot(self, pack, resolution=512, mode: str = "full"):
        mesh = self._get_part_visual_mesh(pack, mode=mode)
        if mesh is None:
            return torch.zeros(3, resolution * 2, resolution * 2)
        from ..utils.render_utils import render_mesh_o3d_snapshot

        return render_mesh_o3d_snapshot(mesh, resolution=resolution, mesh_channel="color")

    @torch.no_grad()
    def get_constraint_parts_video(self, pack, num_frames=120, resolution=512, mode: str = "full"):
        mesh = self._get_part_visual_mesh(pack, mode=mode)
        if mesh is None:
            return []
        from ..utils.render_utils import render_mesh_o3d_to_video_frames

        return render_mesh_o3d_to_video_frames(
            mesh,
            num_frames=num_frames,
            resolution=resolution,
            mesh_channel="color",
        )
