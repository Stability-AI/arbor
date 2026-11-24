"""
Geometry mesh loading and visualization.

GeometryMeshMixin loads the configured source mesh from disk and adds it to the pack.
GeometryMeshVisMixin provides snapshot (fast, for training) and video (slow, for debug)
rendering of the source mesh.
"""

import os
import time
from typing import Optional, Tuple

import numpy as np
import torch
import open3d as o3d


class GeometryMeshMixin:
    """Loads the configured source mesh from disk, optionally decimates it, then adds mesh to pack.

    Decimation strategy:
    - Primary: Quadric Error Metric (QEM) via Open3D simplify_quadric_decimation.
    - Fallback: deterministic face subsampling if simplification fails or undershoots.

    The original source mesh can be kept in `pack["mesh_original"]` for visualization.
    """

    def __init__(
        self,
        roots,
        mesh_simplify_max_faces: Optional[int] = None,
        mesh_simplify_method: str = "quadric",
        mesh_simplify_weld_exact: bool = False,
        mesh_max_source_faces: Optional[int] = None,
        mesh_store_original: bool = False,
        mesh_prefer_simplified: bool = False,
        mesh_simplified_filename: str = "mesh_simplified.ply",
        mesh_source_mode: str = "canonical",
        segmented_v2_subdir: str = "segments_v2",
        segmented_v2_metadata_key: str = "segmented_v2_path",
        segmented_v2_available_key: str = "segmented_v2_available",
        **kwargs,
    ):
        method = str(mesh_simplify_method).lower()
        if method not in {"none", "quadric"}:
            raise ValueError(
                f"mesh_simplify_method must be one of [none, quadric], got {mesh_simplify_method}"
            )

        mesh_source_mode = str(mesh_source_mode).lower()
        if mesh_source_mode not in {"canonical", "segmented_v2"}:
            raise ValueError(
                f"mesh_source_mode must be one of [canonical, segmented_v2], got {mesh_source_mode}"
            )

        self.mesh_simplify_max_faces = (
            None if mesh_simplify_max_faces is None else int(mesh_simplify_max_faces)
        )
        if self.mesh_simplify_max_faces is not None and self.mesh_simplify_max_faces <= 0:
            raise ValueError("mesh_simplify_max_faces must be > 0 when set")

        self.mesh_simplify_method = method
        # Weld vertices with bit-identical positions before quadric decimation (meshes over the face
        # cap only). Lossless for the surface; removes geometry duplicated under distinct vertex ids,
        # which Open3D's remove_duplicated_triangles misses and which can stall
        # simplify_quadric_decimation for a very long time.
        self.mesh_simplify_weld_exact = bool(mesh_simplify_weld_exact)
        # Exclude instances whose source mesh has more faces than this (read from the PLY header at
        # dataset build). Quadric decimation is superlinear in face count; multi-million-face meshes
        # can take minutes per item and stall every DDP rank.
        # The number excluded is reported in the dataset stats ("Over mesh face cap").
        self.mesh_max_source_faces = None if mesh_max_source_faces is None else int(mesh_max_source_faces)
        self.mesh_store_original = bool(mesh_store_original)
        self.mesh_prefer_simplified = bool(mesh_prefer_simplified)
        self.mesh_simplified_filename = str(mesh_simplified_filename)
        self.mesh_source_mode = mesh_source_mode
        self.segmented_v2_subdir = str(segmented_v2_subdir)
        self.segmented_v2_metadata_key = str(segmented_v2_metadata_key)
        self.segmented_v2_available_key = str(segmented_v2_available_key)

        super().__init__(roots, **kwargs)

    def _metadata_row_dict(self, instance: str):
        try:
            row = self.metadata.loc[instance]
        except Exception:
            return {}
        try:
            if getattr(row, "ndim", 1) == 2:
                row = row.iloc[0]
            out = row.to_dict()
            return out if isinstance(out, dict) else {}
        except Exception:
            return {}

    def _resolve_segmented_v2_path_from_row(self, root: str, instance: str, row: Optional[dict]) -> Optional[str]:
        candidates = []
        if isinstance(row, dict):
            has_v2 = row.get(self.segmented_v2_available_key)
            seg_v2_path = row.get(self.segmented_v2_metadata_key)
            if bool(has_v2) and isinstance(seg_v2_path, str) and seg_v2_path:
                if root is not None and not os.path.isabs(seg_v2_path):
                    candidates.append(os.path.join(root, seg_v2_path))
                else:
                    candidates.append(seg_v2_path)
        candidates.append(os.path.join(root, self.segmented_v2_subdir, f"{instance}.ply"))
        for path in candidates:
            if path and os.path.exists(path):
                return path
        return None

    @staticmethod
    def _ply_face_count(path: str) -> Optional[int]:
        try:
            with open(path, "rb") as f:
                for _ in range(64):
                    line = f.readline()
                    if line.startswith(b"element face"):
                        return int(line.split()[-1])
                    if not line or line.startswith(b"end_header"):
                        break
        except OSError:
            return None
        return None

    def filter_metadata_for_root(self, root: str, metadata):
        metadata, stats = super().filter_metadata(metadata)
        if len(metadata) == 0:
            stats["With mesh source"] = 0
            stats["With pre-simplified mesh source"] = 0
            stats["With segmented v2 source"] = 0
            return metadata, stats

        keep_mask = []
        simplified_source_count = 0
        segmented_v2_count = 0
        over_face_cap = 0
        for row in metadata.to_dict("records"):
            instance = row["sha256"]
            render_dir = os.path.join(root, "renders", instance)
            simplified_path = os.path.join(render_dir, self.mesh_simplified_filename)
            mesh_path = os.path.join(render_dir, "mesh.ply")
            has_simplified = os.path.exists(simplified_path)
            has_segmented_v2 = self._resolve_segmented_v2_path_from_row(root, instance, row) is not None

            if self.mesh_source_mode == "segmented_v2":
                has_mesh_source = has_segmented_v2
            else:
                has_mesh_source = has_simplified or os.path.exists(mesh_path)

            if has_mesh_source and self.mesh_max_source_faces is not None:
                source_path, _, _ = self._resolve_mesh_path(root, instance, row=row)
                n_faces = self._ply_face_count(source_path)
                if n_faces is not None and n_faces > self.mesh_max_source_faces:
                    has_mesh_source = False
                    over_face_cap += 1

            keep_mask.append(bool(has_mesh_source))
            if has_mesh_source and has_simplified:
                simplified_source_count += 1
            if has_mesh_source and has_segmented_v2:
                segmented_v2_count += 1

        metadata = metadata.loc[keep_mask].copy()
        stats["With mesh source"] = len(metadata)
        stats["With pre-simplified mesh source"] = simplified_source_count
        stats["With segmented v2 source"] = segmented_v2_count
        if self.mesh_max_source_faces is not None:
            stats["Over mesh face cap"] = over_face_cap
            print(f"[DATASET][FACE-CAP] {root}: excluded {over_face_cap} instances with > "
                  f"{self.mesh_max_source_faces} source faces", flush=True)
        return metadata, stats

    def _resolve_mesh_path(self, root: str, instance: str, row: Optional[dict] = None) -> Tuple[str, bool, str]:
        if self.mesh_source_mode == "segmented_v2":
            segmented_v2_path = self._resolve_segmented_v2_path_from_row(root, instance, row)
            if segmented_v2_path is None:
                raise FileNotFoundError(f"Missing segmented_v2 source for {instance}")
            return segmented_v2_path, False, "segmented_v2"

        render_dir = os.path.join(root, "renders", instance)
        simplified_path = os.path.join(render_dir, self.mesh_simplified_filename)
        if self.mesh_prefer_simplified and os.path.exists(simplified_path):
            return simplified_path, True, "canonical"
        return os.path.join(render_dir, "mesh.ply"), False, "canonical"

    @staticmethod
    def _clean_mesh(mesh: o3d.geometry.TriangleMesh) -> o3d.geometry.TriangleMesh:
        mesh.remove_degenerate_triangles()
        mesh.remove_duplicated_triangles()
        mesh.remove_unreferenced_vertices()
        return mesh

    @staticmethod
    def _subsample_mesh_faces(mesh: o3d.geometry.TriangleMesh, target_faces: int) -> o3d.geometry.TriangleMesh:
        verts = np.asarray(mesh.vertices)
        tris = np.asarray(mesh.triangles)
        if tris.shape[0] <= target_faces:
            return mesh

        idx = np.linspace(0, tris.shape[0] - 1, num=target_faces, dtype=np.int64)
        tris_sub = tris[idx]
        used = np.unique(tris_sub.reshape(-1))
        remap = np.full((verts.shape[0],), -1, dtype=np.int64)
        remap[used] = np.arange(used.shape[0], dtype=np.int64)

        out = o3d.geometry.TriangleMesh()
        out.vertices = o3d.utility.Vector3dVector(verts[used])
        out.triangles = o3d.utility.Vector3iVector(remap[tris_sub])
        return out

    @staticmethod
    def _weld_exact_duplicate_vertices(mesh: o3d.geometry.TriangleMesh) -> o3d.geometry.TriangleMesh:
        verts = np.asarray(mesh.vertices)
        tris = np.asarray(mesh.triangles)
        unique_verts, inverse = np.unique(verts, axis=0, return_inverse=True)
        out = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(unique_verts),
            o3d.utility.Vector3iVector(inverse.reshape(-1)[tris]),
        )
        return GeometryMeshMixin._clean_mesh(out)

    def _maybe_simplify_mesh(self, mesh: o3d.geometry.TriangleMesh):
        in_faces = int(np.asarray(mesh.triangles).shape[0])
        target = self.mesh_simplify_max_faces
        self._last_weld_faces_removed = 0

        if (
            target is None
            or self.mesh_simplify_method == "none"
            or in_faces <= target
        ):
            return mesh, False, in_faces, in_faces, 0.0

        t0 = time.perf_counter()
        simplified = False
        working = o3d.geometry.TriangleMesh(mesh)
        if self.mesh_simplify_weld_exact:
            working = self._weld_exact_duplicate_vertices(working)
            self._last_weld_faces_removed = in_faces - int(np.asarray(working.triangles).shape[0])
            if int(np.asarray(working.triangles).shape[0]) <= int(target):
                dt = time.perf_counter() - t0
                return working, True, in_faces, int(np.asarray(working.triangles).shape[0]), dt

        if self.mesh_simplify_method == "quadric":
            try:
                working = working.simplify_quadric_decimation(int(target))
                simplified = True
            except Exception:
                simplified = False

        working = self._clean_mesh(working)
        out_faces = int(np.asarray(working.triangles).shape[0])

        if out_faces == 0 or out_faces > int(target):
            working = self._subsample_mesh_faces(o3d.geometry.TriangleMesh(mesh), int(target))
            working = self._clean_mesh(working)
            out_faces = int(np.asarray(working.triangles).shape[0])
            simplified = True

        dt = time.perf_counter() - t0
        return working, simplified, in_faces, out_faces, dt

    def get_instance(self, root, instance):
        pack = super().get_instance(root, instance)
        t0 = time.perf_counter()
        row = self._metadata_row_dict(instance)
        mesh_path, used_simplified_source, source_mode = self._resolve_mesh_path(root, instance, row=row)
        mesh = o3d.io.read_triangle_mesh(mesh_path)
        mesh = self._clean_mesh(mesh)

        mesh_simplify_s = 0.0
        mesh_simplified = False
        mesh_faces_in = int(np.asarray(mesh.triangles).shape[0])
        mesh_faces_out = mesh_faces_in

        mesh_working, mesh_simplified, mesh_faces_in, mesh_faces_out, mesh_simplify_s = self._maybe_simplify_mesh(mesh)
        pack["mesh"] = mesh_working
        if self.mesh_store_original:
            pack["mesh_original"] = mesh
        pack["_mesh_source"] = {
            "mode": source_mode,
            "path": mesh_path,
        }

        perf = pack.setdefault("_perf", {})
        perf["mesh_load_s"] = perf.get("mesh_load_s", 0.0) + (time.perf_counter() - t0)
        perf["mesh_simplify_s"] = perf.get("mesh_simplify_s", 0.0) + float(mesh_simplify_s)
        perf["mesh_faces_in"] = float(mesh_faces_in)
        perf["mesh_faces_out"] = float(mesh_faces_out)
        perf["mesh_simplified"] = float(bool(mesh_simplified))
        perf["mesh_weld_faces_removed"] = float(getattr(self, "_last_weld_faces_removed", 0))
        perf["mesh_used_simplified_source"] = float(bool(used_simplified_source))
        perf["mesh_source_segmented_v2_used"] = float(source_mode == "segmented_v2")
        return pack


class GeometryMeshVisMixin:
    """Visualization for source mesh. Works on individual packs (not batches)."""

    @staticmethod
    def _neutralize_mesh_colors(mesh: Optional[o3d.geometry.TriangleMesh]) -> Optional[o3d.geometry.TriangleMesh]:
        if mesh is None:
            return None
        mesh_copy = o3d.geometry.TriangleMesh(mesh)
        if mesh_copy.has_vertices() and len(mesh_copy.vertices) > 0:
            mesh_copy.paint_uniform_color([0.72, 0.72, 0.72])
        return mesh_copy

    def _get_snapshot_mesh(self, pack):
        mesh = (
            pack.get("mesh_original")
            or pack.get("mesh")
            or pack.get("geometry_constraint", {}).get("source_mesh")
        )
        source = pack.get("_mesh_source") if isinstance(pack.get("_mesh_source"), dict) else {}
        if source.get("mode") == "segmented_v2":
            mesh = self._neutralize_mesh_colors(mesh)
        return mesh

    @torch.no_grad()
    def get_mesh_snapshot(self, pack, resolution=512):
        """4-view snapshot of source mesh. Returns (3, H, W) tensor in [0,1]."""
        mesh = self._get_snapshot_mesh(pack)
        from ..utils.render_utils import render_mesh_o3d_snapshot

        return render_mesh_o3d_snapshot(mesh, resolution=resolution)

    @torch.no_grad()
    def get_mesh_video(self, pack, num_frames=120, resolution=512):
        """Rotating-camera video of source mesh. Returns list of (H,W,3) uint8 arrays."""
        mesh = self._get_snapshot_mesh(pack)
        from ..utils.render_utils import render_mesh_o3d_to_video_frames

        return render_mesh_o3d_to_video_frames(mesh, num_frames=num_frames, resolution=resolution)
