import json
import os
import importlib
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn.functional as F

from .geometry_constraint_latent_base import mesh_o3d_from_vertices_faces, voxelize_mesh_surface
from ..metrics import (
    evaluate_avoidance_binary_metrics,
    evaluate_constraint_surface_binary_metrics,
    evaluate_mesh_surface_metrics,
    evaluate_touchable_metrics,
)
from ..metrics.decoder_eval import (
    DEFAULT_MESH_THRESHOLDS,
    add_gain_and_reduction_metrics,
    evaluate_geo_nogeo_effect_metrics,
    evaluate_surface_band_metrics_for_res,
    evaluate_surface_metrics_for_res,
)
from ..modules.sparse.basic import SparseTensor
from ..utils.constraint_targets import build_constraint_eval_targets, build_tag_colored_constraint_mesh, mesh_empty
from ..utils.render_utils import (
    merge_meshes_o3d,
    render_mesh_o3d_snapshot,
    render_snapshot,
)


def _load_decoder_from_spec(
    pretrained_name: str,
    decoder_path: Optional[str],
    decoder_ckpt: Optional[str],
):
    if decoder_path is not None:
        cfg = json.load(open(os.path.join(decoder_path, "config.json"), "r"))
        models = importlib.import_module("trellis.models")
        decoder = getattr(models, cfg["models"]["decoder"]["name"])(**cfg["models"]["decoder"]["args"])
        ckpt_path = os.path.join(decoder_path, "ckpts", f"decoder_{decoder_ckpt}.pt")
        decoder.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
        return decoder
    models = importlib.import_module("trellis.models")
    return models.from_pretrained(pretrained_name)


class SLatMeshEvalMixin:
    def __init__(
        self,
        *args,
        pretrained_slat_mesh_dec: str = "microsoft/TRELLIS-image-large/ckpts/slat_dec_mesh_swin8_B_64l8m256c_fp16",
        slat_mesh_dec_path: Optional[str] = None,
        slat_mesh_dec_ckpt: Optional[str] = None,
        mesh_eval_num_points: int = 4096,
        mesh_eval_threshold: float = 0.02,
        mesh_eval_seed: int = 1234,
        mesh_eval_decode_batch_size: int = 2,
        snapshot_eval_resolutions: Optional[Sequence[int]] = None,
        snapshot_mesh_eval_thresholds: Optional[Sequence[float]] = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.slat_mesh_dec = None
        self.pretrained_slat_mesh_dec = pretrained_slat_mesh_dec
        self.slat_mesh_dec_path = slat_mesh_dec_path
        self.slat_mesh_dec_ckpt = slat_mesh_dec_ckpt
        self.mesh_eval_num_points = int(mesh_eval_num_points)
        self.mesh_eval_threshold = float(mesh_eval_threshold)
        self.mesh_eval_seed = int(mesh_eval_seed)
        self.mesh_eval_decode_batch_size = int(mesh_eval_decode_batch_size)
        self.snapshot_eval_resolutions = tuple(
            int(v) for v in (snapshot_eval_resolutions or (128, 256, 512))
        )
        self.snapshot_mesh_eval_thresholds = tuple(
            float(v) for v in (snapshot_mesh_eval_thresholds or DEFAULT_MESH_THRESHOLDS)
        )

    def _loading_slat_mesh_dec(self):
        if self.slat_mesh_dec is not None:
            return
        self.slat_mesh_dec = _load_decoder_from_spec(
            pretrained_name=self.pretrained_slat_mesh_dec,
            decoder_path=self.slat_mesh_dec_path,
            decoder_ckpt=self.slat_mesh_dec_ckpt,
        ).cuda().eval()

    def _delete_slat_mesh_dec(self):
        del self.slat_mesh_dec
        self.slat_mesh_dec = None

    @torch.no_grad()
    def decode_latent_to_meshes(self, z: SparseTensor, batch_size: Optional[int] = None):
        self._loading_slat_mesh_dec()
        reps = []
        z = self._denormalize_latent(z)
        decode_batch = self.mesh_eval_decode_batch_size if batch_size is None else int(batch_size)
        for i in range(0, z.shape[0], decode_batch):
            reps.extend(self.slat_mesh_dec(z[i : i + decode_batch]))
        self._delete_slat_mesh_dec()
        return reps

    @staticmethod
    def _mesh_extract_result_to_o3d(mesh_result):
        mesh = o3d.geometry.TriangleMesh()
        if mesh_result is None or not bool(getattr(mesh_result, "success", False)):
            return mesh
        vertices = mesh_result.vertices.detach().float().cpu().numpy()
        faces = mesh_result.faces.detach().long().cpu().numpy()
        if vertices.shape[0] == 0 or faces.shape[0] == 0:
            return mesh
        mesh.vertices = o3d.utility.Vector3dVector(vertices)
        mesh.triangles = o3d.utility.Vector3iVector(faces)
        if getattr(mesh_result, "vertex_attrs", None) is not None:
            colors = mesh_result.vertex_attrs.detach().float().cpu().numpy()
            if colors.shape[0] == vertices.shape[0]:
                mesh.vertex_colors = o3d.utility.Vector3dVector(np.clip(colors[:, :3], 0.0, 1.0))
        return mesh

    @staticmethod
    def _paint_mesh(mesh: o3d.geometry.TriangleMesh, color) -> o3d.geometry.TriangleMesh:
        out = o3d.geometry.TriangleMesh(mesh)
        if len(out.vertices) == 0:
            return out
        colors = np.tile(np.asarray(color, dtype=np.float64)[None, :], (len(out.vertices), 1))
        out.vertex_colors = o3d.utility.Vector3dVector(colors)
        return out

    @staticmethod
    def _mesh_to_tensors(
        mesh: o3d.geometry.TriangleMesh,
        device: Optional[torch.device] = None,
    ):
        device = torch.device("cpu") if device is None else device
        vertices_np = np.asarray(mesh.vertices)
        faces_np = np.asarray(mesh.triangles)
        if vertices_np.size == 0:
            vertices_np = np.zeros((0, 3), dtype=np.float32)
        if faces_np.size == 0:
            faces_np = np.zeros((0, 3), dtype=np.int64)
        vertices = torch.tensor(vertices_np, dtype=torch.float32, device=device)
        faces = torch.tensor(faces_np, dtype=torch.long, device=device)
        return vertices, faces

    def _render_mesh_result_snapshot(self, mesh_result, resolution: Optional[int] = None):
        resolution = int(resolution or getattr(self, "snapshot_mesh_resolution", 256))
        if mesh_result is None or not bool(getattr(mesh_result, "success", False)):
            return torch.zeros(3, resolution * 2, resolution * 2)
        rendered = render_snapshot(
            mesh_result,
            resolution=resolution,
            bg_color=(0, 0, 0),
            offset=(-16 / 180 * np.pi, 20 / 180 * np.pi),
            r=10,
            fov=8,
            mesh_channel="normal",
        )
        frames = rendered.get("normal", [])
        image = torch.zeros(3, resolution * 2, resolution * 2)
        for j, frame in enumerate(frames[:4]):
            rr, cc = j // 2, j % 2
            frame_t = torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0
            image[:, rr * resolution : (rr + 1) * resolution, cc * resolution : (cc + 1) * resolution] = frame_t
        return image

    def _render_mesh_overlay_snapshot(
        self,
        pred_mesh: o3d.geometry.TriangleMesh,
        target_mesh: o3d.geometry.TriangleMesh,
        *,
        pred_color=(0.1, 0.5, 1.0),
        target_color=(0.0, 1.0, 0.0),
        resolution: Optional[int] = None,
    ):
        resolution = int(resolution or getattr(self, "snapshot_mesh_resolution", 256))
        meshes = []
        if pred_mesh is not None and len(pred_mesh.vertices) > 0 and len(pred_mesh.triangles) > 0:
            meshes.append(self._paint_mesh(pred_mesh, pred_color))
        if target_mesh is not None and len(target_mesh.vertices) > 0 and len(target_mesh.triangles) > 0:
            meshes.append(self._paint_mesh(target_mesh, target_color))
        if len(meshes) == 0:
            return torch.zeros(3, resolution * 2, resolution * 2)
        return render_mesh_o3d_snapshot(
            merge_meshes_o3d(meshes, preserve_vertex_colors=True),
            resolution=resolution,
            mesh_channel="color",
        )

    def _evaluate_mesh_pair_metrics(
        self,
        pred_mesh: o3d.geometry.TriangleMesh,
        target_mesh: o3d.geometry.TriangleMesh,
        *,
        threshold: float,
        seed: int,
    ) -> Dict[str, float]:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        pred_vertices, pred_faces = self._mesh_to_tensors(pred_mesh, device=device)
        tgt_vertices, tgt_faces = self._mesh_to_tensors(target_mesh, device=device)
        return evaluate_mesh_surface_metrics(
            pred_vertices=pred_vertices,
            pred_faces=pred_faces,
            target_vertices=tgt_vertices,
            target_faces=tgt_faces,
            num_points=self.mesh_eval_num_points,
            threshold=threshold,
            seed=seed,
        )

    @torch.no_grad()
    def visualize_sample(self, x_0: Union[SparseTensor, dict]):
        x_0 = x_0 if isinstance(x_0, SparseTensor) else x_0["x_0"]
        reps = self.decode_latent_to_meshes(x_0.cuda())
        images = [
            self._render_mesh_result_snapshot(rep, resolution=getattr(self, "snapshot_mesh_resolution", 256))
            for rep in reps
        ]
        if len(images) == 0:
            resolution = int(getattr(self, "snapshot_mesh_resolution", 256))
            return torch.zeros(0, 3, resolution * 2, resolution * 2)
        return torch.stack(images, dim=0)

    @torch.no_grad()
    def evaluate_pred_meshes_constraint_following_with_visuals(
        self,
        pred_meshes,
        geometry_constraints,
        gt_meshes,
        vis_resolution: Optional[int] = None,
        collect_visuals: bool = True,
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        vis_resolution = int(vis_resolution or getattr(self, "snapshot_mesh_resolution", 256))
        metrics = []
        pred_visuals = []
        gt_visuals = []
        constraint_geometry_visuals = []
        constraint_signal_visuals = []
        pred_constraint_overlay = []
        pred_gt_overlay = []
        pred_avoidance_overlay = []
        pred_touchable_overlay = []
        avoidance_target_visuals = []
        avoidance_violation_visuals = []
        touchable_target_visuals = []
        touchable_violation_visuals = []

        for idx, (pred_mesh_result, geometry_constraint, gt_mesh) in enumerate(
            zip(pred_meshes, geometry_constraints, gt_meshes)
        ):
            pred_mesh_o3d = self._mesh_extract_result_to_o3d(pred_mesh_result)
            targets = build_constraint_eval_targets(geometry_constraint, resolution=64)
            constraint_mesh = targets["hull_mesh"]
            avoidance_mesh = targets["avoidance_mesh"]
            avoidance_volume = targets["avoidance_volume"].bool()
            touchable_mesh = targets["touchable_mesh"]
            touchable_surface = targets["touchable_surface"].bool()
            touchable_forbidden_volume = targets["touchable_forbidden_volume"].bool()
            if isinstance(gt_mesh, dict):
                gt_mesh_ref = mesh_o3d_from_vertices_faces(
                    gt_mesh["vertices"],
                    gt_mesh["faces"],
                )
            else:
                gt_mesh_ref = gt_mesh if gt_mesh is not None else o3d.geometry.TriangleMesh()

            constraint_stats = self._evaluate_mesh_pair_metrics(
                pred_mesh_o3d,
                constraint_mesh,
                threshold=self.mesh_eval_threshold,
                seed=self.mesh_eval_seed + idx * 17,
            )
            gt_stats = self._evaluate_mesh_pair_metrics(
                pred_mesh_o3d,
                gt_mesh_ref,
                threshold=self.mesh_eval_threshold,
                seed=self.mesh_eval_seed + idx * 17 + 1,
            )
            pred_surface64 = voxelize_mesh_surface(pred_mesh_o3d, resolution=64).bool()
            constraint_surface64 = targets["hull_surface"].bool()
            if mesh_empty(gt_mesh_ref):
                gt_surface64 = torch.zeros_like(pred_surface64, dtype=torch.bool)
            else:
                gt_surface64 = voxelize_mesh_surface(gt_mesh_ref, resolution=64).bool()

            constraint_surface_stats = evaluate_constraint_surface_binary_metrics(
                pred_occupied=pred_surface64.unsqueeze(0),
                target_surface=constraint_surface64.unsqueeze(0),
            )
            gt_surface_stats = evaluate_constraint_surface_binary_metrics(
                pred_occupied=pred_surface64.unsqueeze(0),
                target_surface=gt_surface64.unsqueeze(0),
            )
            avoidance_stats = evaluate_avoidance_binary_metrics(
                pred_occupied=pred_surface64.unsqueeze(0),
                avoidance_volume=avoidance_volume.unsqueeze(0),
            )
            touchable_stats = evaluate_touchable_metrics(
                pred_logits=pred_surface64.unsqueeze(0).float(),
                touchable_surface=touchable_surface.unsqueeze(0),
                touchable_forbidden_volume=touchable_forbidden_volume.unsqueeze(0),
                threshold=0.5,
            )
            metrics.append(
                {
                    "constraint_coverage": constraint_stats["coverage"],
                    "constraint_precision": constraint_stats["precision"],
                    "constraint_fscore": constraint_stats["fscore"],
                    "constraint_chamfer_l1": constraint_stats["chamfer_l1"],
                    "constraint_surface_iou_64": constraint_surface_stats["iou"],
                    "constraint_surface_coverage_64": constraint_surface_stats["coverage"],
                    "constraint_surface_precision_64": constraint_surface_stats["precision"],
                    "constraint_surface_bce_64": constraint_surface_stats["surface_bce"],
                    "gt_fscore": gt_stats["fscore"],
                    "gt_chamfer_l1": gt_stats["chamfer_l1"],
                    "gt_surface_iou_64": gt_surface_stats["iou"],
                    "gt_surface_coverage_64": gt_surface_stats["coverage"],
                    "gt_surface_precision_64": gt_surface_stats["precision"],
                    "gt_surface_bce_64": gt_surface_stats["surface_bce"],
                    "avoidance_violation_rate_64": avoidance_stats["violation_rate"],
                    "touchable_touch_rate_64": touchable_stats["touch_rate"],
                    "touchable_violation_rate_64": touchable_stats["violation_rate"],
                }
            )

            if collect_visuals:
                pred_visuals.append(self._render_mesh_result_snapshot(pred_mesh_result, resolution=vis_resolution))
                gt_visuals.append(render_mesh_o3d_snapshot(gt_mesh_ref, resolution=vis_resolution, mesh_channel="default"))
                constraint_geometry_visuals.append(render_mesh_o3d_snapshot(constraint_mesh, resolution=vis_resolution, mesh_channel="default"))
                constraint_signal_visuals.append(render_mesh_o3d_snapshot(build_tag_colored_constraint_mesh(geometry_constraint), resolution=vis_resolution, mesh_channel="color"))
                pred_constraint_overlay.append(
                    self._render_mesh_overlay_snapshot(
                        pred_mesh_o3d,
                        constraint_mesh,
                        pred_color=(0.1, 0.5, 1.0),
                        target_color=(0.0, 1.0, 0.0),
                        resolution=vis_resolution,
                    )
                )
                pred_gt_overlay.append(
                    self._render_mesh_overlay_snapshot(
                        pred_mesh_o3d,
                        gt_mesh_ref,
                        pred_color=(0.1, 0.5, 1.0),
                        target_color=(1.0, 0.35, 0.0),
                        resolution=vis_resolution,
                    )
                )
                if mesh_empty(avoidance_mesh):
                    pred_avoidance_overlay.append(torch.zeros(3, vis_resolution * 2, vis_resolution * 2))
                else:
                    pred_avoidance_overlay.append(
                        self._render_mesh_overlay_snapshot(
                            pred_mesh_o3d,
                            avoidance_mesh,
                            pred_color=(0.1, 0.5, 1.0),
                            target_color=(1.0, 0.0, 0.0),
                            resolution=vis_resolution,
                        )
                    )
                if mesh_empty(touchable_mesh):
                    pred_touchable_overlay.append(torch.zeros(3, vis_resolution * 2, vis_resolution * 2))
                else:
                    pred_touchable_overlay.append(
                        self._render_mesh_overlay_snapshot(
                            pred_mesh_o3d,
                            touchable_mesh,
                            pred_color=(0.1, 0.5, 1.0),
                            target_color=(1.0, 0.75, 0.0),
                            resolution=vis_resolution,
                        )
                    )
                avoidance_target_visuals.append(
                    self.visualize_avoidance_volume_grid(
                        avoidance_volume,
                        image_size=vis_resolution,
                    )[0]
                )
                touchable_target_visuals.append(
                    self.visualize_touchable_surface_grid(
                        touchable_surface,
                        image_size=vis_resolution,
                    )[0]
                )
                touchable_violation_visuals.append(
                    self.visualize_touchable_violation(
                        pred_surface64,
                        touchable_forbidden_volume,
                        image_size=vis_resolution,
                    )[0]
                )
                avoidance_violation_visuals.append(
                    self.visualize_avoidance_violation(
                        pred_surface64,
                        avoidance_volume,
                        image_size=vis_resolution,
                    )[0]
                )

        reduced = {}
        if len(metrics) > 0:
            for key in metrics[0].keys():
                reduced[key] = float(np.mean([m[key] for m in metrics]))

        visuals = {}
        if len(pred_visuals) > 0:
            visuals["pred_mesh"] = torch.stack(pred_visuals, dim=0)
            visuals["gt_mesh"] = torch.stack(gt_visuals, dim=0)
            visuals["constraint_geometry"] = torch.stack(constraint_geometry_visuals, dim=0)
            visuals["constraint_signal"] = torch.stack(constraint_signal_visuals, dim=0)
            visuals["pred_constraint_overlay_mesh"] = torch.stack(pred_constraint_overlay, dim=0)
            visuals["pred_gt_overlay_mesh"] = torch.stack(pred_gt_overlay, dim=0)
            visuals["pred_avoidance_overlay_mesh"] = torch.stack(pred_avoidance_overlay, dim=0)
            visuals["pred_touchable_overlay_mesh"] = torch.stack(pred_touchable_overlay, dim=0)
            visuals["avoidance_target64"] = torch.stack(avoidance_target_visuals, dim=0)
            visuals["avoidance_violation64"] = torch.stack(avoidance_violation_visuals, dim=0)
            visuals["touchable_target64"] = torch.stack(touchable_target_visuals, dim=0)
            visuals["touchable_violation64"] = torch.stack(touchable_violation_visuals, dim=0)

        return {"metrics": reduced, "visuals": visuals}

    @torch.no_grad()
    def evaluate_mesh_constraint_following_with_visuals(
        self,
        x_latent: SparseTensor,
        geometry_constraints,
        gt_meshes,
        vis_resolution: Optional[int] = None,
        collect_visuals: bool = True,
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        pred_meshes = self.decode_latent_to_meshes(x_latent.cuda())
        return self.evaluate_pred_meshes_constraint_following_with_visuals(
            pred_meshes=pred_meshes,
            geometry_constraints=geometry_constraints,
            gt_meshes=gt_meshes,
            vis_resolution=vis_resolution,
            collect_visuals=collect_visuals,
        )


    @staticmethod
    def _thr_tag(threshold: float) -> str:
        s = f"{float(threshold):.4f}".rstrip("0").rstrip(".")
        return "thr" + s.replace(".", "")

    def _render_surface_overlap_snapshot(
        self,
        pred_surface: torch.Tensor,
        target_surface: torch.Tensor,
        *,
        image_size: int,
    ) -> torch.Tensor:
        pred_surface = pred_surface.bool()
        target_surface = target_surface.bool()
        tp = pred_surface & target_surface
        fn = (~pred_surface) & target_surface
        fp = pred_surface & (~target_surface)
        union = tp | fn | fp
        coords = torch.nonzero(union, as_tuple=False)
        if coords.numel() == 0:
            return torch.zeros(3, image_size, image_size)
        colors = torch.zeros(coords.shape[0], 3, dtype=torch.float32, device=coords.device)
        colors[tp[coords[:, 0], coords[:, 1], coords[:, 2]]] = torch.tensor([0.0, 1.0, 0.0], device=coords.device)
        colors[fn[coords[:, 0], coords[:, 1], coords[:, 2]]] = torch.tensor([1.0, 0.0, 0.0], device=coords.device)
        colors[fp[coords[:, 0], coords[:, 1], coords[:, 2]]] = torch.tensor([0.0, 0.2, 1.0], device=coords.device)
        return self._render_voxel_surface_panel(union, image_size=image_size, voxel_colors=colors)

    def _render_surface_delta_snapshot(
        self,
        geo_surface: torch.Tensor,
        nogeo_surface: torch.Tensor,
        *,
        image_size: int,
    ) -> torch.Tensor:
        geo_surface = geo_surface.bool()
        nogeo_surface = nogeo_surface.bool()
        geo_only = geo_surface & (~nogeo_surface)
        nogeo_only = nogeo_surface & (~geo_surface)
        union = geo_only | nogeo_only
        coords = torch.nonzero(union, as_tuple=False)
        if coords.numel() == 0:
            return torch.zeros(3, image_size, image_size)
        colors = torch.zeros(coords.shape[0], 3, dtype=torch.float32, device=coords.device)
        colors[geo_only[coords[:, 0], coords[:, 1], coords[:, 2]]] = torch.tensor([0.0, 1.0, 1.0], device=coords.device)
        colors[nogeo_only[coords[:, 0], coords[:, 1], coords[:, 2]]] = torch.tensor([1.0, 0.5, 0.0], device=coords.device)
        return self._render_voxel_surface_panel(union, image_size=image_size, voxel_colors=colors)

    def _annotate_decoder_board(
        self,
        image: torch.Tensor,
        lines: List[str],
        *,
        column_labels: Optional[List[str]] = None,
    ) -> torch.Tensor:
        image = image.detach().cpu().clamp(0.0, 1.0)
        np_img = (image.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
        pil = Image.fromarray(np_img)
        column_labels = list(column_labels or [])
        footer_h = 24 * len(lines) + 12 if len(lines) > 0 else 0
        header_h = 34 if len(column_labels) > 0 else 0
        canvas = Image.new('RGB', (pil.width, pil.height + header_h + footer_h), color=(0, 0, 0))
        canvas.paste(pil, (0, header_h))
        draw = ImageDraw.Draw(canvas)

        def _load_font(size: int):
            for font_path in (
                '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
                '/usr/share/fonts/dejavu/DejaVuSans.ttf',
            ):
                try:
                    return ImageFont.truetype(font_path, size=size)
                except Exception:
                    pass
            return ImageFont.load_default()

        header_font = _load_font(18)
        footer_font = _load_font(16)
        grid_cols = max(1, len(column_labels))
        cell_w = pil.width / float(grid_cols)

        def _draw_centered(text: str, cx: float, cy: float, font, fill=(255, 255, 255)) -> None:
            bbox = draw.textbbox((0, 0), text, font=font)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            draw.text((cx - tw / 2.0, cy - th / 2.0), text, fill=fill, font=font)

        for idx, label in enumerate(column_labels[:grid_cols]):
            _draw_centered(label, (idx + 0.5) * cell_w, header_h / 2.0, header_font)
            if idx > 0:
                x = int(round(idx * cell_w))
                draw.line([(x, 0), (x, canvas.height)], fill=(50, 50, 50), width=1)

        y = header_h + pil.height + 4
        for line in lines:
            draw.text((8, y), line, fill=(255, 255, 255), font=footer_font)
            y += 24
        out = torch.from_numpy(np.asarray(canvas)).permute(2, 0, 1).float() / 255.0
        return out

    def _build_decoder_comparison_board(
        self,
        *,
        gt_mesh_img: torch.Tensor,
        constraint_geometry_img: torch.Tensor,
        constraint_signal_img: torch.Tensor,
        geo_mesh_img: torch.Tensor,
        nogeo_mesh_img: torch.Tensor,
        delta_img: torch.Tensor,
        geo_constraint_overlay: torch.Tensor,
        nogeo_constraint_overlay: torch.Tensor,
        geo_gt_overlay: torch.Tensor,
        nogeo_gt_overlay: torch.Tensor,
        geo_error_img: torch.Tensor,
        nogeo_error_img: torch.Tensor,
        footer_lines: List[str],
    ) -> torch.Tensor:
        target_h, target_w = geo_mesh_img.shape[-2:]

        def _match_size(img: torch.Tensor) -> torch.Tensor:
            if img.shape[-2:] == (target_h, target_w):
                return img
            return F.interpolate(img.unsqueeze(0), size=(target_h, target_w), mode='bilinear', align_corners=False).squeeze(0)

        panels = [
            _match_size(gt_mesh_img),
            _match_size(constraint_geometry_img),
            _match_size(constraint_signal_img),
            _match_size(geo_mesh_img),
            _match_size(nogeo_mesh_img),
            _match_size(delta_img),
            _match_size(geo_constraint_overlay),
            _match_size(nogeo_constraint_overlay),
            _match_size(geo_gt_overlay),
            _match_size(nogeo_gt_overlay),
            _match_size(geo_error_img),
            _match_size(nogeo_error_img),
        ]
        board = torch.cat(panels, dim=-1)
        return self._annotate_decoder_board(
            board,
            footer_lines,
            column_labels=[
                'GT',
                'Constraint',
                'Signal',
                'Geo',
                'No-Geo',
                'Delta',
                'Geo/Constraint',
                'NoGeo/Constraint',
                'Geo/GT',
                'NoGeo/GT',
                'Err Geo',
                'Err NoGeo',
            ],
        )

    @torch.no_grad()
    def evaluate_geo_nogeo_pred_meshes_with_visuals(
        self,
        pred_meshes_geo,
        pred_meshes_nogeo,
        geometry_constraints,
        gt_meshes,
        vis_resolution: Optional[int] = None,
        extra_eval_resolutions: Optional[Sequence[int]] = None,
        mesh_thresholds: Optional[Sequence[float]] = None,
        collect_visuals: bool = True,
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        vis_resolution = int(vis_resolution or getattr(self, 'snapshot_mesh_resolution', 256))
        extra_eval_resolutions = tuple(sorted(set(int(r) for r in (extra_eval_resolutions or (128, 256)))))
        mesh_thresholds = tuple(float(t) for t in (mesh_thresholds or DEFAULT_MESH_THRESHOLDS))

        geo_metric_rows = []
        nogeo_metric_rows = []
        effect_metric_rows = []
        geo_visual_rows: Dict[str, List[torch.Tensor]] = {}
        nogeo_visual_rows: Dict[str, List[torch.Tensor]] = {}
        effect_visual_rows: Dict[str, List[torch.Tensor]] = {}

        for idx, (geo_mesh_result, nogeo_mesh_result, geometry_constraint, gt_mesh) in enumerate(
            zip(pred_meshes_geo, pred_meshes_nogeo, geometry_constraints, gt_meshes)
        ):
            geo_eval = self.evaluate_pred_meshes_constraint_following_with_visuals(
                pred_meshes=[geo_mesh_result],
                geometry_constraints=[geometry_constraint],
                gt_meshes=[gt_mesh],
                vis_resolution=vis_resolution,
                collect_visuals=collect_visuals,
            )
            nogeo_eval = self.evaluate_pred_meshes_constraint_following_with_visuals(
                pred_meshes=[nogeo_mesh_result],
                geometry_constraints=[geometry_constraint],
                gt_meshes=[gt_mesh],
                vis_resolution=vis_resolution,
                collect_visuals=collect_visuals,
            )

            geo_metrics = dict(geo_eval['metrics'])
            nogeo_metrics = dict(nogeo_eval['metrics'])
            geo_visuals = {k: v[0] for k, v in geo_eval['visuals'].items()} if collect_visuals else {}
            nogeo_visuals = {k: v[0] for k, v in nogeo_eval['visuals'].items()} if collect_visuals else {}

            if isinstance(gt_mesh, dict):
                gt_mesh_ref = mesh_o3d_from_vertices_faces(gt_mesh['vertices'], gt_mesh['faces'])
            else:
                gt_mesh_ref = gt_mesh if gt_mesh is not None else o3d.geometry.TriangleMesh()
            geo_mesh_o3d = self._mesh_extract_result_to_o3d(geo_mesh_result)
            nogeo_mesh_o3d = self._mesh_extract_result_to_o3d(nogeo_mesh_result)

            for thr in mesh_thresholds:
                tag = self._thr_tag(thr)
                geo_constraint_stats = self._evaluate_mesh_pair_metrics(
                    geo_mesh_o3d,
                    build_constraint_eval_targets(geometry_constraint, resolution=64)['hull_mesh'],
                    threshold=thr,
                    seed=self.mesh_eval_seed + idx * 17,
                )
                nogeo_constraint_stats = self._evaluate_mesh_pair_metrics(
                    nogeo_mesh_o3d,
                    build_constraint_eval_targets(geometry_constraint, resolution=64)['hull_mesh'],
                    threshold=thr,
                    seed=self.mesh_eval_seed + idx * 17,
                )
                geo_gt_stats = self._evaluate_mesh_pair_metrics(
                    geo_mesh_o3d,
                    gt_mesh_ref,
                    threshold=thr,
                    seed=self.mesh_eval_seed + idx * 17 + 1,
                )
                nogeo_gt_stats = self._evaluate_mesh_pair_metrics(
                    nogeo_mesh_o3d,
                    gt_mesh_ref,
                    threshold=thr,
                    seed=self.mesh_eval_seed + idx * 17 + 1,
                )
                for metric_name in ('coverage', 'precision', 'fscore', 'chamfer_l1', 'chamfer_l2'):
                    geo_metrics[f'constraint_{metric_name}_{tag}'] = geo_constraint_stats[metric_name]
                    nogeo_metrics[f'constraint_{metric_name}_{tag}'] = nogeo_constraint_stats[metric_name]
                    geo_metrics[f'gt_{metric_name}_{tag}'] = geo_gt_stats[metric_name]
                    nogeo_metrics[f'gt_{metric_name}_{tag}'] = nogeo_gt_stats[metric_name]

            geo_surfaces = {}
            nogeo_surfaces = {}
            for res in extra_eval_resolutions:
                targets_r = build_constraint_eval_targets(geometry_constraint, resolution=int(res))
                constraint_surface_r = targets_r['hull_surface'].bool()
                if mesh_empty(gt_mesh_ref):
                    gt_surface_r = torch.zeros_like(constraint_surface_r, dtype=torch.bool)
                else:
                    gt_surface_r = voxelize_mesh_surface(gt_mesh_ref, resolution=int(res)).bool()
                geo_surface_r = voxelize_mesh_surface(geo_mesh_o3d, resolution=int(res)).bool()
                nogeo_surface_r = voxelize_mesh_surface(nogeo_mesh_o3d, resolution=int(res)).bool()
                geo_surfaces[int(res)] = {'pred': geo_surface_r, 'constraint': constraint_surface_r, 'gt': gt_surface_r}
                nogeo_surfaces[int(res)] = {'pred': nogeo_surface_r, 'constraint': constraint_surface_r, 'gt': gt_surface_r}
                geo_metrics.update(evaluate_surface_metrics_for_res(geo_surface_r, constraint_surface_r, res=int(res), prefix='constraint'))
                geo_metrics.update(evaluate_surface_band_metrics_for_res(geo_surface_r, constraint_surface_r, res=int(res), prefix='constraint'))
                geo_metrics.update(evaluate_surface_metrics_for_res(geo_surface_r, gt_surface_r, res=int(res), prefix='gt'))
                geo_metrics.update(evaluate_surface_band_metrics_for_res(geo_surface_r, gt_surface_r, res=int(res), prefix='gt'))
                nogeo_metrics.update(evaluate_surface_metrics_for_res(nogeo_surface_r, constraint_surface_r, res=int(res), prefix='constraint'))
                nogeo_metrics.update(evaluate_surface_band_metrics_for_res(nogeo_surface_r, constraint_surface_r, res=int(res), prefix='constraint'))
                nogeo_metrics.update(evaluate_surface_metrics_for_res(nogeo_surface_r, gt_surface_r, res=int(res), prefix='gt'))
                nogeo_metrics.update(evaluate_surface_band_metrics_for_res(nogeo_surface_r, gt_surface_r, res=int(res), prefix='gt'))

            effect_metrics = {}
            for res in extra_eval_resolutions:
                effect_metrics.update(
                    evaluate_geo_nogeo_effect_metrics(
                        geo_surfaces[int(res)]['pred'],
                        nogeo_surfaces[int(res)]['pred'],
                        res=int(res),
                        target_surface=geo_surfaces[int(res)]['constraint'],
                    )
                )

            merged = {f'mesh_geo_{k}': float(v) for k, v in geo_metrics.items()}
            merged.update({f'mesh_nogeo_{k}': float(v) for k, v in nogeo_metrics.items()})
            merged = add_gain_and_reduction_metrics(merged, geo_prefix='mesh_geo_', nogeo_prefix='mesh_nogeo_')
            for k, v in merged.items():
                if k.startswith('mesh_gain'):
                    effect_metrics[k] = v

            geo_metric_rows.append(geo_metrics)
            nogeo_metric_rows.append(nogeo_metrics)
            effect_metric_rows.append(effect_metrics)
            if collect_visuals:
                focus_res = max(geo_surfaces.keys())
                geo_error = self._render_surface_overlap_snapshot(
                    geo_surfaces[focus_res]['pred'], geo_surfaces[focus_res]['constraint'], image_size=vis_resolution
                )
                nogeo_error = self._render_surface_overlap_snapshot(
                    nogeo_surfaces[focus_res]['pred'], nogeo_surfaces[focus_res]['constraint'], image_size=vis_resolution
                )
                delta_img = self._render_surface_delta_snapshot(
                    geo_surfaces[focus_res]['pred'], nogeo_surfaces[focus_res]['pred'], image_size=vis_resolution
                )
                thr001 = self._thr_tag(0.01)
                footer_lines = [
                    f"Δ constraint_fscore@0.01: {merged.get(f'mesh_gain_constraint_fscore_{thr001}', 0.0):+.4f}",
                    f"Δ gt_fscore@0.01: {merged.get(f'mesh_gain_gt_fscore_{thr001}', 0.0):+.4f}",
                    f"Δ band1_iou_{focus_res}: {merged.get(f'mesh_gain_constraint_band1_iou_{focus_res}', 0.0):+.4f}",
                    f"geo↔nogeo boundary_change_{focus_res}: {effect_metrics.get(f'geo_nogeo_boundary_change_rate_{focus_res}', 0.0):.4f}",
                    f"geo↔nogeo surface_iou_{focus_res}: {effect_metrics.get(f'geo_nogeo_surface_iou_{focus_res}', 0.0):.4f}",
                ]
                if 512 in geo_surfaces:
                    footer_lines.append(
                        f"Δ band1_iou_512: {merged.get('mesh_gain_constraint_band1_iou_512', 0.0):+.4f}"
                    )
                board = self._build_decoder_comparison_board(
                    geo_mesh_img=geo_visuals['pred_mesh'],
                    nogeo_mesh_img=nogeo_visuals['pred_mesh'],
                    delta_img=delta_img,
                    gt_mesh_img=geo_visuals['gt_mesh'],
                    constraint_geometry_img=geo_visuals['constraint_geometry'],
                    constraint_signal_img=geo_visuals['constraint_signal'],
                    geo_constraint_overlay=geo_visuals['pred_constraint_overlay_mesh'],
                    nogeo_constraint_overlay=nogeo_visuals['pred_constraint_overlay_mesh'],
                    geo_gt_overlay=geo_visuals['pred_gt_overlay_mesh'],
                    nogeo_gt_overlay=nogeo_visuals['pred_gt_overlay_mesh'],
                    geo_error_img=geo_error,
                    nogeo_error_img=nogeo_error,
                    footer_lines=footer_lines,
                )
                for key, value in geo_visuals.items():
                    geo_visual_rows.setdefault(key, []).append(value)
                for key, value in nogeo_visuals.items():
                    nogeo_visual_rows.setdefault(key, []).append(value)
                effect_visual_rows.setdefault(f'decoder_compare_board_{focus_res}', []).append(board)
                effect_visual_rows.setdefault(f'geo_nogeo_surface_delta_{focus_res}', []).append(delta_img)
                effect_visual_rows.setdefault(f'constraint_error_geo_{focus_res}', []).append(geo_error)
                effect_visual_rows.setdefault(f'constraint_error_nogeo_{focus_res}', []).append(nogeo_error)

                if 512 in geo_surfaces:
                    error512_geo = self._render_surface_overlap_snapshot(
                        geo_surfaces[512]['pred'], geo_surfaces[512]['constraint'], image_size=vis_resolution
                    )
                    error512_nogeo = self._render_surface_overlap_snapshot(
                        nogeo_surfaces[512]['pred'], nogeo_surfaces[512]['constraint'], image_size=vis_resolution
                    )
                    effect_visual_rows.setdefault('constraint_error_geo_512', []).append(error512_geo)
                    effect_visual_rows.setdefault('constraint_error_nogeo_512', []).append(error512_nogeo)

        def _reduce(rows):
            if not rows:
                return {}
            keys = rows[0].keys()
            return {k: float(np.mean([r[k] for r in rows])) for k in keys}

        def _stack(rows):
            return {k: torch.stack(v, dim=0) for k, v in rows.items() if len(v) > 0}

        return {
            'geo_metrics': _reduce(geo_metric_rows),
            'nogeo_metrics': _reduce(nogeo_metric_rows),
            'effect_metrics': _reduce(effect_metric_rows),
            'geo_visuals': _stack(geo_visual_rows),
            'nogeo_visuals': _stack(nogeo_visual_rows),
            'effect_visuals': _stack(effect_visual_rows),
        }
