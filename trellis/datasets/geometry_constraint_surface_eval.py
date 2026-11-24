"""Constraint-surface evaluation and voxel-visualization mixin."""

from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ..metrics import (
    evaluate_avoidance_volume_metrics,
    evaluate_constraint_surface_metrics,
    evaluate_touchable_metrics,
)


class GeometryConstraintSurfaceEvalMixin:
    """Evaluate and visualize 64^3 constraint adherence."""

    @staticmethod
    def _constant_voxel_colors(
        occ: torch.Tensor,
        color: Sequence[float],
    ) -> Optional[torch.Tensor]:
        coords = torch.nonzero(occ, as_tuple=False)
        if coords.numel() == 0:
            return None
        color_t = torch.tensor(color, dtype=torch.float32, device=occ.device)
        return color_t.view(1, 3).repeat(coords.shape[0], 1)

    @staticmethod
    def _make_voxel_representation(
        occ: torch.Tensor,
        render_device: torch.device,
        voxel_colors: Optional[torch.Tensor] = None,
    ):
        """Build a Trellis Octree voxel representation from occupancy."""
        occ = occ.to(device=render_device, dtype=torch.bool)
        res = int(occ.shape[-1])
        coords = torch.nonzero(occ, as_tuple=False)
        if coords.numel() == 0:
            return None, None

        from ..representations.octree import DfsOctree as Octree

        representation = Octree(
            depth=10,
            aabb=[-0.5, -0.5, -0.5, 1, 1, 1],
            device="cuda",
            primitive="voxel",
            sh_degree=0,
            primitive_config={"solid": True},
        )
        position = coords.float() / float(res)
        representation.position = position
        representation.depth = torch.full(
            (position.shape[0], 1),
            int(np.log2(res)),
            dtype=torch.uint8,
            device=render_device,
        )

        colors = voxel_colors.to(device=position.device, dtype=torch.float32) if voxel_colors is not None else position
        return representation, colors

    def _render_voxel_surface_panel(
        self,
        occ: torch.Tensor,
        image_size: int = 256,
        voxel_colors: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Render occupancy voxels with Trellis Octree renderer in a 4-view panel."""
        if occ.ndim != 3:
            raise ValueError(f"Expected occupancy [R,R,R], got {tuple(occ.shape)}")

        out_device = occ.device
        render_on_cuda = torch.cuda.is_available()
        render_device = torch.device("cuda" if render_on_cuda else occ.device)

        occ = occ.to(device=render_device, dtype=torch.bool)
        res = int(occ.shape[-1])
        tile_res = max(32, image_size // 2)

        coords = torch.nonzero(occ, as_tuple=False)
        if coords.numel() == 0:
            return torch.zeros(3, image_size, image_size, device=out_device)

        if not render_on_cuda:
            # CPU fallback: orthographic occupancy projections.
            xy = occ.float().amax(dim=2)
            xz = occ.float().amax(dim=1)
            yz = occ.float().amax(dim=0).transpose(0, 1)
            panel = torch.zeros(3, res * 2, res * 2, device=out_device)
            panel[:, :res, :res] = xy.unsqueeze(0).repeat(3, 1, 1).to(out_device)
            panel[:, :res, res:] = xz.unsqueeze(0).repeat(3, 1, 1).to(out_device)
            panel[:, res:, :res] = yz.unsqueeze(0).repeat(3, 1, 1).to(out_device)
            if panel.shape[-1] != image_size or panel.shape[-2] != image_size:
                panel = F.interpolate(panel.unsqueeze(0), size=(image_size, image_size), mode="nearest").squeeze(0)
            return panel.clamp(0.0, 1.0)

        representation, colors = self._make_voxel_representation(occ, render_device=render_device, voxel_colors=voxel_colors)
        if representation is None:
            return torch.zeros(3, image_size, image_size, device=out_device)

        from ..utils.render_utils import render_snapshot

        rendered = render_snapshot(
            representation,
            resolution=tile_res,
            bg_color=(0, 0, 0),
            offset=(-16 / 180 * np.pi, 20 / 180 * np.pi),
            r=10,
            fov=8,
            near=1,
            far=100,
            colors_overwrite=colors,
            verbose=False,
        )

        image = torch.zeros(3, tile_res * 2, tile_res * 2, device=out_device)
        frames = rendered.get("color", [])
        for j, frame in enumerate(frames[:4]):
            rr, cc = j // 2, j % 2
            frame_t = torch.from_numpy(frame).permute(2, 0, 1).float().to(out_device) / 255.0
            image[:, rr * tile_res:(rr + 1) * tile_res, cc * tile_res:(cc + 1) * tile_res] = frame_t

        if image.shape[-1] != image_size or image.shape[-2] != image_size:
            image = F.interpolate(
                image.unsqueeze(0),
                size=(image_size, image_size),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
        return image.clamp(0.0, 1.0)

    def _render_voxel_surface_video(
        self,
        occ: torch.Tensor,
        num_frames: int = 120,
        resolution: int = 256,
        voxel_colors: Optional[torch.Tensor] = None,
    ) -> List[np.ndarray]:
        """Render occupancy voxels with Trellis Octree renderer as a rotating video."""
        if occ.ndim != 3:
            raise ValueError(f"Expected occupancy [R,R,R], got {tuple(occ.shape)}")

        render_on_cuda = torch.cuda.is_available()
        render_device = torch.device("cuda" if render_on_cuda else occ.device)

        if not render_on_cuda:
            # CPU fallback: repeat 4-view panel as static frames.
            panel = self._render_voxel_surface_panel(occ=occ, image_size=resolution)
            frame = (panel.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
            return [frame for _ in range(int(num_frames))]

        representation, colors = self._make_voxel_representation(occ, render_device=render_device, voxel_colors=voxel_colors)
        if representation is None:
            empty = np.zeros((int(resolution), int(resolution), 3), dtype=np.uint8)
            return [empty for _ in range(int(num_frames))]

        from ..utils.render_utils import render_video

        rendered = render_video(
            representation,
            resolution=int(resolution),
            bg_color=(0, 0, 0),
            num_frames=int(num_frames),
            r=10,
            fov=8,
            near=1,
            far=100,
            colors_overwrite=colors,
            verbose=False,
        )
        return [np.clip(frame, 0, 255).astype(np.uint8) for frame in rendered.get("color", [])]

    @torch.no_grad()
    def visualize_constraint_surface_video(
        self,
        surface: torch.Tensor,
        num_frames: int = 120,
        resolution: int = 256,
    ):
        """Render dense occupancy as rotating voxel video.

        Returns list[np.ndarray] for single input [R,R,R] or list[list[np.ndarray]] for batch [B,R,R,R].
        """
        if surface.ndim == 3:
            return self._render_voxel_surface_video(surface.bool(), num_frames=num_frames, resolution=resolution)
        if surface.ndim != 4:
            raise ValueError(f"Expected [R,R,R] or [B,R,R,R], got {tuple(surface.shape)}")
        return [
            self._render_voxel_surface_video(surface[i].bool(), num_frames=num_frames, resolution=resolution)
            for i in range(surface.shape[0])
        ]

    @torch.no_grad()
    def visualize_constraint_surface_overlap_video(
        self,
        pred_surface: torch.Tensor,
        target_surface: torch.Tensor,
        num_frames: int = 120,
        resolution: int = 256,
    ):
        """Render overlap video with TP=green, FN=red, FP=blue."""
        if pred_surface.ndim == 3:
            pred_surface = pred_surface.unsqueeze(0)
        if target_surface.ndim == 3:
            target_surface = target_surface.unsqueeze(0)
        if pred_surface.ndim != 4 or target_surface.ndim != 4:
            raise ValueError(
                f"Expected [B,R,R,R] inputs, got pred={tuple(pred_surface.shape)} target={tuple(target_surface.shape)}"
            )

        pred_surface = pred_surface.bool()
        target_surface = target_surface.bool()

        videos = []
        for i in range(pred_surface.shape[0]):
            pred = pred_surface[i]
            target = target_surface[i]
            tp = pred & target
            fn = (~pred) & target
            fp = pred & (~target)
            union = tp | fn | fp

            coords = torch.nonzero(union, as_tuple=False)
            if coords.numel() == 0:
                empty = np.zeros((int(resolution), int(resolution), 3), dtype=np.uint8)
                videos.append([empty for _ in range(int(num_frames))])
                continue

            tp_v = tp[coords[:, 0], coords[:, 1], coords[:, 2]]
            fn_v = fn[coords[:, 0], coords[:, 1], coords[:, 2]]
            fp_v = fp[coords[:, 0], coords[:, 1], coords[:, 2]]

            colors = torch.zeros(coords.shape[0], 3, dtype=torch.float32, device=pred_surface.device)
            colors[tp_v] = torch.tensor([0.0, 1.0, 0.0], device=pred_surface.device)
            colors[fn_v] = torch.tensor([1.0, 0.0, 0.0], device=pred_surface.device)
            colors[fp_v] = torch.tensor([0.0, 0.2, 1.0], device=pred_surface.device)

            occ = torch.zeros_like(union, dtype=torch.bool)
            occ[coords[:, 0], coords[:, 1], coords[:, 2]] = True
            videos.append(
                self._render_voxel_surface_video(
                    occ,
                    num_frames=num_frames,
                    resolution=resolution,
                    voxel_colors=colors,
                )
            )

        if len(videos) == 1:
            return videos[0]
        return videos

    @torch.no_grad()
    def visualize_constraint_surface_grid(
        self,
        surface: torch.Tensor,
        image_size: int = 256,
    ) -> torch.Tensor:
        """Render dense occupancy with Trellis voxel renderer (4 aligned views)."""
        if surface.ndim == 3:
            surface = surface.unsqueeze(0)

        images = [self._render_voxel_surface_panel(surface[i].bool(), image_size=image_size) for i in range(surface.shape[0])]
        return torch.stack(images, dim=0)

    @torch.no_grad()
    def visualize_constraint_surface_overlap(
        self,
        pred_surface: torch.Tensor,
        target_surface: torch.Tensor,
        image_size: int = 256,
    ) -> torch.Tensor:
        """Render overlap: TP=green, FN=red, FP=blue."""
        if pred_surface.ndim == 3:
            pred_surface = pred_surface.unsqueeze(0)
        if target_surface.ndim == 3:
            target_surface = target_surface.unsqueeze(0)

        pred_surface = pred_surface.bool()
        target_surface = target_surface.bool()

        images = []
        for i in range(pred_surface.shape[0]):
            pred = pred_surface[i]
            target = target_surface[i]
            tp = pred & target
            fn = (~pred) & target
            fp = pred & (~target)
            union = tp | fn | fp

            coords = torch.nonzero(union, as_tuple=False)
            if coords.numel() == 0:
                images.append(torch.zeros(3, image_size, image_size, device=pred_surface.device))
                continue

            tp_v = tp[coords[:, 0], coords[:, 1], coords[:, 2]]
            fn_v = fn[coords[:, 0], coords[:, 1], coords[:, 2]]
            fp_v = fp[coords[:, 0], coords[:, 1], coords[:, 2]]

            colors = torch.zeros(coords.shape[0], 3, dtype=torch.float32, device=pred_surface.device)
            colors[tp_v] = torch.tensor([0.0, 1.0, 0.0], device=pred_surface.device)
            colors[fn_v] = torch.tensor([1.0, 0.0, 0.0], device=pred_surface.device)
            colors[fp_v] = torch.tensor([0.0, 0.2, 1.0], device=pred_surface.device)

            occ = torch.zeros_like(union, dtype=torch.bool)
            occ[coords[:, 0], coords[:, 1], coords[:, 2]] = True
            images.append(self._render_voxel_surface_panel(occ, image_size=image_size, voxel_colors=colors))

        return torch.stack(images, dim=0)

    @torch.no_grad()
    def visualize_avoidance_volume_grid(
        self,
        avoidance_volume: torch.Tensor,
        image_size: int = 256,
    ) -> torch.Tensor:
        if avoidance_volume.ndim == 3:
            avoidance_volume = avoidance_volume.unsqueeze(0)

        images = []
        for i in range(avoidance_volume.shape[0]):
            occ = avoidance_volume[i].bool()
            colors = self._constant_voxel_colors(occ, color=(1.0, 0.0, 0.0))
            images.append(self._render_voxel_surface_panel(occ, image_size=image_size, voxel_colors=colors))
        return torch.stack(images, dim=0)

    @torch.no_grad()
    def visualize_avoidance_violation(
        self,
        pred_surface: torch.Tensor,
        avoidance_volume: torch.Tensor,
        image_size: int = 256,
    ) -> torch.Tensor:
        if pred_surface.ndim == 3:
            pred_surface = pred_surface.unsqueeze(0)
        if avoidance_volume.ndim == 3:
            avoidance_volume = avoidance_volume.unsqueeze(0)

        pred_surface = pred_surface.bool()
        avoidance_volume = avoidance_volume.bool()

        images = []
        for i in range(pred_surface.shape[0]):
            pred = pred_surface[i]
            avoid = avoidance_volume[i]
            coords = torch.nonzero(avoid, as_tuple=False)
            if coords.numel() == 0:
                images.append(torch.zeros(3, image_size, image_size, device=pred_surface.device))
                continue

            violation = pred[coords[:, 0], coords[:, 1], coords[:, 2]]
            colors = torch.full((coords.shape[0], 3), 0.0, dtype=torch.float32, device=pred_surface.device)
            colors[:] = torch.tensor([0.35, 0.0, 0.0], device=pred_surface.device)
            colors[violation] = torch.tensor([1.0, 0.0, 0.0], device=pred_surface.device)
            images.append(
                self._render_voxel_surface_panel(
                    avoid,
                    image_size=image_size,
                    voxel_colors=colors,
                )
            )
        return torch.stack(images, dim=0)

    @torch.no_grad()
    def visualize_touchable_surface_grid(
        self,
        touchable_surface: torch.Tensor,
        image_size: int = 256,
    ) -> torch.Tensor:
        if touchable_surface.ndim == 3:
            touchable_surface = touchable_surface.unsqueeze(0)

        images = []
        for i in range(touchable_surface.shape[0]):
            occ = touchable_surface[i].bool()
            colors = self._constant_voxel_colors(occ, color=(1.0, 0.75, 0.0))
            images.append(self._render_voxel_surface_panel(occ, image_size=image_size, voxel_colors=colors))
        return torch.stack(images, dim=0)

    @torch.no_grad()
    def visualize_touchable_violation(
        self,
        pred_surface: torch.Tensor,
        touchable_forbidden_volume: torch.Tensor,
        image_size: int = 256,
    ) -> torch.Tensor:
        if pred_surface.ndim == 3:
            pred_surface = pred_surface.unsqueeze(0)
        if touchable_forbidden_volume.ndim == 3:
            touchable_forbidden_volume = touchable_forbidden_volume.unsqueeze(0)

        pred_surface = pred_surface.bool()
        touchable_forbidden_volume = touchable_forbidden_volume.bool()

        images = []
        for i in range(pred_surface.shape[0]):
            pred = pred_surface[i]
            forbidden = touchable_forbidden_volume[i]
            coords = torch.nonzero(forbidden, as_tuple=False)
            if coords.numel() == 0:
                images.append(torch.zeros(3, image_size, image_size, device=pred_surface.device))
                continue

            violation = pred[coords[:, 0], coords[:, 1], coords[:, 2]]
            colors = torch.full((coords.shape[0], 3), 0.0, dtype=torch.float32, device=pred_surface.device)
            colors[:] = torch.tensor([0.45, 0.26, 0.0], device=pred_surface.device)
            colors[violation] = torch.tensor([1.0, 0.75, 0.0], device=pred_surface.device)
            images.append(
                self._render_voxel_surface_panel(
                    forbidden,
                    image_size=image_size,
                    voxel_colors=colors,
                )
            )
        return torch.stack(images, dim=0)

    @staticmethod
    def _match_surface_resolution(surface: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        if surface.shape[-3:] == reference.shape[-3:]:
            return surface
        return F.interpolate(
            surface.float().unsqueeze(1),
            size=reference.shape[-3:],
            mode="nearest",
        ).squeeze(1) > 0.5

    @torch.no_grad()
    def evaluate_constraint_following(
        self,
        x_latent: torch.Tensor,
        constraint_surface: torch.Tensor,
        occ_threshold: float = 0.0,
        gt_surface: Optional[torch.Tensor] = None,
        avoidance_volume: Optional[torch.Tensor] = None,
        touchable_surface: Optional[torch.Tensor] = None,
        touchable_forbidden_volume: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        if constraint_surface is None:
            return {}

        decoded = self.decode_latent(x_latent, batch_size=4)
        pred_logits = decoded[:, 0]
        target_surface = constraint_surface.to(pred_logits.device).bool()
        target_surface = self._match_surface_resolution(target_surface, pred_logits)

        metrics = evaluate_constraint_surface_metrics(
            pred_logits=pred_logits,
            target_surface=target_surface,
            threshold=occ_threshold,
        )
        if gt_surface is not None:
            gt_target = self._match_surface_resolution(gt_surface.to(pred_logits.device).bool(), pred_logits)
            metrics.update({
                f"gt_surface_{k}": v
                for k, v in evaluate_constraint_surface_metrics(
                    pred_logits=pred_logits,
                    target_surface=gt_target,
                    threshold=occ_threshold,
                ).items()
            })
        if avoidance_volume is not None:
            metrics.update({
                f"avoidance_{k}": v
                for k, v in evaluate_avoidance_volume_metrics(
                    pred_logits=pred_logits,
                    avoidance_volume=avoidance_volume.to(pred_logits.device).bool(),
                    threshold=occ_threshold,
                ).items()
            })
        if touchable_surface is not None and touchable_forbidden_volume is not None:
            touch_surface = self._match_surface_resolution(touchable_surface.to(pred_logits.device).bool(), pred_logits)
            touch_forbidden = self._match_surface_resolution(touchable_forbidden_volume.to(pred_logits.device).bool(), pred_logits)
            metrics.update({
                f"touchable_{k}": v
                for k, v in evaluate_touchable_metrics(
                    pred_logits=pred_logits,
                    touchable_surface=touch_surface,
                    touchable_forbidden_volume=touch_forbidden,
                    threshold=occ_threshold,
                ).items()
            })
        return metrics

    @torch.no_grad()
    def evaluate_constraint_following_with_visuals(
        self,
        x_latent: torch.Tensor,
        constraint_surface: torch.Tensor,
        occ_threshold: float = 0.0,
        vis_resolution: int = 256,
        gt_surface: Optional[torch.Tensor] = None,
        avoidance_volume: Optional[torch.Tensor] = None,
        touchable_surface: Optional[torch.Tensor] = None,
        touchable_forbidden_volume: Optional[torch.Tensor] = None,
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        if constraint_surface is None:
            return {"metrics": {}, "visuals": {}}

        decoded = self.decode_latent(x_latent, batch_size=4)
        pred_logits = decoded[:, 0]
        target_surface = constraint_surface.to(pred_logits.device).bool()
        target_surface = self._match_surface_resolution(target_surface, pred_logits)

        pred_surface = pred_logits > occ_threshold
        metrics = evaluate_constraint_surface_metrics(
            pred_logits=pred_logits,
            target_surface=target_surface,
            threshold=occ_threshold,
        )
        if gt_surface is not None:
            gt_target = self._match_surface_resolution(gt_surface.to(pred_logits.device).bool(), pred_logits)
            metrics.update({
                f"gt_surface_{k}": v
                for k, v in evaluate_constraint_surface_metrics(
                    pred_logits=pred_logits,
                    target_surface=gt_target,
                    threshold=occ_threshold,
                ).items()
            })
        if avoidance_volume is not None:
            metrics.update({
                f"avoidance_{k}": v
                for k, v in evaluate_avoidance_volume_metrics(
                    pred_logits=pred_logits,
                    avoidance_volume=avoidance_volume.to(pred_logits.device).bool(),
                    threshold=occ_threshold,
                ).items()
            })
        if touchable_surface is not None and touchable_forbidden_volume is not None:
            touch_surface = self._match_surface_resolution(touchable_surface.to(pred_logits.device).bool(), pred_logits)
            touch_forbidden = self._match_surface_resolution(touchable_forbidden_volume.to(pred_logits.device).bool(), pred_logits)
            metrics.update({
                f"touchable_{k}": v
                for k, v in evaluate_touchable_metrics(
                    pred_logits=pred_logits,
                    touchable_surface=touch_surface,
                    touchable_forbidden_volume=touch_forbidden,
                    threshold=occ_threshold,
                ).items()
            })
        visuals = {
            "constraint_surface_target64": self.visualize_constraint_surface_grid(
                target_surface,
                image_size=vis_resolution,
            ),
            "constraint_surface_pred64": self.visualize_constraint_surface_grid(
                pred_surface,
                image_size=vis_resolution,
            ),
            "constraint_surface_overlap64": self.visualize_constraint_surface_overlap(
                pred_surface,
                target_surface,
                image_size=vis_resolution,
            ),
        }
        if gt_surface is not None:
            visuals["gt_surface_target64"] = self.visualize_constraint_surface_grid(
                gt_target,
                image_size=vis_resolution,
            )
            visuals["gt_surface_overlap64"] = self.visualize_constraint_surface_overlap(
                pred_surface,
                gt_target,
                image_size=vis_resolution,
            )
        if avoidance_volume is not None:
            avoid_target = avoidance_volume.to(pred_logits.device).bool()
            visuals["avoidance_volume_target64"] = self.visualize_avoidance_volume_grid(
                avoid_target,
                image_size=vis_resolution,
            )
            visuals["avoidance_volume_violation64"] = self.visualize_avoidance_violation(
                pred_surface,
                avoid_target,
                image_size=vis_resolution,
            )
        if touchable_surface is not None and touchable_forbidden_volume is not None:
            visuals["touchable_surface_target64"] = self.visualize_touchable_surface_grid(
                touch_surface,
                image_size=vis_resolution,
            )
            visuals["touchable_forbidden_violation64"] = self.visualize_touchable_violation(
                pred_surface,
                touch_forbidden,
                image_size=vis_resolution,
            )
        return {"metrics": metrics, "visuals": visuals}
