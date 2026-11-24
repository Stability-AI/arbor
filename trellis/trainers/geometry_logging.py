from typing import Dict, Optional, Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as F

DISPLAY_LABELS = {
    "gt_mesh": "gt_mesh",
    "partsam": "partsam",
    "partsam_semantic": "partsam_semantic",
    "semantic_labels": "semantic_labels",
    "gt_voxel": "gt_voxel",
    "constraint": "constraint",
    "constraint_decoded": "constraint_decoded",
    "constraint_signal": "constraint_signal",
    "constraint_signal_decoded": "constraint_signal_decoded",
    "constraint_voxel": "constraint_voxel",
    "pred_geo_mesh": "pred_geo_mesh",
    "pred_geo_voxel": "pred_geo_voxel",
    "pred_geo_overlap_voxel": "pred_geo_overlap_voxel",
    "pred_geo_avoidance_violation_voxel": "pred_geo_avoidance_violation_voxel",
    "pred_nogeo_mesh": "pred_nogeo_mesh",
    "pred_nogeo_voxel": "pred_nogeo_voxel",
    "pred_nogeo_overlap_voxel": "pred_nogeo_overlap_voxel",
    "pred_nogeo_avoidance_violation_voxel": "pred_nogeo_avoidance_violation_voxel",
}

MASTER_COMPARISON_KEYS = [
    "gt_mesh",
    "partsam",
    "partsam_semantic",
    "semantic_labels",
    "gt_voxel",
    "constraint",
    "constraint_decoded",
    "constraint_signal",
    "constraint_signal_decoded",
    "constraint_voxel",
    "pred_geo_mesh",
    "pred_geo_voxel",
    "pred_geo_overlap_voxel",
    "pred_geo_avoidance_violation_voxel",
    "pred_nogeo_mesh",
    "pred_nogeo_voxel",
    "pred_nogeo_overlap_voxel",
    "pred_nogeo_avoidance_violation_voxel",
]


def _to_uint8_hwc(image: torch.Tensor) -> np.ndarray:
    arr = image.detach().float().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    return (arr * 255.0).astype(np.uint8)


def _from_uint8_hwc(image: np.ndarray, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.from_numpy(image).permute(2, 0, 1).to(device=device, dtype=dtype) / 255.0


def _add_text_header(
    image: torch.Tensor,
    text: str,
    header_height: int = 24,
    font_scale: float = 0.45,
) -> torch.Tensor:
    if header_height <= 0:
        return image

    img_np = _to_uint8_hwc(image)
    h, w, _ = img_np.shape
    out = np.zeros((h + header_height, w, 3), dtype=np.uint8)
    out[:header_height, :, :] = 20
    out[header_height:, :, :] = img_np
    cv2.putText(
        out,
        text,
        (6, max(14, header_height - 7)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return _from_uint8_hwc(out, device=image.device, dtype=image.dtype)


def add_object_labels(
    image_batch: torch.Tensor,
    start_index: int = 1,
    prefix: str = "obj",
) -> torch.Tensor:
    if image_batch.ndim != 4 or image_batch.shape[0] == 0:
        return image_batch

    labeled = []
    for idx in range(image_batch.shape[0]):
        labeled.append(_add_text_header(image_batch[idx], f"{prefix}{start_index + idx}"))
    if len(labeled) == 0:
        return image_batch
    return torch.stack(labeled, dim=0)


def _split_quad_views(image_batch: torch.Tensor):
    if image_batch.ndim != 4:
        raise ValueError(f"Expected image batch [B,3,H,W], got {tuple(image_batch.shape)}")

    h, w = image_batch.shape[-2:]
    if h % 2 != 0 or w % 2 != 0:
        raise ValueError(f"Expected 2x2 panel image with even H/W, got H={h}, W={w}")

    hh = h // 2
    ww = w // 2
    view1 = image_batch[:, :, :hh, :ww]
    view2 = image_batch[:, :, :hh, ww:]
    view3 = image_batch[:, :, hh:, :ww]
    view4 = image_batch[:, :, hh:, ww:]
    return view1, view2, view3, view4


def _resolve_image_tensors(
    image_by_key: Dict[str, torch.Tensor],
    key_order: Sequence[str],
    max_objects: int,
) -> Optional[Dict[str, torch.Tensor]]:
    tensors = {}
    for key in key_order:
        image = image_by_key.get(key)
        if image is None or image.ndim != 4:
            return None
        tensors[key] = image.detach().float().cpu()

    min_batch = min(t.shape[0] for t in tensors.values())
    min_batch = min(min_batch, int(max_objects))
    if min_batch <= 0:
        return None

    ref_key = key_order[0]
    ref_h = tensors[ref_key].shape[-2]
    ref_w = tensors[ref_key].shape[-1]

    for key in key_order:
        tensor = tensors[key][:min_batch]
        if tensor.shape[-2] != ref_h or tensor.shape[-1] != ref_w:
            tensor = F.interpolate(tensor, size=(ref_h, ref_w), mode="bilinear", align_corners=False)
        tensors[key] = tensor

    return tensors


def build_master_geometry_comparison(
    image_by_key: Dict[str, torch.Tensor],
    key_order: Sequence[str] = MASTER_COMPARISON_KEYS,
    max_objects: int = 8,
) -> Optional[torch.Tensor]:
    effective_keys = []
    for key in key_order:
        image = image_by_key.get(key)
        if isinstance(image, torch.Tensor) and image.ndim == 4:
            effective_keys.append(key)

    if len(effective_keys) == 0:
        return None

    tensors = _resolve_image_tensors(image_by_key, effective_keys, max_objects=max_objects)
    if tensors is None:
        return None

    views_by_key = {key: _split_quad_views(tensor) for key, tensor in tensors.items()}

    object_rows = []
    for obj_idx in range(tensors[effective_keys[0]].shape[0]):
        row_top_blocks = []
        row_bottom_blocks = []

        for key in effective_keys:
            v1, v2, v3, v4 = views_by_key[key]
            top_pair = torch.cat([v1[obj_idx], v2[obj_idx]], dim=-1)
            bottom_pair = torch.cat([v3[obj_idx], v4[obj_idx]], dim=-1)

            label = DISPLAY_LABELS.get(key, key)
            top_pair = _add_text_header(top_pair, f"{label} | view1|view2")
            bottom_pair = _add_text_header(bottom_pair, f"{label} | view3|view4")

            row_top_blocks.append(top_pair)
            row_bottom_blocks.append(bottom_pair)

        row_top = torch.cat(row_top_blocks, dim=-1)
        row_bottom = torch.cat(row_bottom_blocks, dim=-1)

        row_top = _add_text_header(row_top, f"obj{obj_idx + 1}", header_height=28, font_scale=0.55)
        object_block = torch.cat([row_top, row_bottom], dim=-2)
        object_rows.append(object_block)

    if len(object_rows) == 0:
        return None

    separator_h = 8
    separator = torch.ones(
        3,
        separator_h,
        object_rows[0].shape[-1],
        device=object_rows[0].device,
        dtype=object_rows[0].dtype,
    ) * 0.1

    rows = []
    for idx, block in enumerate(object_rows):
        if idx > 0:
            rows.append(separator)
        rows.append(block)

    return torch.stack([torch.cat(rows, dim=-2)], dim=0).clamp(0.0, 1.0)
