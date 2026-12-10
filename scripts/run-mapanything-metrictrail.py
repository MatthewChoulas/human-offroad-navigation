"""Reconstruct a metric 3D point cloud using MapAnything conditioned on MetricTrail poses & intrinsics."""
import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import cv2
import numpy as np
import torch
from plyfile import PlyData, PlyElement

from mapanything.models import MapAnything
from mapanything.utils.image import preprocess_inputs


def load_frames_and_poses(video_path: Path, pose_npz: Path, intrinsics_npz: Path, frame_stride: int):
    pose_data = np.load(pose_npz)
    c2w_all = pose_data["data"].astype(np.float32)  # (N, 4, 4) OpenCV cam2world
    intr_data = np.load(intrinsics_npz)
    k_mt = intr_data["data"][0].astype(np.float64)  # [fx, fy, cx, cy] on MetricTrail [280, 504] cover-crop

    cap = cv2.VideoCapture(str(video_path))
    w_src = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_src = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n = min(len(c2w_all), n_vid)

    # MetricTrail cover_crop maps [1080, 1920] -> scale by 504/1920 -> [284, 504] -> center crop [280, 504]
    scale = 504.0 / float(w_src)
    fx_src = k_mt[0] / scale
    fy_src = k_mt[1] / scale
    cx_src = w_src * 0.5
    cy_src = h_src * 0.5
    K_src = np.array([[fx_src, 0.0, cx_src], [0.0, fy_src, cy_src], [0.0, 0.0, 1.0]], dtype=np.float32)

    indices = list(range(0, n, frame_stride))
    idx_set = set(indices)
    frames_rgb = []
    poses = []
    for i in range(n):
        ok, bgr = cap.read()
        if not ok:
            break
        if i in idx_set:
            frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            poses.append(c2w_all[i])
    cap.release()
    print(f"Loaded {len(frames_rgb)} keyframes (stride={frame_stride}) from {video_path.name} ({w_src}x{h_src}), K fx={fx_src:.2f}", flush=True)
    return frames_rgb, np.stack(poses, axis=0), K_src


def density_outlier_filter(xyz: np.ndarray, rgb: np.ndarray, grid_size: float = 0.05, min_pts: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Drop isolated mid-air floating points by requiring >= min_pts raw observations per 3D cube."""
    if grid_size <= 0 or min_pts <= 1 or len(xyz) == 0:
        return xyz, rgb
    grid = np.floor(xyz / grid_size).astype(np.int32)
    keys = np.ascontiguousarray(grid).view("V12").ravel()
    _, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    keep = counts[inv] >= min_pts
    return xyz[keep], rgb[keep]


def compute_dynamic_masks(frames_rgb: list[np.ndarray], device: str, dilate_px: int = 15) -> tuple[list[np.ndarray], float]:
    """Segment dynamic trail actors (COCO person=15, dog=12, bicycle=2, horse=13) using DeepLabV3-ResNet50."""
    from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights

    t0 = time.perf_counter()
    weights = DeepLabV3_ResNet50_Weights.DEFAULT
    seg_model = deeplabv3_resnet50(weights=weights).eval().to(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    w_seg, h_seg = 640, 360
    kernel = np.ones((dilate_px, dilate_px), np.uint8) if dilate_px > 0 else None

    masks = []
    tot_masked = 0
    bs = 16
    with torch.no_grad():
        for i in range(0, len(frames_rgb), bs):
            batch_np = np.stack([
                cv2.resize(f, (w_seg, h_seg), interpolation=cv2.INTER_AREA)
                for f in frames_rgb[i : i + bs]
            ])
            x = torch.from_numpy(batch_np).permute(0, 3, 1, 2).float().to(device) / 255.0
            x = (x - mean) / std
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                logits = seg_model(x)["out"]
            preds = logits.argmax(1).cpu().numpy()
            for p in preds:
                dyn = ((p == 15) | (p == 12) | (p == 2) | (p == 13)).astype(np.uint8)
                if kernel is not None and dyn.any():
                    dyn = cv2.dilate(dyn, kernel)
                m = dyn.astype(bool)
                tot_masked += int(m.sum())
                masks.append(m)

    del seg_model
    if device == "cuda":
        torch.cuda.empty_cache()
    pct = 100.0 * tot_masked / max(len(masks) * w_seg * h_seg, 1)
    print(f"Dynamic actor mask (DeepLabV3-R50, dilate={dilate_px}px) on {len(masks)} keyframes in {time.perf_counter()-t0:.1f}s ({pct:.2f}% pixels masked)", flush=True)
    return masks, pct


def voxel_downsample(xyz: np.ndarray, rgb: np.ndarray, voxel_size: float) -> tuple[np.ndarray, np.ndarray]:
    if voxel_size <= 0 or len(xyz) == 0:
        return xyz, rgb
    grid = np.floor(xyz / voxel_size).astype(np.int32)
    keys = np.ascontiguousarray(grid).view("V12").ravel()
    _, unique_idx = np.unique(keys, return_index=True)
    unique_idx.sort()
    return xyz[unique_idx], rgb[unique_idx]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--pose-npz", type=Path, required=True)
    parser.add_argument("--intrinsics-npz", type=Path, required=True)
    parser.add_argument("--out-ply", type=Path, required=True)
    parser.add_argument("--frame-stride", type=int, default=3, help="Sample every N-th frame (3 -> 200 keyframes for 600f)")
    parser.add_argument("--window-size", type=int, default=24, help="Views per MapAnything forward pass")
    parser.add_argument("--window-stride", type=int, default=16, help="Step between overlapping windows")
    parser.add_argument("--max-depth", type=float, default=15.0)
    parser.add_argument("--conf-percentile", type=float, default=35.0, help="Drop bottom X% confidence pixels")
    parser.add_argument("--outlier-grid", type=float, default=0.05, help="3D cube size (m) for floating-point density filter")
    parser.add_argument("--outlier-min-pts", type=int, default=4, help="Min raw points per 3D cube to keep")
    parser.add_argument("--voxel-size", type=float, default=0.015, help="Voxel size in meters (0.015 = 1.5 cm)")
    parser.add_argument("--no-mask-dynamic", action="store_true", help="Disable DeepLabV3 person/dog/bike/horse masking")
    parser.add_argument("--mask-dilate-px", type=int, default=15, help="Dilation (px at 640x360) for dynamic actor masks")
    parser.add_argument("--model-id", type=str, default="facebook/map-anything")
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    frames_rgb, poses, K_src = load_frames_and_poses(args.video, args.pose_npz, args.intrinsics_npz, args.frame_stride)

    dyn_masks = None
    if not args.no_mask_dynamic:
        dyn_masks, _ = compute_dynamic_masks(frames_rgb, device, dilate_px=args.mask_dilate_px)

    print(f"Loading MapAnything model {args.model_id} on {device}...", flush=True)
    model = MapAnything.from_pretrained(args.model_id).to(device)
    model.eval()
    t_load = time.perf_counter()
    print(f"Model loaded in {t_load - t0:.1f}s", flush=True)

    # Build overlapping windows covering all keyframes
    num_kf = len(frames_rgb)
    starts = list(range(0, max(1, num_kf - args.window_size + 1), args.window_stride))
    if starts[-1] + args.window_size < num_kf:
        starts.append(max(0, num_kf - args.window_size))

    all_xyz = []
    all_rgb = []
    seen_global = set()

    for w_idx, start in enumerate(starts):
        end = min(num_kf, start + args.window_size)
        win_indices = list(range(start, end))

        # Keep interior views to avoid boundary effects, while ensuring every keyframe is fused once
        margin = (args.window_size - args.window_stride) // 2
        keep_lo = 0 if w_idx == 0 else margin
        keep_hi = len(win_indices) if w_idx == len(starts) - 1 else len(win_indices) - margin

        views = []
        for gi in win_indices:
            views.append({
                "img": frames_rgb[gi],
                "intrinsics": K_src.copy(),
                "camera_poses": poses[gi].copy(),
                "is_metric_scale": torch.tensor([True]),
            })

        processed = preprocess_inputs(views)
        with torch.no_grad():
            preds = model.infer(
                processed,
                memory_efficient_inference=True,
                use_amp=True,
                amp_dtype="bf16",
                apply_mask=True,
                mask_edges=True,
                apply_confidence_mask=True,
                confidence_percentile=args.conf_percentile,
                use_multiview_confidence=False,
                ignore_calibration_inputs=False,
                ignore_depth_inputs=True,
                ignore_pose_inputs=False,
                ignore_depth_scale_inputs=True,
                ignore_pose_scale_inputs=False,
            )

        win_pts = 0
        for local_i in range(keep_lo, keep_hi):
            gi = win_indices[local_i]
            if gi in seen_global:
                continue
            seen_global.add(gi)
            pred = preds[local_i]
            pts_cam = pred["pts3d_cam"][0].detach().float().cpu().numpy()  # (H, W, 3)
            mask = pred["mask"][0].detach().cpu().numpy().squeeze(-1).astype(bool)  # (H, W)
            img = pred["img_no_norm"][0].detach().float().cpu().numpy()  # (H, W, 3) in [0, 1] or [0, 255]
            if img.max() <= 1.5:
                img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
            else:
                img = np.clip(img, 0, 255).astype(np.uint8)

            depth_z = pts_cam[..., 2]
            valid = mask & np.isfinite(pts_cam).all(axis=-1) & (depth_z > 0.2) & (depth_z <= args.max_depth)
            if dyn_masks is not None and dyn_masks[gi].any():
                h_p, w_p = valid.shape
                dyn_hw = cv2.resize(dyn_masks[gi].astype(np.uint8), (w_p, h_p), interpolation=cv2.INTER_NEAREST).astype(bool)
                valid &= ~dyn_hw
            if not valid.any():
                continue

            pts_v = pts_cam[valid]
            rgb_v = img[valid]
            # Transform camera-frame metric points into MetricTrail's exact world frame
            c2w = poses[gi]
            pts_world = (pts_v @ c2w[:3, :3].T + c2w[:3, 3]).astype(np.float32)
            all_xyz.append(pts_world)
            all_rgb.append(rgb_v)
            win_pts += len(pts_world)

        del preds, processed
        torch.cuda.empty_cache()
        print(f"Window {w_idx+1}/{len(starts)} [{start}:{end}] -> +{win_pts:,} pts (total keyframes fused: {len(seen_global)}/{num_kf})", flush=True)

    xyz = np.concatenate(all_xyz, axis=0)
    rgb = np.concatenate(all_rgb, axis=0)
    raw_n = len(xyz)
    xyz, rgb = density_outlier_filter(xyz, rgb, args.outlier_grid, args.outlier_min_pts)
    clean_n = len(xyz)
    print(f"3D density filter ({args.outlier_grid}m cube, >= {args.outlier_min_pts} pts): {raw_n:,} -> {clean_n:,} points ({(1 - clean_n/max(raw_n,1))*100:.1f}% floaters removed)", flush=True)
    xyz, rgb = voxel_downsample(xyz, rgb, args.voxel_size)
    print(f"Voxel downsampled ({args.voxel_size}m): {clean_n:,} -> {len(xyz):,} points", flush=True)

    args.out_ply.parent.mkdir(parents=True, exist_ok=True)
    verts = np.empty(len(xyz), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    verts["x"], verts["y"], verts["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    verts["red"], verts["green"], verts["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    PlyData([PlyElement.describe(verts, "vertex")], text=False).write(args.out_ply)
    dt = time.perf_counter() - t_load
    print(f"Saved {args.out_ply} ({args.out_ply.stat().st_size / 1e6:.1f} MB, {len(xyz):,} pts) in {dt:.1f}s inference", flush=True)


if __name__ == "__main__":
    main()
