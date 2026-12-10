"""Convert a MetricTrail + MapAnything 3D reconstruction into gravity-aligned
global and ego-centric BEV geometry + RGB maps using GeoCalib world gravity.

Outputs:
  - global_bev_maps.png       (4-panel global elevation, slope, obstacle height, ground RGB)
  - ego_bev_samples.png       (4 timestamps x 4 views showing robot-ready ego BEV inputs)
  - ego_bev_video.mp4         (synchronized 600-frame @ 10 fps ego-centric BEV video)
  - ego_bev_sample_1hz.npz    (compact float16 tensor sample [60, 160, 160, 8] + future paths)
  - bev_stats.json            (gravity stats, camera height, slope/elevation distributions)
"""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource
from plyfile import PlyData
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.spatial import cKDTree


def load_ply(path: Path):
    ply = PlyData.read(str(path))
    v = ply["vertex"]
    xyz = np.column_stack((v["x"], v["y"], v["z"])).astype(np.float32)
    rgb = np.column_stack((v["red"], v["green"], v["blue"])).astype(np.uint8)
    return xyz, rgb


def build_gravity_frame(cam_pos: np.ndarray, g_world_up: np.ndarray):
    """Build orthonormal world->gravity-aligned rotation R_align (rows = x_fwd, y_left, z_up)."""
    z_up = g_world_up / (np.linalg.norm(g_world_up) + 1e-9)
    # Use overall horizontal walk direction as global +X
    delta = cam_pos[-1] - cam_pos[0]
    x_fwd = delta - np.dot(delta, z_up) * z_up
    if np.linalg.norm(x_fwd) < 1e-3:
        x_fwd = np.array([1.0, 0.0, 0.0]) - np.dot([1.0, 0.0, 0.0], z_up) * z_up
    x_fwd /= np.linalg.norm(x_fwd) + 1e-9
    y_left = np.cross(z_up, x_fwd)
    y_left /= np.linalg.norm(y_left) + 1e-9
    R_align = np.vstack((x_fwd, y_left, z_up))  # (3, 3)
    return R_align


def estimate_ground_contact(pts_g: np.ndarray, cam_g: np.ndarray):
    """Estimate smooth ground elevation directly under each camera position."""
    # Subsample points for fast 2D KD-tree lookup
    step = max(1, len(pts_g) // 1_500_000)
    sub = pts_g[::step]
    tree = cKDTree(sub[:, :2])
    z_gnd = np.full(len(cam_g), np.nan, dtype=np.float64)
    for i, c in enumerate(cam_g):
        idxs = tree.query_ball_point(c[:2], r=1.2)
        if not idxs:
            continue
        zs = sub[idxs, 2]
        # Ground must be between 0.5m and 2.5m below camera
        valid = zs[(zs < c[2] - 0.5) & (zs > c[2] - 2.5)]
        if len(valid) >= 15:
            z_gnd[i] = np.percentile(valid, 15)

    valid_mask = np.isfinite(z_gnd)
    if valid_mask.sum() < 5:
        cam_height = 1.5
        z_gnd = cam_g[:, 2] - cam_height
    else:
        t = np.arange(len(cam_g))
        z_gnd = np.interp(t, t[valid_mask], z_gnd[valid_mask])
        cam_height = float(np.median(cam_g[valid_mask, 2] - z_gnd[valid_mask]))
        z_gnd = gaussian_filter1d(z_gnd, sigma=5.0, mode="nearest")
    return z_gnd, cam_height


def rasterize_global_bev(pts_g: np.ndarray, rgb: np.ndarray, cam_g: np.ndarray, z_gnd: np.ndarray, res: float = 0.10, margin: float = 10.0):
    """Rasterize 3D gravity-aligned cloud into canopy-filtered global BEV terrain channels."""
    xmin, xmax = float(cam_g[:, 0].min() - margin), float(cam_g[:, 0].max() + margin)
    ymin, ymax = float(cam_g[:, 1].min() - margin), float(cam_g[:, 1].max() + margin)
    nx = int(np.ceil((xmax - xmin) / res))
    ny = int(np.ceil((ymax - ymin) / res))

    # Filter points to XY bounds
    in_xy = (pts_g[:, 0] >= xmin) & (pts_g[:, 0] < xmax) & (pts_g[:, 1] >= ymin) & (pts_g[:, 1] < ymax)
    p = pts_g[in_xy]
    c = rgb[in_xy]

    # Filter out overhead tree canopy (> 2.2m above nearest trajectory ground height)
    traj_tree = cKDTree(cam_g[:, :2])
    _, nearest_t = traj_tree.query(p[:, :2], workers=-1)
    ref_z = z_gnd[nearest_t]
    keep = (p[:, 2] >= ref_z - 2.5) & (p[:, 2] <= ref_z + 2.2)
    p = p[keep]
    c = c[keep]

    ix = np.clip(((p[:, 0] - xmin) / res).astype(np.int32), 0, nx - 1)
    iy = np.clip(((p[:, 1] - ymin) / res).astype(np.int32), 0, ny - 1)
    cell_id = iy * nx + ix

    # Sort by (cell_id, z) so we can compute exact per-cell percentiles in vectorized numpy!
    order = np.lexsort((p[:, 2], cell_id))
    cid_s = cell_id[order]
    z_s = p[order, 2]
    c_s = c[order].astype(np.float32)

    uniq_cid, start_idx, counts = np.unique(cid_s, return_index=True, return_counts=True)
    # Require >= 2 points per 10cm cell for clean surface estimates
    good = counts >= 2
    u_cid = uniq_cid[good]
    s_idx = start_idx[good]
    cnt = counts[good]

    idx_p10 = s_idx + np.floor(0.10 * (cnt - 1)).astype(np.int64)
    idx_p50 = s_idx + np.floor(0.50 * (cnt - 1)).astype(np.int64)
    idx_p95 = s_idx + np.floor(0.95 * (cnt - 1)).astype(np.int64)

    z_p10 = np.full(nx * ny, np.nan, dtype=np.float32)
    z_p50 = np.full(nx * ny, np.nan, dtype=np.float32)
    z_p95 = np.full(nx * ny, np.nan, dtype=np.float32)
    obs = np.zeros(nx * ny, dtype=np.uint16)

    z_p10[u_cid] = z_s[idx_p10]
    z_p50[u_cid] = z_s[idx_p50]
    z_p95[u_cid] = z_s[idx_p95]
    obs[u_cid] = np.minimum(cnt, 65535).astype(np.uint16)

    # Ground-level RGB: mean color of the bottom 35% of points (or within 30cm of z_p10) per cell
    cell_z10_per_pt = z_p10[cid_s]
    near_gnd = np.isfinite(cell_z10_per_pt) & (z_s <= cell_z10_per_pt + 0.30)
    cid_g = cid_s[near_gnd]
    c_g = c_s[near_gnd]
    rgb_sum = np.zeros((nx * ny, 3), dtype=np.float64)
    rgb_cnt = np.bincount(cid_g, minlength=nx * ny)
    for ch in range(3):
        rgb_sum[:, ch] = np.bincount(cid_g, weights=c_g[:, ch], minlength=nx * ny)
    rgb_bev = np.zeros((nx * ny, 3), dtype=np.uint8)
    has_rgb = rgb_cnt > 0
    rgb_bev[has_rgb] = np.clip(rgb_sum[has_rgb] / rgb_cnt[has_rgb, None], 0, 255).astype(np.uint8)

    z_gnd_map = z_p10.reshape(ny, nx)
    z_med_map = z_p50.reshape(ny, nx)
    z_max_map = z_p95.reshape(ny, nx)
    obs_map = (obs.reshape(ny, nx) > 0)
    obs_height = np.where(obs_map, np.clip(z_max_map - z_gnd_map, 0.0, 2.5), np.nan)
    rgb_map = rgb_bev.reshape(ny, nx, 3)

    # Compute smooth terrain slope (degrees) and local micro-relief (rocks/roots/steps)
    w = obs_map.astype(np.float32)
    z_filled = np.where(obs_map, z_gnd_map, 0.0)
    sigma_slope = max(1.5, 0.20 / res)  # ~20cm smoothing for macro slope
    z_smooth = gaussian_filter(z_filled, sigma=sigma_slope) / np.maximum(gaussian_filter(w, sigma=sigma_slope), 1e-6)
    dz_dy, dz_dx = np.gradient(z_smooth, res, res)
    slope_deg = np.where(obs_map, np.degrees(np.arctan(np.hypot(dz_dx, dz_dy))), np.nan).astype(np.float32)
    slope_x = np.where(obs_map, dz_dx, np.nan).astype(np.float32)
    slope_y = np.where(obs_map, dz_dy, np.nan).astype(np.float32)

    # High-pass local micro-relief (35cm macro baseline subtracted) highlights rocks, roots, branches, stair risers!
    sigma_hp = max(2.0, 0.35 / res)
    z_macro = gaussian_filter(z_filled, sigma=sigma_hp) / np.maximum(gaussian_filter(w, sigma=sigma_hp), 1e-6)
    micro_relief = np.where(obs_map, z_gnd_map - z_macro, np.nan).astype(np.float32)

    return {
        "xmin": xmin, "ymin": ymin, "res": res, "nx": nx, "ny": ny,
        "z_ground": z_gnd_map,
        "z_median": z_med_map,
        "z_max": z_max_map,
        "obstacle_height": obs_height.astype(np.float32),
        "micro_relief": micro_relief,
        "slope_deg": slope_deg,
        "slope_x": slope_x,
        "slope_y": slope_y,
        "rgb": rgb_map,
        "observed": obs_map,
    }


def extract_ego_patch(bev, cx, cy, cz_gnd, yaw, x_range=(-2.8, 10.0), y_range=(-6.4, 6.4), ego_res=0.05):
    """Extract robot-ready ego-centric BEV patch at (cx, cy, cz_gnd, yaw).
    Grid convention: rows = forward (+X up in image, from x_max at row 0 to x_min at row H-1),
                     cols = right   (+Y left at col 0 to -Y right at col W-1)."""
    W = int(round((y_range[1] - y_range[0]) / ego_res))
    H = int(round((x_range[1] - x_range[0]) / ego_res))
    xs = np.linspace(x_range[1] - 0.5 * ego_res, x_range[0] + 0.5 * ego_res, H)
    ys = np.linspace(y_range[1] - 0.5 * ego_res, y_range[0] + 0.5 * ego_res, W)
    xg, yg = np.meshgrid(xs, ys, indexing="ij")

    cos_y, sin_y = np.cos(yaw), np.sin(yaw)
    wx = cx + cos_y * xg - sin_y * yg
    wy = cy + sin_y * xg + cos_y * yg

    gx = (wx - bev["xmin"]) / bev["res"]
    gy = (wy - bev["ymin"]) / bev["res"]
    ix = np.round(gx).astype(np.int32)
    iy = np.round(gy).astype(np.int32)
    valid = (ix >= 0) & (ix < bev["nx"]) & (iy >= 0) & (iy < bev["ny"])
    ix_c = np.clip(ix, 0, bev["nx"] - 1)
    iy_c = np.clip(iy, 0, bev["ny"] - 1)

    obs = valid & bev["observed"][iy_c, ix_c]
    z_rel = np.where(obs, bev["z_ground"][iy_c, ix_c] - cz_gnd, np.nan).astype(np.float32)
    obst = np.where(obs, bev["obstacle_height"][iy_c, ix_c], np.nan).astype(np.float32)
    relief = np.where(obs, bev["micro_relief"][iy_c, ix_c], np.nan).astype(np.float32)
    slope = np.where(obs, bev["slope_deg"][iy_c, ix_c], np.nan).astype(np.float32)
    rgb = np.where(obs[..., None], bev["rgb"][iy_c, ix_c], 0).astype(np.uint8)
    return {"z_rel": z_rel, "obstacle_height": obst, "micro_relief": relief, "slope_deg": slope, "rgb": rgb, "observed": obs}


def hillshade_elevation(z_rel, res, vmin=-1.5, vmax=1.5):
    """Render 3D hillshaded terrain elevation so stairs, rocks, and roots pop out cleanly."""
    valid = np.isfinite(z_rel)
    z_clean = np.where(valid, z_rel, np.nanmedian(z_rel) if valid.any() else 0.0)
    ls = LightSource(azdeg=315, altdeg=38)
    shaded = ls.shade(z_clean, cmap=plt.get_cmap("terrain"), blend_mode="soft", vert_exag=2.5, dx=res, dy=res, vmin=vmin, vmax=vmax)
    rgb = (shaded[..., :3] * 255).astype(np.uint8)
    rgb[~valid] = (20, 20, 24)
    return rgb


def world_path_to_ego_px(path_xy, cx, cy, yaw, x_range=(-4.0, 12.0), y_range=(-8.0, 8.0), ego_res=0.10):
    dx = path_xy[:, 0] - cx
    dy = path_xy[:, 1] - cy
    cos_y, sin_y = np.cos(yaw), np.sin(yaw)
    ex = cos_y * dx + sin_y * dy
    ey = -sin_y * dx + cos_y * dy
    row = (x_range[1] - ex) / ego_res
    col = (y_range[1] - ey) / ego_res
    return np.column_stack((col, row))


def colorize_field(arr, vmin, vmax, cmap_name="turbo", bg=(20, 20, 24)):
    cmap = plt.get_cmap(cmap_name)
    valid = np.isfinite(arr)
    norm = np.clip((np.where(valid, arr, vmin) - vmin) / (vmax - vmin + 1e-9), 0.0, 1.0)
    rgba = (cmap(norm)[..., :3] * 255).astype(np.uint8)
    out = np.empty_like(rgba)
    out[:] = bg
    out[valid] = rgba[valid]
    return out  # RGB


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", type=Path, required=True)
    ap.add_argument("--pose-npz", type=Path, required=True)
    ap.add_argument("--geocalib-npz", type=Path, required=True)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--res", type=float, default=0.05)
    ap.add_argument("--ego-x-range", type=float, nargs=2, default=[-2.8, 10.0])
    ap.add_argument("--ego-y-range", type=float, nargs=2, default=[-6.4, 6.4])
    ap.add_argument("--sample-frames", type=str, default="80,220,380,500")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    x_range = tuple(args.ego_x_range)
    y_range = tuple(args.ego_y_range)
    ego_H = int(round((x_range[1] - x_range[0]) / args.res))
    ego_W = int(round((y_range[1] - y_range[0]) / args.res))
    sample_frames = [int(x) for x in args.sample_frames.split(",")]

    print("Loading point cloud, MetricTrail poses, and GeoCalib world gravity...", flush=True)
    pts, rgb = load_ply(args.ply)
    poses = np.load(args.pose_npz)["data"].astype(np.float64)
    gc = np.load(args.geocalib_npz)
    g_world_up = gc["g_world_up"].astype(np.float64)

    cam_pos = poses[:, :3, 3]
    R_align = build_gravity_frame(cam_pos, g_world_up)
    p0 = cam_pos[0].copy()

    pts_g = ((pts.astype(np.float64) - p0) @ R_align.T).astype(np.float32)
    cam_g = (cam_pos - p0) @ R_align.T
    cam_fwd_g = poses[:, :3, 2] @ R_align.T  # OpenCV +Z forward in gravity-aligned world

    # Smooth horizontal yaw from camera +Z (projected onto horizontal XY plane)
    yaw_raw = np.unwrap(np.arctan2(cam_fwd_g[:, 1], cam_fwd_g[:, 0]))
    yaw = gaussian_filter1d(yaw_raw, sigma=3.0, mode="nearest")

    # Estimate ground-contact height beneath hiker
    z_gnd, cam_height = estimate_ground_contact(pts_g, cam_g)

    # Compare naive camera -Y vs GeoCalib gravity
    cam_neg_y = -poses[:, :3, 1]
    cam_neg_y_med = np.median(cam_neg_y, axis=0)
    cam_neg_y_med /= np.linalg.norm(cam_neg_y_med) + 1e-9
    grav_vs_camy_deg = float(np.degrees(np.arccos(np.clip(g_world_up @ cam_neg_y_med, -1, 1))))

    print(f"Estimated hiker camera height above ground: {cam_height:.2f} m", flush=True)
    print(f"Elevation gain along trail (GeoCalib gravity): {z_gnd[-1] - z_gnd[0]:+.2f} m "
          f"(range [{z_gnd.min():.2f}, {z_gnd.max():.2f}] m)", flush=True)
    print(f"Angle between GeoCalib gravity and naive camera -Y: {grav_vs_camy_deg:.2f} deg", flush=True)

    print(f"Rasterizing global BEV terrain map ({args.res*100:.0f} cm cells)...", flush=True)
    bev = rasterize_global_bev(pts_g, rgb, cam_g, z_gnd, res=args.res)
    obs_cells = int(bev["observed"].sum())
    stats = {
        "num_points": int(len(pts)),
        "num_frames": int(len(poses)),
        "camera_height_above_ground_m": round(cam_height, 3),
        "trail_elevation_change_m": round(float(z_gnd[-1] - z_gnd[0]), 3),
        "trail_elevation_min_m": round(float(z_gnd.min()), 3),
        "trail_elevation_max_m": round(float(z_gnd.max()), 3),
        "geocalib_vs_camera_negY_deg": round(grav_vs_camy_deg, 2),
        "bev_resolution_m": args.res,
        "bev_grid_shape": [bev["ny"], bev["nx"]],
        "observed_cells": obs_cells,
        "observed_area_m2": round(obs_cells * args.res * args.res, 1),
        "median_terrain_slope_deg": round(float(np.nanmedian(bev["slope_deg"])), 2),
        "p90_terrain_slope_deg": round(float(np.nanpercentile(bev["slope_deg"], 90)), 2),
    }
    (args.out_dir / "bev_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2), flush=True)

    # ---- Figure 1: 4-panel Global BEV Terrain Maps ----
    extent = [bev["xmin"], bev["xmin"] + bev["nx"] * args.res, bev["ymin"], bev["ymin"] + bev["ny"] * args.res]
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), dpi=160)
    z_lo, z_hi = np.nanpercentile(bev["z_ground"], [2, 98])

    ax = axes[0, 0]
    im = ax.imshow(bev["z_ground"], origin="lower", extent=extent, cmap="terrain", vmin=z_lo, vmax=z_hi)
    ax.plot(cam_g[:, 0], cam_g[:, 1], color="#ff2a6d", lw=2.0, label="Walking Path")
    ax.set_title(f"Global Ground Elevation (GeoCalib Gravity Up)\nTrail ΔZ = {z_gnd[-1]-z_gnd[0]:+.2f} m, Cam Height = {cam_height:.2f} m", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_facecolor("#141418"); ax.legend(loc="upper left")
    plt.colorbar(im, ax=ax, fraction=0.04, pad=0.03, label="Ground Z (m)")

    ax = axes[0, 1]
    im = ax.imshow(bev["slope_deg"], origin="lower", extent=extent, cmap="inferno", vmin=0, vmax=35)
    ax.plot(cam_g[:, 0], cam_g[:, 1], color="#00e5ff", lw=2.0, label="Walking Path")
    ax.set_title(f"Terrain Slope Magnitude (deg)\nMedian = {stats['median_terrain_slope_deg']:.1f}°, P90 = {stats['p90_terrain_slope_deg']:.1f}°", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_facecolor("#141418"); ax.legend(loc="upper left")
    plt.colorbar(im, ax=ax, fraction=0.04, pad=0.03, label="Slope (deg)")

    ax = axes[1, 0]
    im = ax.imshow(bev["obstacle_height"], origin="lower", extent=extent, cmap="viridis", vmin=0, vmax=1.5)
    ax.plot(cam_g[:, 0], cam_g[:, 1], color="#ff2a6d", lw=2.0, label="Walking Path")
    ax.set_title("Local Obstacle / Rock / Trunk Height Above Ground (m)\n(Canopy > 2.2m filtered out)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_facecolor("#141418"); ax.legend(loc="upper left")
    plt.colorbar(im, ax=ax, fraction=0.04, pad=0.03, label="Height above ground (m)")

    ax = axes[1, 1]
    ax.imshow(bev["rgb"], origin="lower", extent=extent)
    ax.plot(cam_g[:, 0], cam_g[:, 1], color="#00ff88", lw=2.0, label="Walking Path")
    ax.set_title(f"Ground-Level RGB BEV (Canopy Stripped, {args.res*100:.0f} cm/cell)\nObserved Area = {stats['observed_area_m2']:.0f} m²", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_facecolor("#141418"); ax.legend(loc="upper left")

    fig.suptitle("Gravity-Aligned Global BEV Geometry & RGB Map (GeoCalib + MetricTrail + MapAnything)", fontsize=14.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(args.out_dir / "global_bev_maps.png", dpi=160)
    plt.close(fig)
    print(f"Saved {args.out_dir / 'global_bev_maps.png'}", flush=True)

    # ---- Figure 2: Ego-Centric Robot-Ready BEV Samples ----
    cap = cv2.VideoCapture(str(args.video))
    fig, axes = plt.subplots(len(sample_frames), 5, figsize=(22, 4.2 * len(sample_frames)), dpi=170)
    if len(sample_frames) == 1:
        axes = axes[None, :]
    span_x = x_range[1] - x_range[0]
    span_y = y_range[1] - y_range[0]
    for row_i, fi in enumerate(sample_frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, bgr = cap.read()
        assert ok
        im_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        patch = extract_ego_patch(bev, cam_g[fi, 0], cam_g[fi, 1], z_gnd[fi], yaw[fi], x_range=x_range, y_range=y_range, ego_res=args.res)
        fut_end = min(len(cam_g), fi + 50)
        fut_px = world_path_to_ego_px(cam_g[fi:fut_end, :2], cam_g[fi, 0], cam_g[fi, 1], yaw[fi], x_range=x_range, y_range=y_range, ego_res=args.res)
        ego_pos = world_path_to_ego_px(cam_g[fi:fi+1, :2], cam_g[fi, 0], cam_g[fi, 1], yaw[fi], x_range=x_range, y_range=y_range, ego_res=args.res)[0]

        axes[row_i, 0].imshow(im_rgb)
        axes[row_i, 0].set_title(f"t = {fi/10:.1f}s (Perspective RGB)", fontsize=10.5, fontweight="bold")
        axes[row_i, 0].axis("off")

        shaded = hillshade_elevation(patch["z_rel"], args.res, vmin=-1.5, vmax=1.5)
        axes[row_i, 1].imshow(shaded)
        axes[row_i, 1].plot(fut_px[:, 0], fut_px[:, 1], color="#ff2a6d", lw=2.0)
        axes[row_i, 1].scatter([ego_pos[0]], [ego_pos[1]], c="white", s=38, edgecolors="k", zorder=5)
        axes[row_i, 1].set_title("3D Hillshaded Elevation (±1.5m)", fontsize=10.5, fontweight="bold")
        axes[row_i, 1].set_facecolor("#141418"); axes[row_i, 1].set_xticks([]); axes[row_i, 1].set_yticks([])

        axes[row_i, 2].imshow(patch["micro_relief"], cmap="RdBu_r", vmin=-0.20, vmax=0.20)
        axes[row_i, 2].plot(fut_px[:, 0], fut_px[:, 1], color="#00ff88", lw=2.0)
        axes[row_i, 2].scatter([ego_pos[0]], [ego_pos[1]], c="white", s=38, edgecolors="k", zorder=5)
        axes[row_i, 2].set_title("Micro-Relief ±20cm (Stairs/Rocks/Roots)", fontsize=10.5, fontweight="bold")
        axes[row_i, 2].set_facecolor("#141418"); axes[row_i, 2].set_xticks([]); axes[row_i, 2].set_yticks([])

        axes[row_i, 3].imshow(patch["obstacle_height"], cmap="viridis", vmin=0.0, vmax=1.0)
        axes[row_i, 3].plot(fut_px[:, 0], fut_px[:, 1], color="#ff40c0", lw=2.0)
        axes[row_i, 3].scatter([ego_pos[0]], [ego_pos[1]], c="white", s=38, edgecolors="k", zorder=5)
        axes[row_i, 3].set_title("Obstacles / Branches / Trunks (0–1.0m)", fontsize=10.5, fontweight="bold")
        axes[row_i, 3].set_facecolor("#141418"); axes[row_i, 3].set_xticks([]); axes[row_i, 3].set_yticks([])

        axes[row_i, 4].imshow(patch["rgb"])
        axes[row_i, 4].plot(fut_px[:, 0], fut_px[:, 1], color="#00e5ff", lw=2.0)
        axes[row_i, 4].scatter([ego_pos[0]], [ego_pos[1]], c="white", s=38, edgecolors="k", zorder=5)
        axes[row_i, 4].set_title("Ground RGB BEV + 5s Future Path", fontsize=10.5, fontweight="bold")
        axes[row_i, 4].set_facecolor("#141418"); axes[row_i, 4].set_xticks([]); axes[row_i, 4].set_yticks([])

    fig.suptitle(f"High-Res Ego-Centric BEV ({span_x:.1f}m × {span_y:.1f}m @ {args.res*100:.0f}cm/cell = {ego_H}×{ego_W}, Forward = Up)", fontsize=15, fontweight="bold")
    plt.tight_layout()
    fig.savefig(args.out_dir / "ego_bev_samples.png", dpi=170)
    plt.close(fig)
    print(f"Saved {args.out_dir / 'ego_bev_samples.png'}", flush=True)

    # ---- Export 1 Hz Ego-BEV Tensor Dataset + Full 10 fps Synchronized Video ----
    print(f"Rendering 600-frame synchronized {args.res*100:.0f}cm Ego-BEV video...", flush=True)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    H_vid = 512
    W_rgb = 910  # 16:9
    W_bev = 512  # square BEV
    vid_path = args.out_dir / "ego_bev_video.mp4"
    enc = subprocess.Popen([
        imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W_rgb + 2*W_bev}x{H_vid}", "-r", "10", "-i", "-",
        "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(vid_path)
    ], stdin=subprocess.PIPE)

    ego_tensors = []
    ego_fut_paths = []
    for fi in range(len(poses)):
        ok, bgr = cap.read()
        if not ok:
            break
        patch = extract_ego_patch(bev, cam_g[fi, 0], cam_g[fi, 1], z_gnd[fi], yaw[fi], x_range=x_range, y_range=y_range, ego_res=args.res)

        if fi % 10 == 0:
            t8 = np.zeros((ego_H, ego_W, 8), dtype=np.float16)
            t8[..., 0] = np.nan_to_num(patch["z_rel"], nan=0.0)
            t8[..., 1] = np.nan_to_num(patch["obstacle_height"], nan=0.0)
            t8[..., 2] = np.nan_to_num(patch["micro_relief"], nan=0.0)
            t8[..., 3] = np.nan_to_num(patch["slope_deg"], nan=0.0)
            t8[..., 4:7] = patch["rgb"].astype(np.float16) / 255.0
            t8[..., 7] = patch["observed"].astype(np.float16)
            ego_tensors.append(t8)
            fut = cam_g[fi:min(len(cam_g), fi + 50), :2] - cam_g[fi, :2]
            c_y, s_y = np.cos(yaw[fi]), np.sin(yaw[fi])
            fut_ego = np.column_stack((c_y * fut[:, 0] + s_y * fut[:, 1], -s_y * fut[:, 0] + c_y * fut[:, 1]))
            if len(fut_ego) < 50:
                fut_ego = np.pad(fut_ego, ((0, 50 - len(fut_ego)), (0, 0)), mode="edge")
            ego_fut_paths.append(fut_ego.astype(np.float32))

        p1 = cv2.resize(bgr, (W_rgb, H_vid), interpolation=cv2.INTER_AREA)

        # Panel 2: Hillshaded 3D Elevation (makes stairs, rocks, and roots pop out cleanly!)
        shaded_rgb = hillshade_elevation(patch["z_rel"], args.res, vmin=-1.5, vmax=1.5)
        p2 = cv2.resize(shaded_rgb[:, :, ::-1], (W_bev, H_vid), interpolation=cv2.INTER_NEAREST)

        # Panel 3: Ground RGB BEV
        p3 = cv2.resize(patch["rgb"][:, :, ::-1], (W_bev, H_vid), interpolation=cv2.INTER_NEAREST)

        scale_x = W_bev / float(ego_W)
        scale_y = H_vid / float(ego_H)
        fut_end = min(len(cam_g), fi + 50)
        fut_px = world_path_to_ego_px(cam_g[fi:fut_end, :2], cam_g[fi, 0], cam_g[fi, 1], yaw[fi], x_range=x_range, y_range=y_range, ego_res=args.res)
        fut_px = np.column_stack((fut_px[:, 0] * scale_x, fut_px[:, 1] * scale_y)).astype(np.int32)
        ep = world_path_to_ego_px(cam_g[fi:fi+1, :2], cam_g[fi, 0], cam_g[fi, 1], yaw[fi], x_range=x_range, y_range=y_range, ego_res=args.res)[0]
        ego_pt = (int(round(ep[0] * scale_x)), int(round(ep[1] * scale_y)))
        for p, path_col in [(p2, (110, 42, 255)), (p3, (255, 230, 0))]:
            for frac in [0.25, 0.5, 0.75]:
                gp = int(round(frac * W_bev))
                cv2.line(p, (gp, 0), (gp, H_vid), (55, 55, 60), 1)
                cv2.line(p, (0, gp), (W_bev, gp), (55, 55, 60), 1)
            if len(fut_px) >= 2:
                cv2.polylines(p, [fut_px.reshape(-1, 1, 2)], False, path_col, 3, cv2.LINE_AA)
            cv2.circle(p, ego_pt, 6, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(p, ego_pt, 6, (0, 0, 0), 2, cv2.LINE_AA)

        for panel, txt in [
            (p1, f"Hiking 0120_0180  t = {fi/10:.1f}s"),
            (p2, f"5cm Hillshaded Elevation ({span_x:.1f}x{span_y:.1f}m)"),
            (p3, f"5cm Ground RGB BEV + 5s Future Path"),
        ]:
            panel[:34] = (panel[:34] * 0.25).astype(np.uint8)
            cv2.putText(panel, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2, cv2.LINE_AA)

        canvas = np.hstack((p1, p2, p3))
        canvas[:, W_rgb - 1 : W_rgb + 1] = 220
        canvas[:, W_rgb + W_bev - 1 : W_rgb + W_bev + 1] = 220
        enc.stdin.write(canvas.tobytes())

    cap.release()
    enc.stdin.close()
    assert enc.wait() == 0
    np.savez_compressed(
        args.out_dir / "ego_bev_sample_1hz.npz",
        bev_tensors=np.stack(ego_tensors, axis=0),
        future_paths_5s=np.stack(ego_fut_paths, axis=0),
        channels=np.array(["z_rel_m", "obstacle_h_m", "micro_relief_m", "slope_deg", "r", "g", "b", "observed"]),
    )
    print(f"Saved {vid_path} ({vid_path.stat().st_size / 1e6:.1f} MB)")
    print(f"Saved {args.out_dir / 'ego_bev_sample_1hz.npz'} (shape={len(ego_tensors)}x{ego_H}x{ego_W}x8)")


if __name__ == "__main__":
    main()
