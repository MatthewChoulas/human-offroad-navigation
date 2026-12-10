"""Render unified, balanced 1600x770 videos combining:
  Top row (1600x450):    [Original 10 fps Video (800x450) | Cleaned 1.5 cm 3D Reconstruction (800x450)]
  Bottom row (1600x320): 5 square 320x320 5 cm Ego-BEV views (12.8m x 12.8m, Forward = Up, + 5s path):
                         [Hillshaded Elevation | Micro-Relief (+/-20cm) | Obstacles (0-1.0m) | Ground RGB | Flip-Avg DINOv3]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import subprocess
import time
from pathlib import Path

import cv2
import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d


def colorize_bgr(arr, obs, vmin, vmax, cmap_name):
    cmap = plt.get_cmap(cmap_name)
    norm = np.clip((np.where(obs, arr, vmin) - vmin) / (vmax - vmin + 1e-9), 0.0, 1.0)
    rgb = (cmap(norm)[..., :3] * 255).astype(np.uint8)
    rgb[~obs] = (20, 20, 24)
    return rgb[:, :, ::-1].copy()


def hillshade_bgr(z_gnd, obs, res):
    z_f = np.where(obs, z_gnd.astype(np.float32), np.nan)
    if not obs.any():
        return np.full(z_gnd.shape + (3,), 20, dtype=np.uint8)
    lo, hi = np.nanpercentile(z_f, [2, 98])
    z_clean = np.where(obs, z_f, np.nanmedian(z_f))
    ls = LightSource(azdeg=315, altdeg=38)
    sh = ls.shade(z_clean, cmap=plt.get_cmap("terrain"), blend_mode="soft", vert_exag=2.5, dx=res, dy=res, vmin=lo, vmax=hi)
    rgb = (sh[..., :3] * 255).astype(np.uint8)
    rgb[~obs] = (20, 20, 24)
    return rgb[:, :, ::-1].copy()


def render_one(args_tuple):
    k, total, cname, prefix, recon_dir, qc_vid_dir, out_dir = args_tuple
    t0 = time.time()
    cdir = recon_dir / "processed" / cname
    g = np.load(cdir / "bev_5cm_geom_rgb.npz")
    d = np.load(cdir / "bev_5cm_dinov3_pca32.npz")
    poses = np.load(cdir / "metrictrail/pose" / f"{cname}.npz")["data"].astype(np.float64)

    obs = g["observed"].astype(bool)
    ny, nx = obs.shape
    res = float(g["res"])
    xmin, ymin = float(g["xmin"]), float(g["ymin"])
    cam_g = g["cam_g"].astype(np.float64)
    R_align = g["R_align"].astype(np.float64)
    z_gnd = g["z_ground"].astype(np.float32)

    # High-pass micro-relief (+/-20 cm: rocks, roots, stairs, branches)
    w = obs.astype(np.float32)
    z_filled = np.where(obs, z_gnd, 0.0)
    sigma_hp = max(2.0, 0.35 / res)
    z_macro = gaussian_filter(z_filled, sigma=sigma_hp) / np.maximum(gaussian_filter(w, sigma=sigma_hp), 1e-6)
    micro_relief = z_gnd - z_macro

    cam_fwd_g = poses[:, :3, 2] @ R_align.T
    yaw = gaussian_filter1d(np.unwrap(np.arctan2(cam_fwd_g[:, 1], cam_fwd_g[:, 0])), sigma=3.0, mode="nearest")

    # Precompute all 5 global BEV BGR layers once
    sh_bgr = hillshade_bgr(z_gnd, obs, res)
    rel_bgr = colorize_bgr(micro_relief, obs, -0.20, 0.20, "RdBu_r")
    obst_bgr = colorize_bgr(g["obstacle_height"].astype(np.float32), obs, 0.0, 1.0, "viridis")
    rgb_bgr = np.where(obs[..., None], g["rgb"], 20).astype(np.uint8)[:, :, ::-1].copy()

    dino_rgb = np.full((ny, nx, 3), 20, dtype=np.uint8)
    f3 = d["feats_pca32"][:, :3].astype(np.float32)
    if len(f3) > 10:
        lo, hi = np.percentile(f3, 2, axis=0), np.percentile(f3, 98, axis=0)
        norm3 = np.clip((f3 - lo) / (hi - lo + 1e-6), 0.0, 1.0)
        dino_rgb[d["iy"], d["ix"]] = (norm3 * 255).astype(np.uint8)
    dino_bgr = dino_rgb[:, :, ::-1].copy()

    # Balanced 1600x770 layout:
    #   Top:    1600x450 (Original 800x450 + Cleaned 3D Recon 800x450, already rendered in qc_videos!)
    #   Bottom: 1600x320 (5 square 320x320 Ego-BEV panels)
    W_tot, H_top, S_bev = 1600, 450, 320
    H_tot = H_top + S_bev  # 770 (even!)

    x_range, y_range = (-2.8, 10.0), (-6.4, 6.4)
    ego_H, ego_W = 256, 256
    xs = np.linspace(x_range[1] - 0.5 * res, x_range[0] + 0.5 * res, ego_H)
    ys = np.linspace(y_range[1] - 0.5 * res, y_range[0] + 0.5 * res, ego_W)
    xg, yg = np.meshgrid(xs, ys, indexing="ij")
    scale = S_bev / float(ego_W)

    src_top_mp4 = qc_vid_dir / f"{prefix}_{cname}.mp4"
    out_mp4 = out_dir / f"{prefix}_{cname}_full.mp4"

    cap = cv2.VideoCapture(str(src_top_mp4))
    enc = subprocess.Popen([
        imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W_tot}x{H_tot}", "-r", "10", "-i", "-",
        "-c:v", "libx264", "-crf", "20", "-preset", "veryfast",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4),
    ], stdin=subprocess.PIPE)

    n_frames = len(poses)
    for fi in range(n_frames):
        ok, top_raw = cap.read()
        if not ok:
            break
        top_row = cv2.resize(top_raw, (W_tot, H_top), interpolation=cv2.INTER_AREA)

        cx, cy = cam_g[fi, 0], cam_g[fi, 1]
        cyaw, syaw = np.cos(yaw[fi]), np.sin(yaw[fi])
        wx = cx + cyaw * xg - syaw * yg
        wy = cy + syaw * xg + cyaw * yg
        ix = np.round((wx - xmin) / res).astype(np.int32)
        iy = np.round((wy - ymin) / res).astype(np.int32)
        valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        ix_c = np.clip(ix, 0, nx - 1)
        iy_c = np.clip(iy, 0, ny - 1)

        def slice_bev(src_bgr):
            patch = np.where(valid[..., None], src_bgr[iy_c, ix_c], 20)
            return cv2.resize(patch, (S_bev, S_bev), interpolation=cv2.INTER_NEAREST)

        p_sh = slice_bev(sh_bgr)
        p_rel = slice_bev(rel_bgr)
        p_obst = slice_bev(obst_bgr)
        p_rgb = slice_bev(rgb_bgr)
        p_dino = slice_bev(dino_bgr)

        # Project 5s future path onto all 5 BEV panels
        fut = cam_g[fi : min(n_frames, fi + 50), :2]
        dx, dy = fut[:, 0] - cx, fut[:, 1] - cy
        ex = cyaw * dx + syaw * dy
        ey = -syaw * dx + cyaw * dy
        cols = ((y_range[1] - ey) / res * scale).astype(np.int32)
        rows = ((x_range[1] - ex) / res * scale).astype(np.int32)
        pts_px = np.column_stack((cols, rows)).reshape(-1, 1, 2)
        ego_pt = (int(cols[0]), int(rows[0]))

        panels = [
            (p_sh, (110, 42, 255), "5cm Hillshaded Elevation"),
            (p_rel, (80, 255, 130), "5cm Micro-Relief (+/-20cm)"),
            (p_obst, (200, 64, 255), "5cm Obstacles (0-1.0m)"),
            (p_rgb, (255, 230, 0), "5cm Ground RGB"),
            (p_dino, (255, 255, 255), "5cm Flip-Avg DINOv3"),
        ]
        for p, pcol, title in panels:
            if len(pts_px) >= 2:
                cv2.polylines(p, [pts_px], False, pcol, 2, cv2.LINE_AA)
            cv2.circle(p, ego_pt, 5, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(p, ego_pt, 5, (0, 0, 0), 2, cv2.LINE_AA)
            p[:26] = (p[:26] * 0.25).astype(np.uint8)
            cv2.putText(p, title, (7, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1, cv2.LINE_AA)

        bot_row = np.hstack([p for p, _, _ in panels])
        for xdiv in (320, 640, 960, 1280):
            bot_row[:, xdiv - 1 : xdiv + 1] = 220

        canvas = np.vstack((top_row, bot_row))
        canvas[H_top - 1 : H_top + 1, :] = 220
        enc.stdin.write(canvas.tobytes())

    cap.release()
    enc.stdin.close()
    assert enc.wait() == 0
    dt = time.time() - t0
    line = f"[{k:02d}/{total}] {out_mp4.name} ({out_mp4.stat().st_size/1e6:.1f} MB, {dt:.1f}s)"
    print(line, flush=True)
    return line


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recon-dir", type=Path, default=Path("data/reconstructed/atoSBS5R6Ag"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/reconstructed/atoSBS5R6Ag/qc_full_videos"))
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    qc_vid_dir = args.recon_dir / "qc_videos"

    lines = (qc_vid_dir / "qc_videos_index.txt").read_text().strip().splitlines()
    jobs = []
    for k, line in enumerate(lines, 1):
        fn = line.split("] ")[1].split(" ")[0]
        prefix, rest = fn.split("_", 1)
        cname = rest.removesuffix(".mp4")
        jobs.append((k, len(lines), cname, prefix, args.recon_dir, qc_vid_dir, args.out_dir))

    t_all = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        out_lines = list(ex.map(render_one, jobs))
    (args.out_dir / "qc_full_videos_index.txt").write_text("\n".join(out_lines) + "\n")
    print(f"\nAll {len(jobs)} unified 1600x770 videos rendered in {time.time()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
