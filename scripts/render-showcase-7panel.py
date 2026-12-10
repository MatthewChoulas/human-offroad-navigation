#!/usr/bin/env python3
"""Render unified 1600x770 7-panel side-by-side videos in a single pass across multiple videos:
  Top row (1600x450):    [Original 10 fps Video (800x450) | Cleaned 1.5 cm 3D Reconstruction (800x450)]
  Bottom row (1600x320): 5 square 320x320 5 cm Ego-BEV views (12.8m x 12.8m, Forward = Up, + 5s path):
                         [Hillshaded Elevation | Micro-Relief (+/-20cm) | Obstacles (0-1.0m) | Ground RGB | Flip-Avg DINOv3]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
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
from plyfile import PlyData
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
    k, total, cname, cdir, src_mp4, out_mp4, qc, crf = args_tuple
    if out_mp4.exists() and out_mp4.stat().st_size > 500_000:
        line = f"[{k:02d}/{total}] {out_mp4.name} (cached {out_mp4.stat().st_size/1e6:.1f} MB)"
        print(line, flush=True)
        return line

    t0 = time.time()
    spec = importlib.util.spec_from_file_location("ev", "scripts/evaluate-rellis3d.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    lib = ev.compile_renderer()

    ply_path = cdir / f"{cname}_mapanything.ply"
    pose_npz = cdir / "metrictrail/pose" / f"{cname}.npz"
    ply = PlyData.read(str(ply_path))
    v = ply["vertex"]
    xyz = np.ascontiguousarray(np.column_stack((v["x"], v["y"], v["z"])), dtype=np.float32)
    bgr_pts = np.ascontiguousarray(np.column_stack((v["blue"], v["green"], v["red"])), dtype=np.uint8)
    poses = np.load(pose_npz)["data"].astype(np.float64)
    path_smooth = np.ascontiguousarray(gaussian_filter1d(poses[:, :3, 3], sigma=1.5, axis=0, mode="nearest"), dtype=np.float32)

    g = np.load(cdir / "bev_5cm_geom_rgb.npz")
    d = np.load(cdir / "bev_5cm_dinov3_pca32.npz")
    obs = g["observed"].astype(bool)
    ny, nx = obs.shape
    res = float(g["res"])
    xmin, ymin = float(g["xmin"]), float(g["ymin"])
    cam_g = g["cam_g"].astype(np.float64)
    R_align = g["R_align"].astype(np.float64)
    z_gnd = g["z_ground"].astype(np.float32)

    # High-pass micro-relief (+/-20 cm)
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

    # Balanced 1600x770 layout
    W_half, H_top, S_bev = 800, 450, 320
    W_tot, H_tot = W_half * 2, H_top + S_bev  # 1600 x 770
    fx_1920 = float(qc["locked_fx"])
    fx_r, fy_r = float(fx_1920 * W_half / 1920.0), float(fx_1920 * H_top / 1080.0)

    badge_col = (50, 220, 90)
    fish_tag = " [fisheye rect]" if qc.get("is_fisheye_rectified") else ""
    label_r = f"PASS QC{fish_tag} | spd={qc['median_speed_mps']:.2f}m/s | h={qc['h_cam_m']:.2f}m | {qc['num_points']/1e6:.1f}M pts"

    x_range, y_range = (-2.8, 10.0), (-6.4, 6.4)
    ego_H, ego_W = 256, 256
    xs = np.linspace(x_range[1] - 0.5 * res, x_range[0] + 0.5 * res, ego_H)
    ys = np.linspace(y_range[1] - 0.5 * res, y_range[0] + 0.5 * res, ego_W)
    xg, yg = np.meshgrid(xs, ys, indexing="ij")
    scale = S_bev / float(ego_W)

    tmp_mp4 = out_mp4.with_suffix(".tmp.mp4")
    cap = cv2.VideoCapture(str(src_mp4))
    enc = subprocess.Popen([
        imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W_tot}x{H_tot}", "-r", "10", "-i", "-",
        "-c:v", "libx264", "-crf", str(crf), "-preset", "veryfast",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp_mp4),
    ], stdin=subprocess.PIPE)

    buf = np.empty((H_top, W_half, 3), dtype=np.uint8)
    n_frames = len(poses)
    for fi in range(n_frames):
        ok, im = cap.read()
        if not ok:
            break
        p1 = cv2.resize(im, (W_half, H_top), interpolation=cv2.INTER_AREA)

        R = poses[fi, :3, :3].astype(np.float32)
        c = poses[fi, :3, 3].astype(np.float32)
        w2c = np.ascontiguousarray(np.column_stack((R.T, -R.T @ c)), dtype=np.float32)
        lib.render_view(
            xyz.ctypes.data, bgr_pts.ctypes.data, len(xyz),
            path_smooth.ctypes.data, len(path_smooth),
            80, 240, 120,
            w2c.ctypes.data, W_half, H_top, fx_r, fy_r, W_half * 0.5, H_top * 0.5, 2, buf.ctypes.data,
        )
        p2 = buf.copy()

        for p, txt, col in [
            (p1, f"{cname}  t={fi/10:4.1f}s", (255, 255, 255)),
            (p2, label_r, badge_col),
        ]:
            p[:32] = (p[:32] * 0.25).astype(np.uint8)
            cv2.putText(p, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)
        p2[:4, :] = badge_col
        top_row = np.hstack((p1, p2))
        top_row[:, W_half - 1 : W_half + 1] = 220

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
    tmp_mp4.rename(out_mp4)
    dt = time.time() - t0
    line = f"[{k:02d}/{total}] {out_mp4.name} ({out_mp4.stat().st_size/1e6:.1f} MB, {dt:.1f}s)"
    print(line, flush=True)
    return line


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("data/reconstructed/showcase_50_7panel"))
    ap.add_argument("--total", type=int, default=50)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--crf", type=int, default=23)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Pre-compile C++ renderer once before spawning workers
    spec = importlib.util.spec_from_file_location("ev", "scripts/evaluate-rellis3d.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    ev.compile_renderer()

    # Discover all PASS chunks that have their source clip mp4 locally
    per_video = {}
    for rdir in sorted(Path("data/reconstructed").iterdir()):
        if not rdir.is_dir() or not (rdir / "manifest.json").exists():
            continue
        vid = rdir.name
        clips_dir = Path("data/chunks") / vid / "clips"
        if not clips_dir.exists():
            continue
        passed = []
        for qcp in sorted((rdir / "processed").glob("*/qc.json")):
            qc = json.loads(qcp.read_text())
            if not qc.get("pass"):
                continue
            cname = qc["chunk_name"]
            src_mp4 = clips_dir / f"{cname}.mp4"
            if src_mp4.exists() and (qcp.parent / f"{cname}_mapanything.ply").exists():
                passed.append((cname, qcp.parent, src_mp4, qc))
        if passed:
            per_video[vid] = passed

    # Evenly allocate target total across all available videos
    vids = sorted(per_video.keys())
    base = args.total // len(vids)
    rem = args.total % len(vids)
    # Give remainder to videos with the most PASS chunks
    vids_by_size = sorted(vids, key=lambda v: len(per_video[v]), reverse=True)
    quotas = {v: base + (1 if i < rem else 0) for i, v in enumerate(vids_by_size)}

    selected = []
    for vid in vids:
        pool = per_video[vid]
        q = min(quotas[vid], len(pool))
        idxs = np.linspace(0, len(pool) - 1, q).round().astype(int)
        for i in idxs:
            selected.append(pool[i])
        print(f"  {vid}: selected {q} / {len(pool)} PASS chunks", flush=True)

    print(f"Rendering {len(selected)} unified 1600x770 7-panel videos ({args.workers} workers, crf={args.crf}) -> {args.out_dir}", flush=True)
    t_all = time.time()
    jobs = []
    for k, (cname, cdir, src_mp4, qc) in enumerate(selected, 1):
        out_mp4 = args.out_dir / f"PASS_{cname}_full.mp4"
        jobs.append((k, len(selected), cname, cdir, src_mp4, out_mp4, qc, args.crf))

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        out_lines = list(ex.map(render_one, jobs))

    (args.out_dir / "index.txt").write_text("\n".join(out_lines) + "\n")
    tot_gb = sum((args.out_dir / f"PASS_{c[0]}_full.mp4").stat().st_size for c in selected) / 1e9
    print(f"\nAll {len(selected)} 7-panel videos rendered in {time.time()-t_all:.1f}s (total {tot_gb:.2f} GB)!", flush=True)


if __name__ == "__main__":
    main()
