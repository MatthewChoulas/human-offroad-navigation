"""Stage B (Slurm array worker — 1 GPU per 60s chunk):
  1. Load manifest.json + video_calibration.json (locked K & fisheye flag).
  2. If fisheye: undistort chunk on GPU using GeoCalib SimpleDivisional model.
  3. Run GeoCalib (pinhole, 24 keyframes) to estimate per-frame gravity vectors.
  4. Run MetricTrail with locked K (skips 6-min SharedK -> ~87s tracking).
  5. Run Pose-Conditioned MapAnything (stride 3, 24-view windows -> full-res 1.5 cm PLY).
  6. Compute world-frame gravity, ground-contact height h_cam, walking speed,
     5 cm global BEV geometry+RGB tile, and Flip-Averaged DINOv3 (ViT-S/16) 32-D PCA BEV tile.
  7. Write qc.json with pass/fail gate.
"""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def sample_frames_tensor(mp4_path: Path, n_frames: int = 24):
    cap = cv2.VideoCapture(str(mp4_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = np.linspace(0, max(total - 1, 0), n_frames).round().astype(int)
    frames = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, bgr = cap.read()
        if not ok:
            raise RuntimeError(f"Failed reading frame {idx} from {mp4_path}")
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    arr = np.stack(frames, axis=0)
    return idxs, torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0


def _find_ffmpeg():
    import shutil
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return None


def undistort_chunk_if_needed(src_mp4: Path, rect_mp4: Path, cal: dict, device: str, fps: float = 10.0) -> Path:
    if not cal["is_fisheye"]:
        return src_mp4
    if rect_mp4.exists() and rect_mp4.stat().st_size > 100_000:
        return rect_mp4

    from geocalib.camera import SimpleDivisional

    W, H = int(cal["width"]), int(cal["height"])
    fx = float(cal["geocalib_fx"])
    k1 = float(cal["geocalib_k1"])
    data = torch.tensor([[W, H, fx, fx, W / 2.0, H / 2.0, k1]], dtype=torch.float32, device=device)
    cam = SimpleDivisional(data)

    x, y = torch.meshgrid(torch.arange(0, W), torch.arange(0, H), indexing="xy")
    coords = torch.stack((x, y), dim=-1).reshape(-1, 2).to(device).float()
    p3d, _ = cam.pinhole().image2world(coords)
    p2d, _ = cam.world2image(p3d)
    grid = torch.stack((p2d[..., 0].reshape(1, H, W), p2d[..., 1].reshape(1, H, W)), dim=-1)
    grid = 2.0 * grid / torch.tensor([W - 1, H - 1], device=device, dtype=torch.float32) - 1.0

    rect_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = _find_ffmpeg()
    enc = None
    writer = None
    if ffmpeg_exe:
        enc = subprocess.Popen([
            ffmpeg_exe, "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", f"{fps}", "-i", "-",
            "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(rect_mp4),
        ], stdin=subprocess.PIPE)
    else:
        writer = cv2.VideoWriter(str(rect_mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (W, H))

    cap = cv2.VideoCapture(str(src_mp4))
    with torch.no_grad():
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            t = torch.from_numpy(bgr).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
            und = F.grid_sample(t, grid, mode="bilinear", align_corners=True)
            out_bgr = (und[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
            if enc is not None:
                enc.stdin.write(out_bgr.tobytes())
            else:
                writer.write(out_bgr)
    cap.release()
    if enc is not None:
        enc.stdin.close()
        assert enc.wait() == 0
    else:
        writer.release()
    return rect_mp4


def compute_world_gravity(poses: np.ndarray, idxs: np.ndarray, g_cam: np.ndarray):
    valid = idxs < len(poses)
    R = poses[idxs[valid], :3, :3]
    g_w = np.einsum("nij,nj->ni", R, g_cam[valid])
    g_w /= np.linalg.norm(g_w, axis=1, keepdims=True) + 1e-9
    mu = np.median(g_w, axis=0)
    mu /= np.linalg.norm(mu) + 1e-9
    for _ in range(20):
        w = 1.0 / np.linalg.norm(g_w - mu[None], axis=1).clip(min=1e-4)
        mu = (w[:, None] * g_w).sum(axis=0)
        mu /= np.linalg.norm(mu) + 1e-9
    ang = np.degrees(np.arccos(np.clip(g_w @ mu, -1.0, 1.0)))
    return mu, float(np.median(ang))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video-dir", type=Path, required=True)
    ap.add_argument("--chunk-idx", type=int, required=True)
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--bev-res", type=float, default=0.05)
    ap.add_argument("--voxel-size", type=float, default=0.015)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    t_start = time.time()
    manifest = json.loads((args.video_dir / "manifest.json").read_text())
    cal = json.loads((args.video_dir / "video_calibration.json").read_text())
    ch = manifest["chunks"][args.chunk_idx]
    cname = ch["chunk_name"]
    out_dir = args.video_dir / "processed" / cname
    qc_path = out_dir / "qc.json"
    if args.skip_existing and qc_path.exists():
        print(f"Skipping {cname}: {qc_path} already exists.", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    fps = float(manifest.get("out_fps", 10.0))
    src_mp4 = args.video_dir / ch["mp4_relpath"]
    rect_tmp = Path(os.environ.get("TMPDIR", "/tmp")) / f"rect_{cname}_{os.getpid()}.mp4"
    mp4_in = undistort_chunk_if_needed(src_mp4, rect_tmp, cal, device, fps=fps)

    # 1. GeoCalib per-chunk gravity (on rectified pinhole video)
    print(f"[{cname}] Stage 1/4: GeoCalib gravity...", flush=True)
    from geocalib import GeoCalib
    gc_model = GeoCalib(weights="pinhole").to(device).eval()
    idxs_gc, imgs_gc = sample_frames_tensor(mp4_in, n_frames=24)
    with torch.no_grad():
        res_gc = gc_model.calibrate(imgs_gc.to(device), camera_model="pinhole", shared_intrinsics=True)
    g_cam = res_gc["gravity"].vec3d.cpu().numpy()
    del gc_model, imgs_gc, res_gc
    torch.cuda.empty_cache()

    # 2. MetricTrail with locked per-video intrinsics K (skips SharedK!)
    print(f"[{cname}] Stage 2/4: MetricTrail (locked K fx={cal['locked_intrinsics']['fx']})...", flush=True)
    vipe_dir = args.project / "vipe"
    mt_out = out_dir / "metrictrail"
    K = cal["locked_intrinsics"]
    k_str = f"{{fx:{K['fx']},fy:{K['fy']},cx:{K['cx']},cy:{K['cy']}}}"
    subprocess.run([
        str(vipe_dir / ".venv/bin/python"), "run.py",
        "pipeline=metrictrail",
        f"streams.base_path={mp4_in}",
        f"pipeline.optional.intrinsics={k_str}",
        f"pipeline.output.path={mt_out}",
    ], cwd=str(vipe_dir), check=True)

    pose_npz = mt_out / "pose" / f"{mp4_in.stem}.npz"
    intr_npz = mt_out / "intrinsics" / f"{mp4_in.stem}.npz"

    # 3. Pose-Conditioned MapAnything (full-res 1.5 cm PLY)
    print(f"[{cname}] Stage 3/4: Pose-Conditioned MapAnything...", flush=True)
    ply_path = out_dir / f"{cname}_mapanything.ply"
    subprocess.run([
        str(args.project / "env-mapanything/bin/python"),
        str(args.project / "scripts/run-mapanything-metrictrail.py"),
        "--video", str(mp4_in),
        "--pose-npz", str(pose_npz),
        "--intrinsics-npz", str(intr_npz),
        "--out-ply", str(ply_path),
        "--frame-stride", "3",
        "--window-size", "24",
        "--window-stride", "16",
        "--max-depth", "15.0",
        "--conf-percentile", "35.0",
        "--outlier-grid", "0.05",
        "--outlier-min-pts", "4",
        "--voxel-size", str(args.voxel_size),
    ], check=True)

    # 4. Gravity-Aligned 5 cm BEV + Flip-Avg DINOv3 (32-D PCA) + QC gate (runs in vipe venv which has DINOv3)
    print(f"[{cname}] Stage 4/4: 5 cm BEV + Flip-Avg DINOv3 + QC gate...", flush=True)
    np.savez(out_dir / "geocalib_gravity_cam.npz", idxs=idxs_gc, g_cam=g_cam)

    # Run BEV + DINOv3 + QC helper using vipe/.venv/bin/python
    helper = f"""
import importlib.util, json, numpy as np, torch
from pathlib import Path
spec = importlib.util.spec_from_file_location("d3", "{args.project}/scripts/extract-dinov3-bev.py")
d3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(d3)

poses = np.load("{pose_npz}")["data"].astype(np.float64)
gc = np.load("{out_dir}/geocalib_gravity_cam.npz")
idxs, g_cam = gc["idxs"], gc["g_cam"]
valid_idx = idxs < len(poses)
g_w = np.einsum("nij,nj->ni", poses[idxs[valid_idx], :3, :3], g_cam[valid_idx])
g_w /= np.linalg.norm(g_w, axis=1, keepdims=True) + 1e-9
mu = np.median(g_w, axis=0); mu /= np.linalg.norm(mu) + 1e-9
for _ in range(20):
    w = 1.0 / np.linalg.norm(g_w - mu[None], axis=1).clip(min=1e-4)
    mu = (w[:, None] * g_w).sum(axis=0); mu /= np.linalg.norm(mu) + 1e-9
g_disp = float(np.median(np.degrees(np.arccos(np.clip(g_w @ mu, -1.0, 1.0)))))

pts, rgb = d3.load_ply(Path("{ply_path}"))
cam_pos = poses[:, :3, 3]
R_align = d3.build_gravity_frame(cam_pos, mu)
p0 = cam_pos[0].copy()
pts_g = ((pts.astype(np.float64) - p0) @ R_align.T).astype(np.float32)
cam_g = (cam_pos - p0) @ R_align.T
z_gnd, h_cam = d3.estimate_ground_contact(pts_g, cam_g)
bev = d3.rasterize_bev(pts_g, rgb, cam_g, z_gnd, res={args.bev_res})

# Save compact 5 cm global BEV geometry + RGB tile
np.savez_compressed(
    "{out_dir}/bev_5cm_geom_rgb.npz",
    xmin=bev["xmin"], ymin=bev["ymin"], res=bev["res"],
    R_align=R_align.astype(np.float64), p0=p0.astype(np.float64), g_world_up=mu.astype(np.float64),
    cam_g=cam_g.astype(np.float32), z_gnd_traj=z_gnd.astype(np.float32),
    z_ground=np.nan_to_num(bev["z_ground"], nan=0.0).astype(np.float16),
    obstacle_height=np.nan_to_num(bev["obstacle_height"], nan=0.0).astype(np.float16),
    z_roughness=np.nan_to_num(bev["z_roughness"], nan=0.0).astype(np.float16),
    slope_deg=np.nan_to_num(bev["slope_deg"], nan=0.0).astype(np.float16),
    rgb=bev["rgb"], observed=bev["observed"],
)

# Flip-averaged DINOv3 (ViT-S/16) -> 5 cm BEV -> 32-D PCA (fp16)
ckpt = Path("{args.project}/torch-cache/hub/checkpoints/dinov3_vits16_pretrain_lvd1689m-08c60483.pth")
backbone = d3.load_dinov3_vits16(ckpt, "cuda")
iy, ix, feats, vf = d3.project_dinov3_to_bev(backbone, Path("{mp4_in}"), poses, {K['fx']}, bev, R_align, p0, "cuda", stride=5)
valid_f = feats[vf]
mean_f = valid_f.mean(axis=0, keepdims=True)
_, _, Vt = np.linalg.svd(valid_f[::4] - mean_f, full_matrices=False)
W32 = Vt[:32].T
proj32 = ((valid_f - mean_f) @ W32).astype(np.float16)
np.savez_compressed(
    "{out_dir}/bev_5cm_dinov3_pca32.npz",
    iy=iy[vf].astype(np.uint16), ix=ix[vf].astype(np.uint16),
    feats_pca32=proj32, pca_mean=mean_f.astype(np.float32), pca_components=W32.astype(np.float32),
)

# Compute QC metrics
steps = np.linalg.norm(np.diff(cam_pos, axis=0), axis=1)
speeds = steps * {fps}
med_speed = float(np.median(speeds))
valid_pose_ratio = float(np.all(np.isfinite(poses.reshape(len(poses), -1)), axis=1).mean())
obs_m2 = float(bev["observed"].sum() * ({args.bev_res} ** 2))
passed = (
    valid_pose_ratio >= 0.98
    and 0.85 <= h_cam <= 2.20
    and 0.45 <= med_speed <= 2.80
    and len(pts) >= 2_000_000
    and obs_m2 >= 200.0
    and g_disp <= 18.0
)
qc = {{
    "chunk_name": "{cname}",
    "video_name": "{manifest['video_name']}",
    "is_fisheye_rectified": {bool(cal['is_fisheye'])},
    "locked_fx": {K['fx']},
    "num_frames": int(len(poses)),
    "valid_pose_ratio": round(valid_pose_ratio, 4),
    "path_length_m": round(float(steps.sum()), 2),
    "median_speed_mps": round(med_speed, 3),
    "h_cam_m": round(float(h_cam), 3),
    "trail_delta_z_m": round(float(z_gnd[-1] - z_gnd[0]), 2),
    "gravity_dispersion_deg": round(g_disp, 2),
    "num_points": int(len(pts)),
    "bev_observed_m2": round(obs_m2, 1),
    "dinov3_coverage_pct": round(float(vf.mean() * 100.0), 1),
    "pass": bool(passed),
}}
Path("{qc_path}").write_text(json.dumps(qc, indent=2))
print(json.dumps(qc, indent=2), flush=True)
"""
    subprocess.run([str(vipe_dir / ".venv/bin/python"), "-c", helper], check=True)
    if mp4_in != src_mp4 and mp4_in.exists():
        mp4_in.unlink()
    print(f"[{cname}] Completed in {time.time()-t_start:.1f}s -> {qc_path}", flush=True)


if __name__ == "__main__":
    main()
