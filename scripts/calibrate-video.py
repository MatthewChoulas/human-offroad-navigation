"""Stage A (once per video on 1 GPU):
  1. Select 2 clean moving chunks from manifest.json (separated in time) + 1 backup.
  2. Run GeoCalib (simple_divisional) on both chunks to detect fisheye distortion (|k1| > 0.05).
     If fisheye, undistort calibration chunks to clean rectilinear pinhole using GeoCalib.
  3. Run MetricTrail SharedK on the 2 chunks and verify fx agrees within 5%
     (falls back to 3rd chunk if needed).
  4. Write locked per-video intrinsics + fisheye parameters to video_calibration.json.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def select_calibration_chunks(manifest: dict, n_select: int = 3) -> list[dict]:
    """Pick up to 3 well-spaced chunks with healthy walking motion."""
    chunks = manifest["chunks"]
    if len(chunks) <= n_select:
        return chunks
    # Filter to chunks with healthy optical flow (middle 60% of flow distribution)
    flows = np.array([c["median_flow_px"] for c in chunks])
    lo, hi = np.percentile(flows, [20, 85])
    good = [c for c in chunks if lo <= c["median_flow_px"] <= hi]
    if len(good) < n_select:
        good = chunks
    # Pick evenly spaced indices (e.g. ~20%, ~75%, ~50% of video)
    order = [0.20, 0.75, 0.50]
    chosen = []
    used = set()
    for frac in order[:n_select]:
        idx = int(round(frac * (len(good) - 1)))
        while idx in used and idx + 1 < len(good):
            idx += 1
        used.add(idx)
        chosen.append(good[idx])
    return chosen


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
    return torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0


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


def undistort_video_with_geocalib(in_mp4: Path, out_mp4: Path, cam_single, device: str, fps: float = 10.0):
    """Undistort all frames of in_mp4 on GPU using GeoCalib's SimpleDivisional camera."""
    W, H = int(cam_single.size[0, 0].item()), int(cam_single.size[0, 1].item())
    x, y = torch.meshgrid(torch.arange(0, W), torch.arange(0, H), indexing="xy")
    coords = torch.stack((x, y), dim=-1).reshape(-1, 2).to(device).to(cam_single.dtype)
    p3d, _ = cam_single.pinhole().image2world(coords)
    p2d, _ = cam_single.world2image(p3d)
    grid = torch.stack((p2d[..., 0].reshape(1, H, W), p2d[..., 1].reshape(1, H, W)), dim=-1)
    grid = 2.0 * grid / torch.tensor([W - 1, H - 1], device=device, dtype=grid.dtype) - 1.0

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = _find_ffmpeg()
    enc = None
    writer = None
    if ffmpeg_exe:
        enc = subprocess.Popen([
            ffmpeg_exe, "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", f"{fps}", "-i", "-",
            "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4),
        ], stdin=subprocess.PIPE)
    else:
        writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (W, H))

    cap = cv2.VideoCapture(str(in_mp4))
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


def run_metrictrail_sharedk(vipe_dir: Path, mp4_path: Path, out_dir: Path, img_w: int) -> float:
    """Run MetricTrail uncalibrated SharedK on one chunk and return full-res fx."""
    vipe_py = vipe_dir / ".venv/bin/python"
    cmd = [
        str(vipe_py), "run.py",
        "pipeline=metrictrail",
        f"streams.base_path={mp4_path}",
        f"pipeline.output.path={out_dir}",
    ]
    subprocess.run(cmd, cwd=str(vipe_dir), check=True)
    intr_npz = out_dir / "intrinsics" / f"{mp4_path.stem}.npz"
    k_504 = np.load(intr_npz)["data"][0]
    fx_full = float(k_504[0] / (504.0 / float(img_w)))
    return fx_full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video-dir", type=Path, required=True, help="Preprocessed video dir containing manifest.json & clips/")
    ap.add_argument("--project", type=Path, required=True, help="Nexus project root (contains vipe/, torch-cache/, etc.)")
    ap.add_argument("--fisheye-k1-thresh", type=float, default=0.05)
    ap.add_argument("--fx-agree-pct", type=float, default=5.0)
    args = ap.parse_args()

    manifest = json.loads((args.video_dir / "manifest.json").read_text())
    W, H = int(manifest["width"]), int(manifest["height"])
    fps = float(manifest.get("out_fps", 10.0))
    cal_chunks = select_calibration_chunks(manifest, n_select=3)
    print(f"Selected calibration chunks: {[c['chunk_name'] for c in cal_chunks]}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    from geocalib import GeoCalib
    gc_model = GeoCalib(weights="distorted").to(device).eval()

    # Step 1: Run GeoCalib simple_divisional jointly on frames from the first 2 calibration chunks
    t0 = time.time()
    imgs_list = [sample_frames_tensor(args.video_dir / c["mp4_relpath"], n_frames=16) for c in cal_chunks[:2]]
    imgs_all = torch.cat(imgs_list, dim=0).to(device)
    with torch.no_grad():
        res = gc_model.calibrate(imgs_all, camera_model="simple_divisional", shared_intrinsics=True)
    cam_gc = res["camera"]
    fx_gc = float(cam_gc.f[0, 0].item())
    k1_gc = float(cam_gc.k1[0].item())
    is_fisheye = abs(k1_gc) > args.fisheye_k1_thresh
    print(f"GeoCalib ({time.time()-t0:.1f}s): fx={fx_gc:.2f}, k1={k1_gc:+.4f} -> is_fisheye={is_fisheye}", flush=True)

    # Free GPU memory before launching MetricTrail subprocesses
    cam_single_cpu = cam_gc[0:1].cpu()
    del gc_model, imgs_all, res
    torch.cuda.empty_cache()

    # Step 2: Run MetricTrail SharedK on 2 chunks (rectifying first if fisheye)
    vipe_dir = args.project / "vipe"
    cal_work = args.video_dir / "calibration_work"
    cal_work.mkdir(parents=True, exist_ok=True)

    fx_estimates = []
    for ch in cal_chunks[:2]:
        src_mp4 = args.video_dir / ch["mp4_relpath"]
        if is_fisheye:
            rect_mp4 = args.video_dir / "clips_rect" / f"{ch['chunk_name']}.mp4"
            if not rect_mp4.exists():
                print(f"Undistorting calibration chunk {ch['chunk_name']}...", flush=True)
                undistort_video_with_geocalib(src_mp4, rect_mp4, cam_single_cpu.to(device), device, fps=fps)
            mp4_in = rect_mp4
        else:
            mp4_in = src_mp4

        fx_i = run_metrictrail_sharedk(vipe_dir, mp4_in, cal_work / ch["chunk_name"], W)
        fx_estimates.append((ch["chunk_name"], fx_i))
        print(f"  SharedK [{ch['chunk_name']}]: fx = {fx_i:.2f} px", flush=True)

    # Check 5% agreement; if > 5%, run 3rd backup chunk and take closest pair
    diff_pct = abs(fx_estimates[0][1] - fx_estimates[1][1]) / (0.5 * (fx_estimates[0][1] + fx_estimates[1][1])) * 100.0
    if diff_pct > args.fx_agree_pct and len(cal_chunks) >= 3:
        print(f"  WARNING: 2-chunk SharedK diff = {diff_pct:.2f}% > {args.fx_agree_pct}%; running 3rd chunk...", flush=True)
        ch = cal_chunks[2]
        src_mp4 = args.video_dir / ch["mp4_relpath"]
        mp4_in = src_mp4
        if is_fisheye:
            rect_mp4 = args.video_dir / "clips_rect" / f"{ch['chunk_name']}.mp4"
            undistort_video_with_geocalib(src_mp4, rect_mp4, cam_single_cpu.to(device), device, fps=fps)
            mp4_in = rect_mp4
        fx_3 = run_metrictrail_sharedk(vipe_dir, mp4_in, cal_work / ch["chunk_name"], W)
        fx_estimates.append((ch["chunk_name"], fx_3))
        print(f"  SharedK [{ch['chunk_name']}]: fx = {fx_3:.2f} px", flush=True)
        # Pick the closest pair among the 3
        pairs = [(0, 1), (0, 2), (1, 2)]
        best_p = min(pairs, key=lambda p: abs(fx_estimates[p[0]][1] - fx_estimates[p[1]][1]))
        vals = [fx_estimates[best_p[0]][1], fx_estimates[best_p[1]][1]]
        diff_pct = abs(vals[0] - vals[1]) / (0.5 * (vals[0] + vals[1])) * 100.0
        locked_fx = float(np.mean(vals))
    else:
        locked_fx = float(np.mean([v for _, v in fx_estimates]))

    cal_out = {
        "video_name": manifest["video_name"],
        "width": W,
        "height": H,
        "is_fisheye": bool(is_fisheye),
        "geocalib_k1": round(k1_gc, 6),
        "geocalib_fx": round(fx_gc, 2),
        "sharedk_chunks": [{"chunk_name": n, "fx": round(v, 2)} for n, v in fx_estimates],
        "sharedk_agreement_pct": round(float(diff_pct), 2),
        "locked_intrinsics": {
            "fx": round(locked_fx, 3),
            "fy": round(locked_fx, 3),
            "cx": round(W / 2.0, 2),
            "cy": round(H / 2.0, 2),
        },
        "calibration_ok": bool(diff_pct <= args.fx_agree_pct * 2.0),
    }
    out_path = args.video_dir / "video_calibration.json"
    out_path.write_text(json.dumps(cal_out, indent=2))
    print(f"\nLocked per-video calibration -> {out_path}:\n{json.dumps(cal_out, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
