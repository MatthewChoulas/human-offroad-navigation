"""Render side-by-side QC-labeled verification videos (Original | Reconstructed 1.5cm MapAnything)
for a representative subset of chunks (default: 15 PASSED + 5 FAILED QC clips).

Outputs clearly named videos:
  PASS_<chunk_name>.mp4   (green QC banner)
  FAIL_<chunk_name>.mp4   (red QC banner with exact fail reason)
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
import numpy as np
from plyfile import PlyData
from scipy.ndimage import gaussian_filter1d


def fail_reasons(qc: dict) -> str:
    reasons = []
    if qc["valid_pose_ratio"] < 0.98:
        reasons.append(f"poses={qc['valid_pose_ratio']*100:.0f}%")
    if qc["h_cam_m"] < 0.85 or qc["h_cam_m"] > 2.20:
        reasons.append(f"h_cam={qc['h_cam_m']:.2f}m")
    if qc["median_speed_mps"] < 0.45 or qc["median_speed_mps"] > 2.80:
        reasons.append(f"speed={qc['median_speed_mps']:.2f}m/s")
    if qc["num_points"] < 2_000_000:
        reasons.append(f"pts={qc['num_points']/1e6:.1f}M")
    if qc["bev_observed_m2"] < 200.0:
        reasons.append(f"area={qc['bev_observed_m2']:.0f}m2")
    if qc["gravity_dispersion_deg"] > 18.0:
        reasons.append(f"grav={qc['gravity_dispersion_deg']:.1f}deg")
    return ", ".join(reasons) if reasons else "unknown"


def render_one_clip(lib, chunk_dir: Path, src_mp4: Path, out_mp4: Path, qc: dict, W: int = 640, H: int = 360):
    cname = qc["chunk_name"]
    ply_path = chunk_dir / f"{cname}_mapanything.ply"
    pose_npz = chunk_dir / "metrictrail/pose" / f"{cname}.npz"

    ply = PlyData.read(str(ply_path))
    v = ply["vertex"]
    xyz = np.ascontiguousarray(np.column_stack((v["x"], v["y"], v["z"])), dtype=np.float32)
    bgr_pts = np.ascontiguousarray(np.column_stack((v["blue"], v["green"], v["red"])), dtype=np.uint8)
    poses = np.load(pose_npz)["data"].astype(np.float64)
    path_smooth = np.ascontiguousarray(gaussian_filter1d(poses[:, :3, 3], sigma=1.5, axis=0, mode="nearest"), dtype=np.float32)

    fx_1920 = float(qc["locked_fx"])
    sx, sy = W / 1920.0, H / 1080.0
    fx_r, fy_r = float(fx_1920 * sx), float(fx_1920 * sy)

    passed = bool(qc["pass"])
    badge_col = (50, 220, 90) if passed else (60, 70, 255)  # BGR green vs red
    if passed:
        label_r = f"PASS QC | spd={qc['median_speed_mps']:.2f}m/s | h={qc['h_cam_m']:.2f}m | {qc['num_points']/1e6:.1f}M pts"
    else:
        label_r = f"FAIL QC ({fail_reasons(qc)}) | {qc['num_points']/1e6:.1f}M pts"

    cap = cv2.VideoCapture(str(src_mp4))
    enc = subprocess.Popen([
        imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W*2}x{H}", "-r", "10", "-i", "-",
        "-c:v", "libx264", "-crf", "20", "-preset", "veryfast",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4),
    ], stdin=subprocess.PIPE)

    buf = np.empty((H, W, 3), dtype=np.uint8)
    n_frames = len(poses)
    for i in range(n_frames):
        ok, im = cap.read()
        if not ok:
            break
        p1 = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)

        R = poses[i, :3, :3].astype(np.float32)
        c = poses[i, :3, 3].astype(np.float32)
        w2c = np.ascontiguousarray(np.column_stack((R.T, -R.T @ c)), dtype=np.float32)
        lib.render_view(
            xyz.ctypes.data, bgr_pts.ctypes.data, len(xyz),
            path_smooth.ctypes.data, len(path_smooth),
            80, 240, 120,
            w2c.ctypes.data, W, H, fx_r, fy_r, W * 0.5, H * 0.5, 2, buf.ctypes.data,
        )
        p2 = buf.copy()

        # Draw dark translucent top headers + pass/fail color bar
        for p, txt, col in [
            (p1, f"{cname}  t={i/10:4.1f}s", (255, 255, 255)),
            (p2, label_r, badge_col),
        ]:
            p[:32] = (p[:32] * 0.25).astype(np.uint8)
            cv2.putText(p, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)
        # Solid 4px color strip on right panel top edge so PASS/FAIL is unmistakable
        p2[:4, :] = badge_col

        canvas = np.hstack((p1, p2))
        canvas[:, W - 1 : W + 1] = 220
        enc.stdin.write(canvas.tobytes())

    cap.release()
    enc.stdin.close()
    assert enc.wait() == 0


def _worker_render(args_tuple):
    k, total, ch, cdir, src_mp4, out_mp4, qc = args_tuple
    spec = importlib.util.spec_from_file_location("ev", "scripts/evaluate-rellis3d.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    lib = ev.compile_renderer()
    t0 = time.time()
    render_one_clip(lib, cdir, src_mp4, out_mp4, qc)
    dt = time.time() - t0
    reason = "OK" if qc["pass"] else fail_reasons(qc)
    line = f"[{k:02d}/{total}] {out_mp4.name} ({out_mp4.stat().st_size/1e6:.1f} MB, {dt:.1f}s) | {reason}"
    print(line, flush=True)
    return line


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recon-dir", type=Path, default=Path("data/reconstructed/atoSBS5R6Ag"))
    ap.add_argument("--clips-dir", type=Path, default=Path("data/chunks/atoSBS5R6Ag/clips"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/reconstructed/atoSBS5R6Ag/qc_videos"))
    ap.add_argument("--total", type=int, default=20)
    ap.add_argument("--n-fail", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Pre-compile C++ renderer once before spawning workers
    spec = importlib.util.spec_from_file_location("ev", "scripts/evaluate-rellis3d.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    ev.compile_renderer()

    manifest = json.loads((args.recon_dir / "manifest.json").read_text())
    passed_list, failed_list = [], []
    for ch in manifest["chunks"]:
        cdir = args.recon_dir / "processed" / ch["chunk_name"]
        qcp = cdir / "qc.json"
        if not qcp.exists():
            continue
        qc = json.loads(qcp.read_text())
        (passed_list if qc["pass"] else failed_list).append((ch, cdir, qc))

    n_f = min(args.n_fail, len(failed_list))
    n_p = min(args.total - n_f, len(passed_list))
    sel_f = [failed_list[i] for i in np.linspace(0, len(failed_list) - 1, n_f).round().astype(int)] if n_f else []
    sel_p = [passed_list[i] for i in np.linspace(0, len(passed_list) - 1, n_p).round().astype(int)] if n_p else []
    selected = sorted(sel_f + sel_p, key=lambda x: x[0]["chunk_idx"])

    print(f"Rendering {len(selected)} side-by-side videos ({len(sel_p)} PASS + {len(sel_f)} FAIL) with {args.workers} workers -> {args.out_dir}", flush=True)
    t_all = time.time()
    jobs = []
    for k, (ch, cdir, qc) in enumerate(selected, 1):
        prefix = "PASS" if qc["pass"] else "FAIL"
        out_mp4 = args.out_dir / f"{prefix}_{ch['chunk_name']}.mp4"
        src_mp4 = args.clips_dir / f"{ch['chunk_name']}.mp4"
        jobs.append((k, len(selected), ch, cdir, src_mp4, out_mp4, qc))

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        index_lines = list(ex.map(_worker_render, jobs))

    (args.out_dir / "qc_videos_index.txt").write_text("\n".join(index_lines) + "\n")
    print(f"\nAll {len(selected)} videos rendered in {time.time()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
