"""Benchmark GeoCalib (pinhole, simple_radial, simple_divisional) on:
  1) Oxford Spires blenheim05_600f.mp4 (raw 118 deg fisheye)
  2) RELLIS-3D rellis3d_00000_600f.mp4 (narrow 38 deg telephoto pinhole)
  3) Hiking clip atoSBS5R6Ag_0900_0960_1080p10.mp4 (dense forest trail)
  4) Hiking clip atoSBS5R6Ag_0120_0180_1080p10.mp4 (same hike, 13 min earlier)

Also evaluates world-frame gravity consensus when combined with MetricTrail poses
and saves visual undistortion previews + per-clip gravity/intrinsics NPZs.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from geocalib import GeoCalib


def sample_frames(video_path: Path, n_frames: int = 24):
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = np.linspace(0, max(total - 1, 0), n_frames).round().astype(int)
    frames_rgb = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, bgr = cap.read()
        if not ok:
            raise RuntimeError(f"Failed reading frame {idx} from {video_path}")
        frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    arr = np.stack(frames_rgb, axis=0)  # (N, H, W, 3) uint8
    tensor = torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0
    return idxs, arr, tensor


def compute_world_gravity_consensus(g_cam: np.ndarray, pose_npz: Path, idxs: np.ndarray):
    """Rotate GeoCalib per-frame camera-space UP vectors into MetricTrail world frame.
    Note: GeoCalib's gravity.vec3d points UP (0, -1, 0) for a level OpenCV camera."""
    poses = np.load(pose_npz)["data"].astype(np.float64)
    valid = idxs < len(poses)
    idxs = idxs[valid]
    g_cam = g_cam[valid]
    R = poses[idxs, :3, :3]  # cam2world
    # Rotate each frame's UP vector into world frame
    g_world = np.einsum("nij,nj->ni", R, g_cam)
    g_world /= np.linalg.norm(g_world, axis=1, keepdims=True) + 1e-9

    # Robust geometric median via IRLS (Weiszfeld)
    mu = np.median(g_world, axis=0)
    mu /= np.linalg.norm(mu) + 1e-9
    for _ in range(20):
        d = np.linalg.norm(g_world - mu[None], axis=1).clip(min=1e-4)
        w = 1.0 / d
        mu = (w[:, None] * g_world).sum(axis=0)
        mu /= np.linalg.norm(mu) + 1e-9

    angles_deg = np.degrees(np.arccos(np.clip(g_world @ mu, -1.0, 1.0)))

    # Also compare against naive median(-R[:, :, 1]) (camera -Y axis)
    cam_up = -poses[:, :3, 1]
    cam_up_med = np.median(cam_up, axis=0)
    cam_up_med /= np.linalg.norm(cam_up_med) + 1e-9
    diff_from_cam_y_deg = float(np.degrees(np.arccos(np.clip(mu @ cam_up_med, -1.0, 1.0))))

    return {
        "g_world_up": [round(float(x), 6) for x in mu],
        "median_angular_dispersion_deg": round(float(np.median(angles_deg)), 2),
        "p90_angular_dispersion_deg": round(float(np.percentile(angles_deg, 90)), 2),
        "mean_angular_dispersion_deg": round(float(np.mean(angles_deg)), 2),
        "angle_vs_naive_camera_negY_deg": round(diff_from_cam_y_deg, 2),
        "per_frame_g_world": g_world,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-frames", type=int, default=24)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running GeoCalib tests on {device}...", flush=True)
    m_pin = GeoCalib(weights="pinhole").to(device).eval()
    m_dist = GeoCalib(weights="distorted").to(device).eval()

    clips = [
        {
            "name": "oxford_blenheim05_raw_fisheye",
            "video": args.project / "data/blenheim05_600f.mp4",
            "pose_npz": args.project / "vipe_results/blenheim05_600f/pose/blenheim05_600f.npz",
            "gt_fx": 698.17,
            "note": "1440x1080 raw 118-deg equidistant fisheye",
        },
        {
            "name": "rellis3d_00000_telephoto",
            "video": args.project / "data/rellis3d_00000_600f.mp4",
            "pose_npz": args.project / "vipe_results/rellis3d_00000_600f_calib/pose/rellis3d_00000_600f.npz",
            "gt_fx": 2813.64,
            "note": "1920x1200 narrow 38-deg pinhole",
        },
        {
            "name": "hiking_0900_0960",
            "video": args.project / "data/atoSBS5R6Ag_0900_0960_1080p10.mp4",
            "pose_npz": args.project / "vipe_results/atoSBS5R6Ag_0900_0960_1080p10/pose/atoSBS5R6Ag_0900_0960_1080p10.npz",
            "gt_fx": None,
            "note": "1920x1080 YouTube forest hike (SharedK fx=801.4)",
        },
        {
            "name": "hiking_0120_0180",
            "video": args.project / "data/atoSBS5R6Ag_0120_0180_1080p10.mp4",
            "pose_npz": args.project / "vipe_results/atoSBS5R6Ag_0120_0180_1080p10/pose/atoSBS5R6Ag_0120_0180_1080p10.npz",
            "gt_fx": None,
            "note": "1920x1080 YouTube forest hike 13m earlier (SharedK fx=802.1)",
        },
    ]

    summary = {}
    for c in clips:
        print(f"\n=== {c['name']} ({c['note']}) ===", flush=True)
        idxs, arr_rgb, imgs = sample_frames(c["video"], args.n_frames)
        imgs_gpu = imgs.to(device)
        H, W = arr_rgb.shape[1], arr_rgb.shape[2]
        clip_res = {"width": W, "height": H, "gt_fx": c["gt_fx"], "note": c["note"], "models": {}}

        for label, model, cam_model in [
            ("pinhole", m_pin, "pinhole"),
            ("simple_radial", m_dist, "simple_radial"),
            ("simple_divisional", m_dist, "simple_divisional"),
        ]:
            t0 = time.time()
            res = model.calibrate(imgs_gpu, camera_model=cam_model, shared_intrinsics=True)
            dt = time.time() - t0
            cam = res["camera"]
            grav = res["gravity"]

            fx = float(cam.f[0, 0].item())
            fy = float(cam.f[0, 1].item())
            k1 = float(cam.k1[0].item()) if hasattr(cam, "k1") else 0.0
            vfov_deg = float(np.degrees(cam.vfov[0].item()))
            hfov_deg = float(np.degrees(2.0 * np.arctan(W / (2.0 * fx))))
            rolls = np.degrees(grav.roll.cpu().numpy())
            pitches = np.degrees(grav.pitch.cpu().numpy())
            g_cam = grav.vec3d.cpu().numpy()  # (N, 3)

            entry = {
                "runtime_s": round(dt, 2),
                "fx": round(fx, 2),
                "fy": round(fy, 2),
                "k1": round(k1, 5),
                "hfov_deg": round(hfov_deg, 2),
                "vfov_deg": round(vfov_deg, 2),
                "focal_uncertainty_px": round(float(res["focal_uncertainty"][0].item()), 2),
                "roll_median_deg": round(float(np.median(rolls)), 2),
                "pitch_median_deg": round(float(np.median(pitches)), 2),
                "pitch_iqr_deg": round(float(np.percentile(pitches, 75) - np.percentile(pitches, 25)), 2),
            }
            if c["gt_fx"] is not None:
                entry["fx_error_pct"] = round(abs(fx - c["gt_fx"]) / c["gt_fx"] * 100.0, 2)

            if c["pose_npz"].exists():
                cons = compute_world_gravity_consensus(g_cam, c["pose_npz"], idxs)
                per_frame_gw = cons.pop("per_frame_g_world")
                entry["world_gravity_consensus"] = cons
                if label == "simple_divisional":
                    np.savez(
                        args.out_dir / f"{c['name']}_geocalib.npz",
                        idxs=idxs,
                        fx=fx,
                        fy=fy,
                        k1=k1,
                        g_cam=g_cam,
                        g_world_up=np.array(cons["g_world_up"], dtype=np.float64),
                        per_frame_g_world=per_frame_gw,
                        rolls_deg=rolls,
                        pitches_deg=pitches,
                    )

            clip_res["models"][label] = entry
            print(f"  [{label:17s}] fx={fx:7.1f}  k1={k1:+.4f}  hfov={hfov_deg:5.1f}°  "
                  f"pitch={np.median(pitches):+5.1f}°  roll={np.median(rolls):+5.1f}°  "
                  f"world_g_disp={entry.get('world_gravity_consensus', {}).get('median_angular_dispersion_deg', 'N/A')}°  ({dt:.2f}s)",
                  flush=True)

            # Save undistortion preview for simple_divisional
            if label == "simple_divisional":
                mid = len(imgs_gpu) // 2
                undist = cam[mid : mid + 1].undistort_image(imgs_gpu[mid : mid + 1])
                orig_bgr = cv2.cvtColor(arr_rgb[mid], cv2.COLOR_RGB2BGR)
                und_rgb = (undist[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
                und_bgr = cv2.cvtColor(und_rgb, cv2.COLOR_RGB2BGR)
                pw, ph = 640, int(round(640 * H / W))
                p1 = cv2.resize(orig_bgr, (pw, ph))
                p2 = cv2.resize(und_bgr, (pw, ph))
                for p, txt in [(p1, f"Original ({c['name']})"), (p2, f"GeoCalib Undistorted (fx={fx:.1f}, k1={k1:+.3f})")]:
                    p[:32] = (p[:32] * 0.25).astype(np.uint8)
                    cv2.putText(p, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.imwrite(str(args.out_dir / f"undistort_preview_{c['name']}.jpg"), np.hstack((p1, p2)))

        summary[c["name"]] = clip_res

    out_json = args.out_dir / "geocalib_benchmark.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {out_json}", flush=True)


if __name__ == "__main__":
    main()
