"""Evaluate uncalibrated RGB-only MetricTrail + Pose-Conditioned MapAnything
on Oxford Spires (2024-03-14-blenheim-palace-05, 600 frames, 92 deg wide-angle cam0)
against cm-accurate GT poses and mm-accurate Leica TLS map."""
import importlib.util
import json
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from scipy.ndimage import gaussian_filter1d

spec = importlib.util.spec_from_file_location("ev", "scripts/evaluate-rellis3d.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def main():
    base = Path("data/oxford_spires/blenheim05")
    out_dir = base / "benchmark"
    out_dir.mkdir(parents=True, exist_ok=True)

    gt_poses = np.load(base / "gt_cam0_poses.npy")  # (600, 4, 4)
    gt_xyz, gt_rgb = ev.load_ply_xyz_rgb(base / "gt_tls_frustum.ply")
    cam0_cfg = yaml.safe_load(open("data/oxford_spires/cam0.yaml"))
    K_gt = np.array(cam0_cfg["camera_matrix"]["data"]).reshape(3, 3)
    fx_gt, fy_gt, cx_gt, cy_gt = K_gt[0, 0], K_gt[1, 1], K_gt[0, 2], K_gt[1, 2]

    mt_poses = np.load(out_dir / "metrictrail/pose/blenheim05_600f.npz")["data"].astype(np.float64)
    mt_k = np.load(out_dir / "metrictrail/intrinsics/blenheim05_600f.npz")["data"][0]
    mt_fx_1440 = float(mt_k[0] / (504.0 / 1440.0))
    ma_xyz, ma_rgb = ev.load_ply_xyz_rgb(out_dir / "mapanything/blenheim05_600f_mapanything.ply")

    pm, se3_tf, sim3_tf, est_se3, est_sim3, err_se3, err_sim3 = ev.compute_pose_metrics(mt_poses, gt_poses)
    pm["calibrated_fx_1440px"] = round(mt_fx_1440, 2)
    pm["gt_fx_1440px"] = round(float(fx_gt), 2)
    pm["focal_error_pct"] = round(abs(mt_fx_1440 - fx_gt) / fx_gt * 100.0, 2)

    print("Computing overlap-restricted Leica TLS accuracy (note: gt_cloud_merged only covers courtyard Y < 0)...", flush=True)
    # Check spatial overlap strictly within 1m of the partial TLS bounding box
    from scipy.spatial import cKDTree
    def eval_overlap_pc(est_xyz, gt_pts, s, R, t):
        pts = (s * (est_xyz @ R.T) + t).astype(np.float32)
        in_box = (
            (pts[:, 0] >= gt_pts[:, 0].min() - 1.0) & (pts[:, 0] <= gt_pts[:, 0].max() + 1.0) &
            (pts[:, 1] >= gt_pts[:, 1].min() - 1.0) & (pts[:, 1] <= gt_pts[:, 1].max() + 1.0)
        )
        sub_est = pts[in_box]
        res = {"overlap_est_points": int(len(sub_est)), "gt_frustum_points": int(len(gt_pts))}
        if len(sub_est) > 1000 and len(gt_pts) > 1000:
            t_gt = cKDTree(gt_pts)
            d_e2g, _ = t_gt.query(sub_est, workers=-1)
            # Only compare against GT points actually observed near the trajectory start (within 10m of est)
            t_est = cKDTree(sub_est)
            d_g2e, _ = t_est.query(gt_pts, workers=-1)
            res.update({
                "accuracy_median_m": round(float(np.median(d_e2g)), 3),
                "accuracy_mean_m": round(float(np.mean(d_e2g)), 3),
                "completeness_median_m": round(float(np.median(d_g2e)), 3),
                "fscore_50cm_pct": round(float(2 * (d_e2g < 0.5).mean() * (d_g2e < 0.5).mean() / ((d_e2g < 0.5).mean() + (d_g2e < 0.5).mean() + 1e-9) * 100), 1),
            })
        return res, pts

    pc_se3, pts_se3 = eval_overlap_pc(ma_xyz, gt_xyz, *se3_tf)
    pc_sim3, pts_sim3 = eval_overlap_pc(ma_xyz, gt_xyz, *sim3_tf)

    report = {
        "dataset": "Oxford Spires 2024-03-14-blenheim-palace-05 (cam0, 92 deg HFOV, 600f @ 10Hz)",
        "mode": "Uncalibrated RGB-only MetricTrail + Pose-Conditioned MapAnything",
        "odometry": pm,
        "pointcloud_count": int(len(ma_xyz)),
        "partial_tls_overlap_se3": pc_se3,
        "partial_tls_overlap_sim3": pc_sim3,
    }
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)

    # ---- 4-panel BEV & Error Figure ----
    fig, axes = plt.subplots(2, 2, figsize=(15, 13), dpi=160)
    gt_xy = gt_poses[:, :2, 3]
    ts = np.arange(600) / 10.0

    ax = axes[0, 0]
    ax.plot(gt_xy[:, 0], gt_xy[:, 1], "k--", lw=2.5, label=f"GT Trajectory ({pm['gt_path_length_m']:.1f} m)")
    ax.plot(est_se3[:, 0, 3], est_se3[:, 1, 3], color="#16a34a", lw=2.2, label=f"Uncalibrated MT SE(3) (ATE {pm['se3_ate_rmse_m']:.2f} m)")
    ax.plot(est_sim3[:, 0, 3], est_sim3[:, 1, 3], color="#2563eb", lw=1.8, ls=":", label=f"Sim(3) (s={pm['sim3_scale_factor_to_gt']:.3f}x, ATE {pm['sim3_ate_rmse_m']:.2f} m)")
    ax.set_title(f"Bird's-Eye Odometry (fx est={mt_fx_1440:.1f} vs GT={fx_gt:.1f}, err={pm['focal_error_pct']:.1f}%)", fontsize=12, fontweight="bold")
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.axis("equal"); ax.grid(alpha=0.3); ax.legend(fontsize=9)

    ax = axes[0, 1]
    ax.plot(ts, err_se3, color="#16a34a", lw=2.0, label=f"SE(3) Native Metric (RMSE {pm['se3_ate_rmse_m']:.2f} m)")
    ax.plot(ts, err_sim3, color="#2563eb", lw=1.8, ls="--", label=f"Sim(3) Scale-Aligned (RMSE {pm['sim3_ate_rmse_m']:.2f} m)")
    ax.set_title("Per-Frame 3D Position Error Over Time", fontsize=12, fontweight="bold")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("3D Error (m)"); ax.grid(alpha=0.3); ax.legend(fontsize=9)

    # Full reconstructed RGB BEV & Elevation BEV aligned by native SE(3)
    st = max(1, len(pts_se3) // 300000)
    sub_p = pts_se3[::st]
    sub_c = ma_rgb[::st] / 255.0
    # Clip extreme outlier points for clean BEV bounds
    xlo, xhi = np.percentile(gt_xy[:, 0], [0, 100]) + np.array([-20, 20])
    ylo, yhi = np.percentile(gt_xy[:, 1], [0, 100]) + np.array([-15, 15])
    in_view = (sub_p[:, 0] >= xlo) & (sub_p[:, 0] <= xhi) & (sub_p[:, 1] >= ylo) & (sub_p[:, 1] <= yhi)
    sub_p = sub_p[in_view]
    sub_c = sub_c[in_view]
    # Sort by Z ascending so top-down view shows upper surfaces naturally (or low ground first)
    order = np.argsort(sub_p[:, 2])
    sub_p, sub_c = sub_p[order], sub_c[order]

    ax = axes[1, 0]
    ax.scatter(sub_p[:, 0], sub_p[:, 1], c=sub_c, s=0.4, alpha=0.9, linewidths=0)
    ax.plot(gt_xy[:, 0], gt_xy[:, 1], "w--", lw=1.8, label="GT Path")
    ax.plot(est_se3[:, 0, 3], est_se3[:, 1, 3], c="#00e5ff", lw=1.8, label="Uncal MT SE(3)")
    ax.set_title(f"Uncalibrated MT + MapAnything RGB BEV ({len(ma_xyz)/1e6:.2f}M pts)", fontsize=12, fontweight="bold")
    ax.set_xlim(xlo, xhi); ax.set_ylim(ylo, yhi); ax.set_aspect("equal"); ax.set_facecolor("#111"); ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.legend(fontsize=9)

    ax = axes[1, 1]
    z_rel = sub_p[:, 2] - np.median(gt_poses[:, 2, 3])
    sc = ax.scatter(sub_p[:, 0], sub_p[:, 1], c=np.clip(z_rel, -3.0, 6.0), cmap="viridis", s=0.4, vmin=-3.0, vmax=6.0, linewidths=0)
    ax.plot(gt_xy[:, 0], gt_xy[:, 1], "w--", lw=1.8, label="GT Path")
    ax.plot(est_se3[:, 0, 3], est_se3[:, 1, 3], c="#ff40c0", lw=1.8, label="Uncal MT SE(3)")
    ax.set_title(f"Native SE(3) Elevation BEV (Scale {pm['sim3_scale_factor_to_gt']:.3f}x, Drift {pm['scale_drift_h2_over_h1']:.3f}x)", fontsize=11.5, fontweight="bold")
    ax.set_xlim(xlo, xhi); ax.set_ylim(ylo, yhi); ax.set_aspect("equal"); ax.set_facecolor("#111"); ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.legend(fontsize=9)
    plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label="Height rel. to camera median (m)")

    fig.suptitle("Oxford Spires blenheim-palace-05 (92° Wide-Angle, Uncalibrated RGB-Only)", fontsize=15, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_dir / "oxford_benchmark_comparison.png", dpi=160)
    plt.close(fig)
    print(f"Saved {out_dir / 'oxford_benchmark_comparison.png'}", flush=True)

    # ---- 2-Way Synchronized Video (Original cam0 | Uncalibrated MetricTrail + MapAnything) ----
    print("Rendering 2-way comparison video (600 frames @ 10 fps)...", flush=True)
    lib = ev.compile_renderer()
    W, H = 720, 540
    sx, sy = W / 1440.0, H / 1080.0
    ma_bgr = np.ascontiguousarray(ma_rgb[:, ::-1], dtype=np.uint8)
    mt_path = np.ascontiguousarray(gaussian_filter1d(mt_poses[:, :3, 3], sigma=1.5, axis=0, mode="nearest"), dtype=np.float32)

    cap = cv2.VideoCapture("data/oxford_spires/blenheim05_600f.mp4")
    vid_path = out_dir / "oxford_blenheim05_2way.mp4"
    enc = subprocess.Popen([
        imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W*2}x{H}", "-r", "10", "-i", "-",
        "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(vid_path)
    ], stdin=subprocess.PIPE)

    buf_ma = np.empty((H, W, 3), dtype=np.uint8)
    for i in range(600):
        ok, im_src = cap.read()
        assert ok
        p1 = cv2.resize(im_src, (W, H), interpolation=cv2.INTER_AREA)

        def w2c(pose):
            R = pose[:3, :3].astype(np.float32)
            c = pose[:3, 3].astype(np.float32)
            return np.ascontiguousarray(np.column_stack((R.T, -R.T @ c)), dtype=np.float32)

        m_mt = w2c(mt_poses[i])
        lib.render_view(ma_xyz.ctypes.data, ma_bgr.ctypes.data, len(ma_xyz), mt_path.ctypes.data, len(mt_path), 80, 240, 120, m_mt.ctypes.data, W, H, float(mt_fx_1440*sx), float(mt_fx_1440*sy), W*0.5, H*0.5, 2, buf_ma.ctypes.data)
        p2 = buf_ma.copy()
        for panel, text, col in [
            (p1, f"Oxford Spires cam0 (92 deg, GT fx={fx_gt:.0f})  {i/10:.1f}s", (255, 255, 255)),
            (p2, f"Uncal MT+MapAnything (fx={mt_fx_1440:.0f}, SE3 ATE {pm['se3_ate_rmse_m']:.2f}m)", (120, 245, 140)),
        ]:
            panel[:36, :] = (panel[:36, :] * 0.25).astype(np.uint8)
            cv2.putText(panel, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.56, col, 2, cv2.LINE_AA)
        canvas = np.hstack((p1, p2))
        canvas[:, W-1:W+1] = 220
        enc.stdin.write(canvas.tobytes())
        if i == 200:
            cv2.imwrite("/home/matthew/.gemini/antigravity/brain/4a4adec2-8f70-4996-ba41-9517d7090625/scratch/oxford_2way_200.jpg", canvas)
    enc.stdin.close()
    assert enc.wait() == 0
    print(f"Saved {vid_path} ({vid_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
