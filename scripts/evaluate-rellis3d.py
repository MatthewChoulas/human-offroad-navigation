"""Quantitative & visual benchmark on RELLIS-3D seq 00000 (600 frames):
Compares MetricTrail + Pose-Conditioned MapAnything vs. MASt3R-SLAM against
ground-truth robot camera poses and 64-channel Ouster LiDAR."""
import ctypes as C
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from plyfile import PlyData
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


CPP_RENDER = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

extern "C" void render_view(const float* xyz, const uint8_t* rgb, int n,
                            const float* path_pts, int n_path,
                            uint8_t pr, uint8_t pg, uint8_t pb,
                            const float* m, int W, int H, float fx, float fy, float cx, float cy,
                            int max_rad, uint8_t* out) {
    const int S = W * H;
    std::vector<float> depth(S, INFINITY);
    std::vector<int> ids(S, -1);

    for (int i = 0; i < n; i++) {
        const float* p = xyz + 3 * i;
        float z = m[8]*p[0] + m[9]*p[1] + m[10]*p[2] + m[11];
        if (z <= 0.1f) continue;
        float x = (m[0]*p[0] + m[1]*p[1] + m[2]*p[2] + m[3]) * fx + cx * z;
        float y = (m[4]*p[0] + m[5]*p[1] + m[6]*p[2] + m[7]) * fy + cy * z;
        if (x < 0 || y < 0 || x >= W * z || y >= H * z) continue;
        int u = int(x / z), v = int(y / z);
        if (u >= W || v >= H) continue;
        int k = v * W + u;
        if (z < depth[k]) { depth[k] = z; ids[k] = i; }
    }

    std::vector<float> splat(S, INFINITY);
    std::memset(out, 20, 3 * S);
    for (int k = 0; k < S; k++) {
        if (ids[k] < 0) continue;
        float z = depth[k];
        int radius = std::clamp(int(std::min((float)max_rad, 0.0035f * fx / z) + 0.5f), 1, max_rad);
        int u0 = k % W, v0 = k / W;
        for (int dy = -radius; dy <= radius; dy++) {
            for (int dx = -radius; dx <= radius; dx++) {
                if (dx*dx + dy*dy > radius*radius) continue;
                int x = u0 + dx, y = v0 + dy;
                if (x < 0 || x >= W || y < 0 || y >= H) continue;
                int j = y * W + x;
                if (z < splat[j]) { splat[j] = z; std::memcpy(out + 3 * j, rgb + 3 * ids[k], 3); }
            }
        }
    }

    constexpr float near_z = 0.25f;
    for (int k = 1; k < n_path; k++) {
        float a[3], b[3];
        for (int j = 0; j < 3; j++) {
            const float* r = m + 4 * j;
            a[j] = r[0]*path_pts[3*(k-1)] + r[1]*path_pts[3*(k-1)+1] + r[2]*path_pts[3*(k-1)+2] + r[3];
            b[j] = r[0]*path_pts[3*k]     + r[1]*path_pts[3*k+1]     + r[2]*path_pts[3*k+2]     + r[3];
        }
        if (a[2] < near_z && b[2] < near_z) continue;
        if (a[2] < near_z || b[2] < near_z) {
            float* low = a[2] < near_z ? a : b;
            float* high = low == a ? b : a;
            float t = (near_z - low[2]) / (high[2] - low[2]);
            for (int j = 0; j < 3; j++) low[j] += t * (high[j] - low[j]);
        }
        float ax = cx + fx * a[0] / a[2], ay = cy + fy * a[1] / a[2];
        float bx = cx + fx * b[0] / b[2], by = cy + fy * b[1] / b[2];
        int steps = std::max(1, (int)std::ceil(std::max(std::fabs(bx - ax), std::fabs(by - ay))));
        if (steps > 4000) continue;
        for (int i = 0; i <= steps; i++) {
            float t = (float)i / steps;
            int x = std::lround(ax + (bx - ax) * t);
            int y = std::lround(ay + (by - ay) * t);
            if (x < -6 || x >= W + 6 || y < -6 || y >= H + 6) continue;
            float z = 1.0f / ((1.0f - t) / a[2] + t / b[2]);
            int radius = std::clamp(int(fx * 0.008f / z + 0.5f), 2, 5);
            for (int dy = -radius; dy <= radius; dy++) {
                for (int dx = -radius; dx <= radius; dx++) {
                    int u = x + dx, v = y + dy;
                    if (u < 0 || v < 0 || u >= W || v >= H || dx*dx + dy*dy > radius*radius) continue;
                    int j = v * W + u;
                    if (z <= splat[j]) {
                        splat[j] = z;
                        out[3 * j]     = pb;
                        out[3 * j + 1] = pg;
                        out[3 * j + 2] = pr;
                    }
                }
            }
        }
    }
}
"""


def compile_renderer():
    tmpdir = Path(tempfile.mkdtemp(prefix="rellis_eval_"))
    cpp, so = tmpdir / "r.cpp", tmpdir / "r.so"
    cpp.write_text(CPP_RENDER)
    subprocess.run(["g++", "-O3", "-march=native", "-shared", "-fPIC", str(cpp), "-o", str(so)], check=True)
    lib = C.CDLL(str(so))
    lib.render_view.argtypes = [
        C.c_void_p, C.c_void_p, C.c_int,
        C.c_void_p, C.c_int, C.c_uint8, C.c_uint8, C.c_uint8,
        C.c_void_p, C.c_int, C.c_int, C.c_float, C.c_float, C.c_float, C.c_float,
        C.c_int, C.c_void_p,
    ]
    lib.render_view.restype = None
    return lib


def umeyama_align(src: np.ndarray, dst: np.ndarray, with_scale: bool = True):
    """Find s, R, t minimizing || s * R @ src_i + t - dst_i ||^2."""
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    X = src - mu_s
    Y = dst - mu_d
    cov = (Y.T @ X) / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    if with_scale:
        var_s = np.sum(X ** 2) / len(src)
        s = float(np.trace(np.diag(D) @ S) / max(var_s, 1e-12))
    else:
        s = 1.0
    t = mu_d - s * (R @ mu_s)
    return s, R, t


def transform_poses(poses: np.ndarray, s: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    out = np.zeros_like(poses)
    out[:, 3, 3] = 1.0
    out[:, :3, :3] = R[None] @ poses[:, :3, :3]
    out[:, :3, 3] = s * (poses[:, :3, 3] @ R.T) + t[None]
    return out


def load_ply_xyz_rgb(path: Path):
    v = PlyData.read(path)["vertex"].data
    xyz = np.ascontiguousarray(np.column_stack([v["x"], v["y"], v["z"]]), dtype=np.float32)
    rgb = np.ascontiguousarray(np.column_stack([v["red"], v["green"], v["blue"]]), dtype=np.uint8)
    return xyz, rgb


def compute_pose_metrics(est: np.ndarray, gt: np.ndarray, delta: int = 10):
    est_t = est[:, :3, 3]
    gt_t = gt[:, :3, 3]

    # SE(3) rigid alignment (true metric scale)
    _, R_se3, t_se3 = umeyama_align(est_t, gt_t, with_scale=False)
    est_se3 = transform_poses(est, 1.0, R_se3, t_se3)
    err_se3 = np.linalg.norm(est_se3[:, :3, 3] - gt_t, axis=1)

    # Sim(3) scale alignment
    s_sim3, R_sim3, t_sim3 = umeyama_align(est_t, gt_t, with_scale=True)
    est_sim3 = transform_poses(est, s_sim3, R_sim3, t_sim3)
    err_sim3 = np.linalg.norm(est_sim3[:, :3, 3] - gt_t, axis=1)

    # Half-sequence scale drift
    s_h1, _, _ = umeyama_align(est_t[:300], gt_t[:300], with_scale=True)
    s_h2, _, _ = umeyama_align(est_t[300:], gt_t[300:], with_scale=True)

    # Relative Pose Error over delta frames (1.0s)
    rpe_t_se3, rpe_t_sim3, rpe_rot = [], [], []
    for i in range(len(gt) - delta):
        d_gt = np.linalg.inv(gt[i]) @ gt[i + delta]
        d_se3 = np.linalg.inv(est_se3[i]) @ est_se3[i + delta]
        d_sim3 = np.linalg.inv(est_sim3[i]) @ est_sim3[i + delta]
        e_se3 = np.linalg.inv(d_gt) @ d_se3
        e_sim3 = np.linalg.inv(d_gt) @ d_sim3
        rpe_t_se3.append(np.linalg.norm(e_se3[:3, 3]))
        rpe_t_sim3.append(np.linalg.norm(e_sim3[:3, 3]))
        rpe_rot.append(np.degrees(Rotation.from_matrix(e_se3[:3, :3]).magnitude()))

    gt_len = float(np.sum(np.linalg.norm(np.diff(gt_t, axis=0), axis=1)))
    est_len = float(np.sum(np.linalg.norm(np.diff(est_t, axis=0), axis=1)))

    metrics = {
        "gt_path_length_m": round(gt_len, 3),
        "est_native_path_length_m": round(est_len, 3),
        "length_ratio": round(est_len / gt_len, 4),
        "sim3_scale_factor_to_gt": round(s_sim3, 4),
        "native_scale_error_pct": round(abs(1.0 / s_sim3 - 1.0) * 100.0, 2),
        "scale_drift_h2_over_h1": round(s_h2 / s_h1, 4),
        "se3_ate_rmse_m": round(float(np.sqrt(np.mean(err_se3 ** 2))), 4),
        "se3_ate_median_m": round(float(np.median(err_se3)), 4),
        "se3_ate_max_m": round(float(np.max(err_se3)), 4),
        "sim3_ate_rmse_m": round(float(np.sqrt(np.mean(err_sim3 ** 2))), 4),
        "sim3_ate_median_m": round(float(np.median(err_sim3)), 4),
        "sim3_ate_max_m": round(float(np.max(err_sim3)), 4),
        "rpe_1s_se3_trans_rmse_m": round(float(np.sqrt(np.mean(np.square(rpe_t_se3)))), 4),
        "rpe_1s_sim3_trans_rmse_m": round(float(np.sqrt(np.mean(np.square(rpe_t_sim3)))), 4),
        "rpe_1s_rot_rmse_deg": round(float(np.sqrt(np.mean(np.square(rpe_rot)))), 4),
    }
    return metrics, (1.0, R_se3, t_se3), (s_sim3, R_sim3, t_sim3), est_se3, est_sim3, err_se3, err_sim3


def compute_pc_metrics(pred_xyz: np.ndarray, gt_xyz: np.ndarray, s: float, R: np.ndarray, t: np.ndarray, max_pts: int = 800000):
    aligned = (s * (pred_xyz.astype(np.float64) @ R.T) + t[None]).astype(np.float32)

    # Crop aligned cloud to GT bounding box (+ 1.5m margin) so distant background sky/horizon doesn't distort accuracy
    lo = gt_xyz.min(axis=0) - 1.5
    hi = gt_xyz.max(axis=0) + 1.5
    in_box = np.all((aligned >= lo) & (aligned <= hi), axis=1)
    cropped = aligned[in_box]

    # Deterministic stride subsample if huge for fast exact KD-tree
    rng = np.random.default_rng(42)
    p_eval = cropped[rng.choice(len(cropped), max_pts, replace=False)] if len(cropped) > max_pts else cropped
    g_eval = gt_xyz[rng.choice(len(gt_xyz), max_pts, replace=False)] if len(gt_xyz) > max_pts else gt_xyz

    tree_gt = cKDTree(g_eval)
    tree_pred = cKDTree(p_eval)
    d_acc, _ = tree_gt.query(p_eval, workers=-1)     # Accuracy: pred -> GT
    d_comp, _ = tree_pred.query(g_eval, workers=-1)  # Completeness: GT -> pred

    def fscore(thr):
        prec = float((d_acc < thr).mean())
        rec = float((d_comp < thr).mean())
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        return round(prec * 100, 2), round(rec * 100, 2), round(f1 * 100, 2)

    p25, r25, f25 = fscore(0.25)
    p50, r50, f50 = fscore(0.50)

    metrics = {
        "pred_points_total": int(len(pred_xyz)),
        "pred_points_in_gt_bbox": int(len(cropped)),
        "accuracy_mean_m": round(float(d_acc.mean()), 4),
        "accuracy_median_m": round(float(np.median(d_acc)), 4),
        "accuracy_p90_m": round(float(np.percentile(d_acc, 90)), 4),
        "completeness_mean_m": round(float(d_comp.mean()), 4),
        "completeness_median_m": round(float(np.median(d_comp)), 4),
        "completeness_p90_m": round(float(np.percentile(d_comp, 90)), 4),
        "chamfer_mean_m": round(float(0.5 * (d_acc.mean() + d_comp.mean())), 4),
        "chamfer_median_m": round(float(0.5 * (np.median(d_acc) + np.median(d_comp))), 4),
        "precision_25cm_pct": p25, "recall_25cm_pct": r25, "fscore_25cm_pct": f25,
        "precision_50cm_pct": p50, "recall_50cm_pct": r50, "fscore_50cm_pct": f50,
    }
    return metrics, p_eval, d_acc


def main():
    out_dir = Path("data/rellis3d/benchmark")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load GT
    gt_poses = np.load("data/rellis3d/gt_00000_600f_cam_poses.npy")  # (600, 4, 4)
    gt_xyz, gt_rgb = load_ply_xyz_rgb(Path("data/rellis3d/gt_00000_600f_lidar_frustum.ply"))
    gt_360_xyz, _ = load_ply_xyz_rgb(Path("data/rellis3d/gt_00000_600f_lidar_360.ply"))
    fx_gt, fy_gt, cx_gt, cy_gt = np.loadtxt("data/rellis3d/Rellis-3D/00000/camera_info.txt")

    # Load MetricTrail + MapAnything
    mt_poses = np.load("data/rellis3d/benchmark/metrictrail/pose/rellis3d_00000_600f.npz")["data"].astype(np.float64)
    mt_k = np.load("data/rellis3d/benchmark/metrictrail/intrinsics/rellis3d_00000_600f.npz")["data"][0]
    mt_fx_1920 = float(mt_k[0] / (504.0 / 1920.0))
    ma_xyz, ma_rgb = load_ply_xyz_rgb(Path("data/rellis3d/benchmark/mapanything/rellis3d_00000_600f_mapanything.ply"))

    # Load MASt3R-SLAM
    ms_raw = np.loadtxt("data/rellis3d/benchmark/mast3r/all-frame-poses.txt")
    ms_poses = np.zeros((len(ms_raw), 4, 4), dtype=np.float64)
    ms_poses[:, 3, 3] = 1.0
    ms_poses[:, :3, 3] = ms_raw[:, 1:4]
    ms_poses[:, :3, :3] = Rotation.from_quat(ms_raw[:, 4:]).as_matrix()
    ms_xyz, ms_rgb = load_ply_xyz_rgb(Path("data/rellis3d/benchmark/mast3r/rellis3d_00000_600f.ply"))

    assert len(gt_poses) == len(mt_poses) == len(ms_poses) == 600

    # Pose metrics
    mt_pm, mt_se3_tf, mt_sim3_tf, mt_se3, mt_sim3, mt_err_se3, mt_err_sim3 = compute_pose_metrics(mt_poses, gt_poses)
    ms_pm, ms_se3_tf, ms_sim3_tf, ms_se3, ms_sim3, ms_err_se3, ms_err_sim3 = compute_pose_metrics(ms_poses, gt_poses)
    mt_pm["calibrated_fx_1920px"] = round(mt_fx_1920, 2)
    mt_pm["gt_fx_1920px"] = round(float(fx_gt), 2)

    # Point cloud metrics (both native SE(3) and scale-aligned Sim(3))
    print("Computing KD-tree point cloud metrics...", flush=True)
    ma_pc_se3, ma_pts_se3, ma_d_se3 = compute_pc_metrics(ma_xyz, gt_xyz, *mt_se3_tf)
    ma_pc_sim3, ma_pts_sim3, ma_d_sim3 = compute_pc_metrics(ma_xyz, gt_xyz, *mt_sim3_tf)
    ms_pc_se3, ms_pts_se3, ms_d_se3 = compute_pc_metrics(ms_xyz, gt_xyz, *ms_se3_tf)
    ms_pc_sim3, ms_pts_sim3, ms_d_sim3 = compute_pc_metrics(ms_xyz, gt_xyz, *ms_sim3_tf)

    report = {
        "odometry": {"metrictrail": mt_pm, "mast3r_slam": ms_pm},
        "pointcloud_se3_native_metric": {"metrictrail_mapanything": ma_pc_se3, "mast3r_slam": ms_pc_se3},
        "pointcloud_sim3_scale_aligned": {"metrictrail_mapanything": ma_pc_sim3, "mast3r_slam": ms_pc_sim3},
    }
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2))
    print("\n=== BENCHMARK METRICS JSON ===")
    print(json.dumps(report, indent=2), flush=True)

    # ---- Figure 1: Bird's-Eye Odometry + Error + BEV Point Clouds (6-panel) ----
    fig, axes = plt.subplots(2, 3, figsize=(20, 12), dpi=160)
    gt_xy = gt_poses[:, :2, 3]
    ts = np.arange(600) / 10.0

    # Row 1, Col 1: Native SE(3) Odometry BEV
    ax = axes[0, 0]
    ax.plot(gt_xy[:, 0], gt_xy[:, 1], "k--", lw=2.5, label=f"GT Robot ({mt_pm['gt_path_length_m']:.1f} m)")
    ax.plot(mt_se3[:, 0, 3], mt_se3[:, 1, 3], color="#16a34a", lw=2.2, label=f"MetricTrail (ATE {mt_pm['se3_ate_rmse_m']:.2f} m)")
    ax.plot(ms_se3[:, 0, 3], ms_se3[:, 1, 3], color="#ea580c", lw=2.2, label=f"MASt3R-SLAM (ATE {ms_pm['se3_ate_rmse_m']:.2f} m)")
    ax.scatter([0], [0], c="black", s=50, zorder=5)
    ax.set_title("Bird's-Eye Odometry — Native Metric Scale (SE3)", fontsize=13, fontweight="bold")
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.axis("equal"); ax.grid(alpha=0.3); ax.legend(fontsize=9)

    # Row 1, Col 2: Scale-Aligned Sim(3) Odometry BEV
    ax = axes[0, 1]
    ax.plot(gt_xy[:, 0], gt_xy[:, 1], "k--", lw=2.5, label="GT Robot")
    ax.plot(mt_sim3[:, 0, 3], mt_sim3[:, 1, 3], color="#16a34a", lw=2.2, label=f"MetricTrail (s={mt_pm['sim3_scale_factor_to_gt']:.3f}, ATE {mt_pm['sim3_ate_rmse_m']:.2f} m)")
    ax.plot(ms_sim3[:, 0, 3], ms_sim3[:, 1, 3], color="#ea580c", lw=2.2, label=f"MASt3R-SLAM (s={ms_pm['sim3_scale_factor_to_gt']:.3f}, ATE {ms_pm['sim3_ate_rmse_m']:.2f} m)")
    ax.scatter([0], [0], c="black", s=50, zorder=5)
    ax.set_title("Bird's-Eye Odometry — Scale-Aligned (Sim3)", fontsize=13, fontweight="bold")
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.axis("equal"); ax.grid(alpha=0.3); ax.legend(fontsize=9)

    # Row 1, Col 3: Position Error Over Time
    ax = axes[0, 2]
    ax.plot(ts, mt_err_se3, color="#16a34a", lw=2.0, label="MetricTrail SE(3) native")
    ax.plot(ts, mt_err_sim3, color="#16a34a", lw=1.5, ls="--", label="MetricTrail Sim(3)")
    ax.plot(ts, ms_err_se3, color="#ea580c", lw=2.0, label="MASt3R-SLAM SE(3) native")
    ax.plot(ts, ms_err_sim3, color="#ea580c", lw=1.5, ls="--", label="MASt3R-SLAM Sim(3)")
    ax.set_title("Per-Frame Position Error Over Time", fontsize=13, fontweight="bold")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("3D Position Error (m)"); ax.grid(alpha=0.3); ax.legend(fontsize=9)

    # Shared BEV extent from GT frustum LiDAR
    xlim = (gt_xyz[:, 0].min() - 2, gt_xyz[:, 0].max() + 2)
    ylim = (gt_xyz[:, 1].min() - 2, gt_xyz[:, 1].max() + 2)

    # Row 2, Col 1: GT Ouster LiDAR BEV
    ax = axes[1, 0]
    sub_g = gt_xyz[::3]
    sub_gc = gt_rgb[::3] / 255.0
    ax.scatter(sub_g[:, 0], sub_g[:, 1], c=sub_gc, s=0.4, alpha=0.8)
    ax.plot(gt_xy[:, 0], gt_xy[:, 1], c="#00e5ff", lw=2.2, label="GT Path")
    ax.set_title(f"GT Ouster OS1-64 LiDAR ({len(gt_xyz):,} pts)", fontsize=13, fontweight="bold")
    ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_aspect("equal"); ax.set_facecolor("#111"); ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")

    # Row 2, Col 2: MASt3R-SLAM Point Cloud Error Heatmap (Sim3 aligned)
    ax = axes[1, 1]
    step_ms = max(1, len(ms_pts_sim3) // 180000)
    sc1 = ax.scatter(ms_pts_sim3[::step_ms, 0], ms_pts_sim3[::step_ms, 1], c=np.clip(ms_d_sim3[::step_ms], 0, 1.5), cmap="turbo", s=0.4, vmin=0, vmax=1.5)
    ax.plot(ms_sim3[:, 0, 3], ms_sim3[:, 1, 3], c="white", lw=1.8)
    ax.set_title(f"MASt3R-SLAM Error to GT LiDAR (Sim3)\nMed Acc: {ms_pc_sim3['accuracy_median_m']:.2f}m | F1@0.5m: {ms_pc_sim3['fscore_50cm_pct']:.1f}%", fontsize=12, fontweight="bold")
    ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_aspect("equal"); ax.set_facecolor("#111"); ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
    plt.colorbar(sc1, ax=ax, fraction=0.046, pad=0.04, label="Dist to GT LiDAR (m)")

    # Row 2, Col 3: MetricTrail + MapAnything Point Cloud Error Heatmap (Sim3 aligned)
    ax = axes[1, 2]
    step_ma = max(1, len(ma_pts_sim3) // 180000)
    sc2 = ax.scatter(ma_pts_sim3[::step_ma, 0], ma_pts_sim3[::step_ma, 1], c=np.clip(ma_d_sim3[::step_ma], 0, 1.5), cmap="turbo", s=0.4, vmin=0, vmax=1.5)
    ax.plot(mt_sim3[:, 0, 3], mt_sim3[:, 1, 3], c="white", lw=1.8)
    ax.set_title(f"MetricTrail + MapAnything Error to GT LiDAR (Sim3)\nMed Acc: {ma_pc_sim3['accuracy_median_m']:.2f}m | F1@0.5m: {ma_pc_sim3['fscore_50cm_pct']:.1f}%", fontsize=12, fontweight="bold")
    ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_aspect("equal"); ax.set_facecolor("#111"); ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
    plt.colorbar(sc2, ax=ax, fraction=0.046, pad=0.04, label="Dist to GT LiDAR (m)")

    fig.suptitle("RELLIS-3D Seq 00000 (600f, 52.3 m): Uncalibrated RGB-Only Reconstruction Benchmark", fontsize=16, fontweight="bold")
    plt.tight_layout()
    fig_path = out_dir / "rellis3d_benchmark_comparison.png"
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)
    print(f"Saved {fig_path}", flush=True)

    # ---- Figure 2: Native Metric (SE3) Error Heatmap BEV ----
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), dpi=160)
    for ax, pts, dists, traj, title in [
        (axes[0], ms_pts_se3, ms_d_se3, ms_se3, f"MASt3R-SLAM — Native Scale SE(3) Error\nMed Acc: {ms_pc_se3['accuracy_median_m']:.2f}m | F1@0.5m: {ms_pc_se3['fscore_50cm_pct']:.1f}%"),
        (axes[1], ma_pts_se3, ma_d_se3, mt_se3, f"MetricTrail + MapAnything — Native Scale SE(3) Error\nMed Acc: {ma_pc_se3['accuracy_median_m']:.2f}m | F1@0.5m: {ma_pc_se3['fscore_50cm_pct']:.1f}%"),
    ]:
        st = max(1, len(pts) // 180000)
        sc = ax.scatter(pts[::st, 0], pts[::st, 1], c=np.clip(dists[::st], 0, 2.0), cmap="turbo", s=0.5, vmin=0, vmax=2.0)
        ax.plot(gt_xy[:, 0], gt_xy[:, 1], "w--", lw=1.8, label="GT Path")
        ax.plot(traj[:, 0, 3], traj[:, 1, 3], c="#ff40c0", lw=1.8, label="Est Path (SE3)")
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_aspect("equal"); ax.set_facecolor("#111")
        ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.legend(fontsize=9)
        plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label="Dist to GT LiDAR (m)")
    plt.tight_layout()
    err_path = out_dir / "rellis3d_native_metric_error_bev.png"
    fig.savefig(err_path, dpi=160)
    plt.close(fig)
    print(f"Saved {err_path}", flush=True)

    # ---- Video: 2x2 Synchronized Quad View (Original | GT LiDAR | MASt3R-SLAM | MetricTrail+MapAnything) ----
    print("Rendering 2x2 quad comparison video (600 frames @ 10 fps)...", flush=True)
    lib = compile_renderer()
    W, H = 800, 500
    sx, sy = W / 1920.0, H / 1200.0

    # Prepare BGR colors for OpenCV rendering
    gt_bgr = np.ascontiguousarray(gt_rgb[:, ::-1], dtype=np.uint8)
    ms_bgr = np.ascontiguousarray(ms_rgb[:, ::-1], dtype=np.uint8)
    ma_bgr = np.ascontiguousarray(ma_rgb[:, ::-1], dtype=np.uint8)

    gt_path = np.ascontiguousarray(gt_poses[:, :3, 3], dtype=np.float32)
    ms_path = np.ascontiguousarray(gaussian_filter1d(ms_poses[:, :3, 3], sigma=1.5, axis=0, mode="nearest"), dtype=np.float32)
    mt_path = np.ascontiguousarray(gaussian_filter1d(mt_poses[:, :3, 3], sigma=1.5, axis=0, mode="nearest"), dtype=np.float32)

    # Intrinsics for each panel
    fx_g, fy_g, cx_g, cy_g = float(fx_gt * sx), float(fy_gt * sy), float(cx_gt * sx), float(cy_gt * sy)
    fx_mt, fy_mt = float(mt_fx_1920 * sx), float(mt_fx_1920 * sy)
    # MASt3R-SLAM uses uncalibrated FOV (~60 deg or GT approx) — estimate best visual focal from GT
    fx_ms, fy_ms = fx_g, fy_g

    cap = cv2.VideoCapture("data/rellis3d/rellis3d_00000_600f.mp4")
    quad_path = out_dir / "rellis3d_00000_quad_comparison.mp4"
    enc = subprocess.Popen([
        imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W*2}x{H*2}", "-r", "10", "-i", "-",
        "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(quad_path)
    ], stdin=subprocess.PIPE)

    buf_gt = np.empty((H, W, 3), dtype=np.uint8)
    buf_ms = np.empty((H, W, 3), dtype=np.uint8)
    buf_ma = np.empty((H, W, 3), dtype=np.uint8)

    for i in range(600):
        ok, im_src = cap.read()
        assert ok
        tl = cv2.resize(im_src, (W, H), interpolation=cv2.INTER_AREA)

        def w2c_mat(pose):
            R = pose[:3, :3].astype(np.float32)
            c = pose[:3, 3].astype(np.float32)
            return np.ascontiguousarray(np.column_stack((R.T, -R.T @ c)), dtype=np.float32)

        m_gt = w2c_mat(gt_poses[i])
        m_ms = w2c_mat(ms_poses[i])
        m_mt = w2c_mat(mt_poses[i])

        lib.render_view(gt_xyz.ctypes.data, gt_bgr.ctypes.data, len(gt_xyz), gt_path.ctypes.data, len(gt_path), 0, 230, 255, m_gt.ctypes.data, W, H, fx_g, fy_g, cx_g, cy_g, 3, buf_gt.ctypes.data)
        lib.render_view(ms_xyz.ctypes.data, ms_bgr.ctypes.data, len(ms_xyz), ms_path.ctypes.data, len(ms_path), 255, 130, 40, m_ms.ctypes.data, W, H, fx_ms, fy_ms, W*0.5, H*0.5, 2, buf_ms.ctypes.data)
        lib.render_view(ma_xyz.ctypes.data, ma_bgr.ctypes.data, len(ma_xyz), mt_path.ctypes.data, len(mt_path), 80, 240, 120, m_mt.ctypes.data, W, H, fx_mt, fy_mt, W*0.5, H*0.5, 2, buf_ma.ctypes.data)

        tr, bl, br = buf_gt.copy(), buf_ms.copy(), buf_ma.copy()
        for panel, text, col in [
            (tl, f"Original Basler RGB  ({i/10:.1f}s)", (255, 255, 255)),
            (tr, "GT Ouster OS1-64 LiDAR + GT Path", (255, 230, 0)),
            (bl, f"MASt3R-SLAM (Sim3 ATE {ms_pm['sim3_ate_rmse_m']:.2f}m | SE3 {ms_pm['se3_ate_rmse_m']:.2f}m)", (90, 175, 255)),
            (br, f"MetricTrail + MapAnything (Sim3 ATE {mt_pm['sim3_ate_rmse_m']:.2f}m | SE3 {mt_pm['se3_ate_rmse_m']:.2f}m)", (120, 245, 140)),
        ]:
            panel[:36, :] = (panel[:36, :] * 0.25).astype(np.uint8)
            cv2.putText(panel, text, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.62, col, 2, cv2.LINE_AA)

        quad = np.vstack((np.hstack((tl, tr)), np.hstack((bl, br))))
        quad[H-1:H+1, :] = 220
        quad[:, W-1:W+1] = 220
        enc.stdin.write(quad.tobytes())
        if i == 150:
            cv2.imwrite("/home/matthew/.gemini/antigravity/brain/4a4adec2-8f70-4996-ba41-9517d7090625/scratch/rellis_quad_150.jpg", quad)
        if i % 100 == 0:
            print(f"Rendered quad frame {i}/600", flush=True)

    enc.stdin.close()
    assert enc.wait() == 0
    print(f"Saved {quad_path} ({quad_path.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
