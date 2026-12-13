#!/usr/bin/env python3
"""Render crisp 1440x720 10-fps MP4 visualization videos from headless Isaac Lab .npz rollouts.

Layout:
  Top row (1440x360):
    [3D Local Terrain & Robot Pose (360x360) | 5cm Hillshade Ego-BEV | 5cm z_roughness Ego-BEV | 5cm Obstacles Ego-BEV]
  Bottom row (1440x360):
    Synchronized live proprioception dashboard (vx cmd vs actual, roll/pitch, slip_ratio, vertical shock acc_z)
"""
import argparse
import math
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


ROBOT_BOX_DIMS = {
    "jackal": (0.50, 0.43, 0.25),
    "husky": (0.99, 0.67, 0.39),
    "vision60": (0.95, 0.46, 0.52),
}


def colorize_bgr(arr, obs, vmin, vmax, cmap_name):
    cmap = plt.get_cmap(cmap_name)
    norm = np.clip((np.where(obs, arr, vmin) - vmin) / (vmax - vmin + 1e-9), 0.0, 1.0)
    rgb = (cmap(norm)[..., :3] * 255).astype(np.uint8)
    rgb[~obs] = (20, 20, 24)
    return rgb[:, :, ::-1].copy()


def hillshade_bgr(z_gnd, obs, res):
    z_f = np.where(obs, z_gnd.astype(np.float32), np.nan)
    lo, hi = np.nanpercentile(z_f, [2, 98])
    if hi - lo < 0.05:
        lo, hi = lo - 0.1, hi + 0.1
    z_clean = np.where(obs, z_f, np.nanmedian(z_f))
    ls = LightSource(azdeg=315, altdeg=38)
    sh = ls.shade(z_clean, cmap=plt.get_cmap("terrain"), blend_mode="soft", vert_exag=3.0, dx=res, dy=res, vmin=lo, vmax=hi)
    rgb = (sh[..., :3] * 255).astype(np.uint8)
    rgb[~obs] = (20, 20, 24)
    return rgb[:, :, ::-1].copy()


def rpy_to_R(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ], dtype=np.float32)


def draw_3d_panel(z_grid, xmin, ymin, res, pos_traj, rpy_t, robot_name, size=360):
    """Fast orthographic isometric 3D render of local 6m x 6m terrain + oriented 3D robot chassis box."""
    cx, cy, cz = pos_traj[-1]
    roll, pitch, yaw = rpy_t
    ny, nx = z_grid.shape

    # Sample 41x41 local terrain grid around robot (+/- 3.0m)
    half = 3.0
    g_n = 41
    lx = np.linspace(-half, half, g_n)
    ly = np.linspace(-half, half, g_n)
    LX, LY = np.meshgrid(lx, ly, indexing="ij")
    wx = cx + LX
    wy = cy + LY
    ix = np.clip(np.round((wx - xmin) / res).astype(np.int32), 0, nx - 1)
    iy = np.clip(np.round((wy - ymin) / res).astype(np.int32), 0, ny - 1)
    LZ = z_grid[iy, ix] - cz

    # Isometric projection (camera behind-right-above)
    az = math.radians(38.0)
    el = math.radians(32.0)
    ca, sa = math.cos(az), math.sin(az)
    ce, se = math.cos(el), math.sin(el)

    def proj(x, y, z):
        xr = ca * x - sa * y
        yr = sa * x + ca * y
        u = xr
        v = yr * se - z * ce
        scale = size / 8.5
        px = (size * 0.5 + u * scale).astype(np.int32)
        py = (size * 0.55 + v * scale).astype(np.int32)
        return px, py

    canvas = np.full((size, size, 3), (22, 24, 30), dtype=np.uint8)
    px, py = proj(LX, LY, LZ)

    # Color wireframe by relative elevation
    z_lo, z_hi = -0.6, 0.6
    cmap = plt.get_cmap("terrain")
    for i in range(0, g_n, 2):
        pts = np.column_stack((px[i], py[i])).reshape(-1, 1, 2)
        zn = float(np.clip((LZ[i].mean() - z_lo) / (z_hi - z_lo), 0, 1))
        col = tuple(int(c * 220) for c in cmap(zn)[:3][::-1])
        cv2.polylines(canvas, [pts], False, col, 1, cv2.LINE_AA)
    for j in range(0, g_n, 2):
        pts = np.column_stack((px[:, j], py[:, j])).reshape(-1, 1, 2)
        zn = float(np.clip((LZ[:, j].mean() - z_lo) / (z_hi - z_lo), 0, 1))
        col = tuple(int(c * 220) for c in cmap(zn)[:3][::-1])
        cv2.polylines(canvas, [pts], False, col, 1, cv2.LINE_AA)

    # Driven path trail
    if len(pos_traj) >= 2:
        rel = pos_traj - pos_traj[-1]
        tpx, tpy = proj(rel[:, 0], rel[:, 1], rel[:, 2])
        tpts = np.column_stack((tpx, tpy)).reshape(-1, 1, 2)
        cv2.polylines(canvas, [tpts], False, (80, 255, 130), 2, cv2.LINE_AA)

    # Draw 3D oriented robot box
    L, W, H = ROBOT_BOX_DIMS.get(robot_name, (0.6, 0.45, 0.3))
    corners = np.array([
        [-L/2, -W/2, 0], [L/2, -W/2, 0], [L/2, W/2, 0], [-L/2, W/2, 0],
        [-L/2, -W/2, H], [L/2, -W/2, H], [L/2, W/2, H], [-L/2, W/2, H],
    ], dtype=np.float32)
    R = rpy_to_R(roll, pitch, yaw)
    cw = corners @ R.T
    bpx, bpy = proj(cw[:, 0], cw[:, 1], cw[:, 2])
    edges = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
    box_col = (50, 210, 255) if abs(roll) < 0.78 and abs(pitch) < 0.78 else (60, 70, 255)
    for a, b in edges:
        cv2.line(canvas, (int(bpx[a]), int(bpy[a])), (int(bpx[b]), int(bpy[b])), box_col, 2, cv2.LINE_AA)
    # Forward heading arrow
    fwd = np.array([[0, 0, H*0.6], [L*0.95, 0, H*0.6]], dtype=np.float32) @ R.T
    fpx, fpy = proj(fwd[:, 0], fwd[:, 1], fwd[:, 2])
    cv2.arrowedLine(canvas, (int(fpx[0]), int(fpy[0])), (int(fpx[1]), int(fpy[1])), (0, 255, 255), 2, cv2.LINE_AA, tipLength=0.35)

    canvas[:28] = (canvas[:28] * 0.25).astype(np.uint8)
    cv2.putText(canvas, f"3D Sim: {robot_name} (roll={math.degrees(roll):+.0f} pitch={math.degrees(pitch):+.0f})",
                (7, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def draw_telemetry_panel(t_idx, T, dt, cmd_v, act_v, rpy_deg, slip, acc_z, tipped, W=1440, H=360):
    """Render synchronized 4-subplot proprioception telemetry dashboard as BGR image."""
    fig, axes = plt.subplots(1, 4, figsize=(W / 100.0, H / 100.0), dpi=100, facecolor="#14161c")
    ts = np.arange(T) * dt
    t_now = t_idx * dt

    specs = [
        (axes[0], "Forward Speed (m/s)", [(cmd_v, "#80d8ff", "cmd vx"), (act_v, "#69f0ae", "actual vx")], (-0.3, max(2.2, float(cmd_v.max()) + 0.3)), None),
        (axes[1], "Chassis Tilt (deg)", [(rpy_deg[:, 0], "#ffab40", "roll"), (rpy_deg[:, 1], "#ea80fc", "pitch")], (-55, 55), (-45, 45)),
        (axes[2], "Longitudinal Slip Ratio", [(slip, "#ff5252", "slip")], (0.0, 2.05), None),
        (axes[3], "Vertical Shock acc_z (m/s^2)", [(acc_z, "#ffd740", "acc_z")], (-15, 15), None),
    ]
    for ax, title, series, ylim, thresh in specs:
        ax.set_facecolor("#1b1e27")
        for arr, col, lbl in series:
            ax.plot(ts[: t_idx + 1], arr[: t_idx + 1], color=col, lw=1.8, label=lbl)
            ax.plot(ts[t_idx:], arr[t_idx:], color=col, lw=0.8, alpha=0.22)
        if thresh is not None:
            ax.axhline(thresh[0], color="#ff5252", ls="--", lw=0.9, alpha=0.6)
            ax.axhline(thresh[1], color="#ff5252", ls="--", lw=0.9, alpha=0.6)
        ax.axvline(t_now, color="white", lw=1.0, alpha=0.7)
        ax.set_xlim(0, ts[-1])
        ax.set_ylim(*ylim)
        ax.set_title(title, color="white", fontsize=10, pad=6)
        ax.tick_params(colors="#b0b8c8", labelsize=8)
        ax.grid(True, color="#2c3140", lw=0.6)
        for sp in ax.spines.values():
            sp.set_color("#3a4052")
        ax.legend(loc="upper right", fontsize=8, facecolor="#14161c", edgecolor="#3a4052", labelcolor="white")

    status = "TIPPED OVER!" if tipped[t_idx] else "NOMINAL"
    st_col = "#ff5252" if tipped[t_idx] else "#69f0ae"
    fig.suptitle(f"t = {t_now:4.1f}s / {ts[-1]:.1f}s   |   Status: {status}", color=st_col, fontsize=11, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3][:, :, ::-1].copy()
    plt.close(fig)
    return cv2.resize(buf, (W, H), interpolation=cv2.INTER_AREA)


def render_rollout_video(npz_path: Path, out_mp4: Path, env_idx: int = -1):
    t0 = time.time()
    d = np.load(npz_path, allow_pickle=True)
    robot = str(d["robot"])
    terrain_mode = str(d["terrain_mode"]) if "terrain_mode" in d else "mixed"
    mu = float(d["friction"])
    dt = float(d["dt_log"])
    pos_w = d["pos_w"]      # (T, N, 3)
    rpy = d["rpy"]          # (T, N, 3)
    vel_b = d["vel_b"]      # (T, N, 3)
    acc_z = d["acc_z"]      # (T, N)
    slip = d["slip_ratio"]  # (T, N)
    tipped = d["tipped_over"]
    cmd_v = d["cmd_v"]
    obs = d["observed"].astype(bool)
    z_gnd = d["z_ground"].astype(np.float32)
    z_rough = d["z_roughness"].astype(np.float32)
    obst = d["obstacle_height"].astype(np.float32)
    xmin, ymin, res = float(d["xmin"]), float(d["ymin"]), float(d["res"])
    ny, nx = obs.shape
    T, N = pos_w.shape[:2]

    if env_idx < 0:
        # Pick the env that traveled the farthest XY distance
        dists = np.linalg.norm(np.diff(pos_w[:, :, :2], axis=0), axis=-1).sum(axis=0)
        env_idx = int(np.argmax(dists))

    p_traj = pos_w[:, env_idx, :]
    r_traj = rpy[:, env_idx, :]
    v_act = vel_b[:, env_idx, 0]
    v_cmd = cmd_v[:, env_idx]
    az = acc_z[:, env_idx]
    sl = slip[:, env_idx]
    tp = tipped[:, env_idx]
    r_deg = np.degrees(r_traj)

    sh_bgr = hillshade_bgr(z_gnd, obs, res)
    rough_bgr = colorize_bgr(z_rough, obs, 0.0, 0.15, "inferno")
    obst_bgr = colorize_bgr(obst, obs, 0.0, 0.30, "viridis")

    S = 360
    W_tot, H_tot = S * 4, S * 2  # 1440 x 720
    x_range, y_range = (-4.0, 8.8), (-6.4, 6.4)
    ego_H, ego_W = 256, 256
    xs = np.linspace(x_range[1] - 0.5 * res, x_range[0] + 0.5 * res, ego_H)
    ys = np.linspace(y_range[1] - 0.5 * res, y_range[0] + 0.5 * res, ego_W)
    xg, yg = np.meshgrid(xs, ys, indexing="ij")
    scale = S / float(ego_W)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    enc = subprocess.Popen([
        imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W_tot}x{H_tot}", "-r", "10", "-i", "-",
        "-c:v", "libx264", "-crf", "20", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4),
    ], stdin=subprocess.PIPE)

    for t in range(T):
        p3d = draw_3d_panel(z_gnd, xmin, ymin, res, p_traj[: t + 1], r_traj[t], robot, size=S)

        cx, cy = p_traj[t, 0], p_traj[t, 1]
        cyaw, syaw = math.cos(r_traj[t, 2]), math.sin(r_traj[t, 2])
        wx = cx + cyaw * xg - syaw * yg
        wy = cy + syaw * xg + cyaw * yg
        ix = np.round((wx - xmin) / res).astype(np.int32)
        iy = np.round((wy - ymin) / res).astype(np.int32)
        val = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        ix_c, iy_c = np.clip(ix, 0, nx - 1), np.clip(iy, 0, ny - 1)

        def slice_bev(src_bgr, title, path_col):
            patch = np.where(val[..., None], src_bgr[iy_c, ix_c], 20)
            img = cv2.resize(patch, (S, S), interpolation=cv2.INTER_NEAREST)
            # Project past & future path into ego BEV
            for seg, col, thick in [(p_traj[: t + 1, :2], (220, 220, 220), 1), (p_traj[t : min(T, t + 40), :2], path_col, 2)]:
                if len(seg) >= 2:
                    dx, dy = seg[:, 0] - cx, seg[:, 1] - cy
                    ex = cyaw * dx + syaw * dy
                    ey = -syaw * dx + cyaw * dy
                    cols = ((y_range[1] - ey) / res * scale).astype(np.int32)
                    rows = ((x_range[1] - ex) / res * scale).astype(np.int32)
                    cv2.polylines(img, [np.column_stack((cols, rows)).reshape(-1, 1, 2)], False, col, thick, cv2.LINE_AA)
            e_col = int((y_range[1] - 0.0) / res * scale)
            e_row = int((x_range[1] - 0.0) / res * scale)
            cv2.circle(img, (e_col, e_row), 5, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, (e_col, e_row), 5, (0, 0, 0), 2, cv2.LINE_AA)
            img[:28] = (img[:28] * 0.25).astype(np.uint8)
            cv2.putText(img, title, (7, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1, cv2.LINE_AA)
            return img

        p_sh = slice_bev(sh_bgr, f"5cm Hillshade ({terrain_mode}, mu={mu:.2f})", (110, 42, 255))
        p_rg = slice_bev(rough_bgr, "5cm z_roughness (IQR 0-15cm)", (80, 255, 130))
        p_ob = slice_bev(obst_bgr, "5cm Obstacles (0-30cm)", (255, 230, 0))

        top_row = np.hstack((p3d, p_sh, p_rg, p_ob))
        for xdiv in (S, S * 2, S * 3):
            top_row[:, xdiv - 1 : xdiv + 1] = 200
        bot_row = draw_telemetry_panel(t, T, dt, v_cmd, v_act, r_deg, sl, az, tp, W=W_tot, H=S)
        canvas = np.vstack((top_row, bot_row))
        canvas[S - 1 : S + 1, :] = 200
        if t == T // 2:
            cv2.imwrite(str(out_mp4.with_suffix(".jpg")), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        enc.stdin.write(canvas.tobytes())

    enc.stdin.close()
    assert enc.wait() == 0
    print(f"Rendered {out_mp4} (env={env_idx}, {out_mp4.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--out-dir", type=Path, default=Path("data/sim_rollouts/videos"))
    ap.add_argument("--env-idx", type=int, default=-1)
    args = ap.parse_args()
    for p in args.inputs:
        render_rollout_video(p, args.out_dir / f"{p.stem}.mp4", env_idx=args.env_idx)


if __name__ == "__main__":
    main()
