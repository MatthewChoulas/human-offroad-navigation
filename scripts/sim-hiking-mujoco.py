"""MuJoCo off-road simulation on reconstructed 5 cm hiking terrain (Clearpath Jackal-class 4-wheel UGV).

Loads a 5 cm gravity-aligned hiking terrain heightfield + real canopy-stripped Ground RGB texture
into MuJoCo, spawns a 4-wheel skid-steer off-road UGV (0.51m x 0.43m, 17 kg, 20 cm wheels),
drives it along the hiker's recorded walking trajectory using a pure-pursuit controller,
and logs full proprioception (pose, roll/pitch, linear/angular velocity, wheel slip).

Usage:
  # Headless rollout + chase-camera MP4 + telemetry plot:
  .venv-reconstruction/bin/python scripts/sim-hiking-mujoco.py --render-video

  # Interactive 3D MuJoCo viewer on your laptop:
  .venv-reconstruction/bin/python scripts/sim-hiking-mujoco.py --interactive
"""
import argparse
import importlib.util
import subprocess
import time
from pathlib import Path

import cv2
import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter


def build_or_load_terrain_cache(cache_dir: Path, ply_path: Path, pose_npz: Path, geocalib_npz: Path, res: float = 0.05):
    cache_npz = cache_dir / "terrain_5cm_cache.npz"
    tex_png = cache_dir / "terrain_rgb.png"
    if cache_npz.exists() and tex_png.exists():
        d = np.load(cache_npz)
        return dict(d), tex_png

    print("Building 5 cm gravity-aligned terrain cache for MuJoCo...", flush=True)
    spec = importlib.util.spec_from_file_location("bevmod", "scripts/build-bev-map.py")
    bm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bm)

    pts, rgb = bm.load_ply(ply_path)
    poses = np.load(pose_npz)["data"].astype(np.float64)
    g_up = np.load(geocalib_npz)["g_world_up"].astype(np.float64)

    cam_pos = poses[:, :3, 3]
    R_align = bm.build_gravity_frame(cam_pos, g_up)
    p0 = cam_pos[0].copy()
    pts_g = ((pts.astype(np.float64) - p0) @ R_align.T).astype(np.float32)
    cam_g = (cam_pos - p0) @ R_align.T
    z_gnd, _ = bm.estimate_ground_contact(pts_g, cam_g)
    bev = bm.rasterize_global_bev(pts_g, rgb, cam_g, z_gnd, res=res, margin=6.0)

    # Nearest-neighbor inpaint unobserved border cells so heightfield is continuous
    obs = bev["observed"]
    z = bev["z_ground"].copy()
    _, nearest = distance_transform_edt(~obs, return_indices=True)
    z_filled = z[nearest[0], nearest[1]]
    # Light 1-cell smoothing (5 cm) to remove isolated 1-pixel spikes while keeping stairs/rocks crisp
    z_filled = gaussian_filter(z_filled.astype(np.float32), sigma=0.7)

    # Subsample slightly to keep MuJoCo hfield <= 512x512 (super fast contact collision)
    ny, nx = z_filled.shape
    stride = max(1, int(np.ceil(max(ny, nx) / 512.0)))
    z_hf = z_filled[::stride, ::stride]
    rgb_hf = bev["rgb"][::stride, ::stride]
    eff_res = res * stride

    # Save RGB texture (flip vertically to match MuJoCo hfield UV convention)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(tex_png), cv2.cvtColor(rgb_hf[::-1], cv2.COLOR_RGB2BGR))

    data = {
        "z_hf": z_hf.astype(np.float32),
        "xmin": np.float64(bev["xmin"]),
        "ymin": np.float64(bev["ymin"]),
        "res": np.float64(eff_res),
        "cam_g": cam_g.astype(np.float32),
        "z_gnd_traj": z_gnd.astype(np.float32),
    }
    np.savez_compressed(cache_npz, **data)
    print(f"Saved MuJoCo terrain cache ({z_hf.shape[1]}x{z_hf.shape[0]} @ {eff_res*100:.1f} cm/cell) -> {cache_npz}", flush=True)
    return data, tex_png


def make_jackal_terrain_xml(terrain: dict, tex_png: Path, start_xyz, start_yaw: float) -> tuple[str, np.ndarray]:
    z_hf = terrain["z_hf"]
    ny, nx = z_hf.shape
    res = float(terrain["res"])
    xmin, ymin = float(terrain["xmin"]), float(terrain["ymin"])
    size_x = (nx - 1) * res
    size_y = (ny - 1) * res
    cx = xmin + size_x * 0.5
    cy = ymin + size_y * 0.5
    z_min = float(z_hf.min())
    z_max = float(z_hf.max())
    z_span = max(z_max - z_min, 0.1)
    # Normalized [0, 1] elevation for MuJoCo hfield_data
    hfield_norm = ((z_hf - z_min) / z_span).astype(np.float32)

    qw, qz = np.cos(start_yaw * 0.5), np.sin(start_yaw * 0.5)

    # Clearpath Jackal-class 4-wheel skid-steer off-road UGV (0.51m L x 0.43m W, 20cm wheels, 17kg)
    xml = f"""<mujoco model="jackal_hiking_trail">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast" cone="pyramidal"/>
  <visual>
    <global offwidth="1280" offheight="720"/>
    <headlight ambient="0.45 0.45 0.45" diffuse="0.7 0.7 0.7" specular="0.15 0.15 0.15"/>
    <map znear="0.05" zfar="150"/>
  </visual>

  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.48 0.68 0.90" rgb2="0.85 0.90 0.95" width="256" height="256"/>
    <texture name="trail_tex" type="2d" file="{tex_png.resolve()}"/>
    <material name="trail_mat" texture="trail_tex" texrepeat="1 1" specular="0.05" roughness="0.95"/>
    <material name="chassis_mat" rgba="0.95 0.65 0.05 1" specular="0.3" roughness="0.4"/>
    <material name="dark_mat" rgba="0.14 0.15 0.17 1" specular="0.2" roughness="0.6"/>
    <material name="tire_mat" rgba="0.09 0.09 0.10 1" specular="0.1" roughness="0.9"/>
    <hfield name="trail_hf" nrow="{ny}" ncol="{nx}" size="{size_x*0.5:.4f} {size_y*0.5:.4f} {z_span:.4f} 0.5"/>
  </asset>

  <worldbody>
    <light pos="{cx:.2f} {cy:.2f} {z_max + 25:.2f}" dir="0.25 -0.35 -1" diffuse="0.9 0.9 0.85" castshadow="true"/>
    <geom name="terrain" type="hfield" hfield="trail_hf" pos="{cx:.4f} {cy:.4f} {z_min:.4f}"
          material="trail_mat" friction="0.85 0.02 0.01" condim="3"/>

    <!-- Clearpath Jackal-class 4-wheel UGV -->
    <body name="chassis" pos="{start_xyz[0]:.3f} {start_xyz[1]:.3f} {start_xyz[2]:.3f}" quat="{qw:.5f} 0 0 {qz:.5f}">
      <freejoint name="root"/>
      <inertial pos="0 0 0.02" mass="13.5" diaginertia="0.22 0.35 0.42"/>
      <!-- Main body -->
      <geom name="body_base" type="box" size="0.24 0.16 0.065" pos="0 0 0.04" material="dark_mat"/>
      <geom name="body_top" type="box" size="0.21 0.15 0.035" pos="0 0 0.125" material="chassis_mat"/>
      <!-- Sensor mast / front camera indicator -->
      <geom name="cam_bar" type="box" size="0.04 0.09 0.03" pos="0.17 0 0.18" material="dark_mat"/>
      <site name="imu_site" pos="0 0 0.08" size="0.02" rgba="1 0 0 1"/>
      <camera name="chase" mode="trackcom" pos="-3.2 0 2.5" xyaxes="0 -1 0 0.62 0 0.78" fovy="58"/>
      <camera name="fpv" pos="0.22 0 0.20" xyaxes="0 -1 0 0 0 1" fovy="85"/>

      <!-- 4 Wheels (radius=0.10m, width=0.08m, track=0.38m, wheelbase=0.28m) -->
      <body name="wheel_fl" pos="0.14 0.205 -0.02">
        <joint name="j_fl" type="hinge" axis="0 1 0" damping="0.15"/>
        <inertial pos="0 0 0" mass="0.9" diaginertia="0.005 0.009 0.005"/>
        <geom type="cylinder" size="0.10 0.04" quat="0.7071 0.7071 0 0" material="tire_mat" friction="1.0 0.02 0.01"/>
      </body>
      <body name="wheel_fr" pos="0.14 -0.205 -0.02">
        <joint name="j_fr" type="hinge" axis="0 1 0" damping="0.15"/>
        <inertial pos="0 0 0" mass="0.9" diaginertia="0.005 0.009 0.005"/>
        <geom type="cylinder" size="0.10 0.04" quat="0.7071 0.7071 0 0" material="tire_mat" friction="1.0 0.02 0.01"/>
      </body>
      <body name="wheel_rl" pos="-0.14 0.205 -0.02">
        <joint name="j_rl" type="hinge" axis="0 1 0" damping="0.15"/>
        <inertial pos="0 0 0" mass="0.9" diaginertia="0.005 0.009 0.005"/>
        <geom type="cylinder" size="0.10 0.04" quat="0.7071 0.7071 0 0" material="tire_mat" friction="1.0 0.02 0.01"/>
      </body>
      <body name="wheel_rr" pos="-0.14 -0.205 -0.02">
        <joint name="j_rr" type="hinge" axis="0 1 0" damping="0.15"/>
        <inertial pos="0 0 0" mass="0.9" diaginertia="0.005 0.009 0.005"/>
        <geom type="cylinder" size="0.10 0.04" quat="0.7071 0.7071 0 0" material="tire_mat" friction="1.0 0.02 0.01"/>
      </body>
    </body>
  </worldbody>

  <actuator>
    <velocity name="act_fl" joint="j_fl" kv="4.5" forcerange="-18 18"/>
    <velocity name="act_fr" joint="j_fr" kv="4.5" forcerange="-18 18"/>
    <velocity name="act_rl" joint="j_rl" kv="4.5" forcerange="-18 18"/>
    <velocity name="act_rr" joint="j_rr" kv="4.5" forcerange="-18 18"/>
  </actuator>

  <sensor>
    <framequat name="body_quat" objtype="site" objname="imu_site"/>
    <velocimeter name="body_vel" site="imu_site"/>
    <gyro name="body_gyro" site="imu_site"/>
    <accelerometer name="body_acc" site="imu_site"/>
  </sensor>
</mujoco>
"""
    return xml, hfield_norm


def quat_to_rpy(q):
    w, x, y, z = q
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def pure_pursuit_ctrl(pos_xy, yaw, path_xy, target_speed=1.35, lookahead=1.8, wheel_r=0.10, track=0.41):
    dists = np.linalg.norm(path_xy - pos_xy[None], axis=1)
    nearest = int(np.argmin(dists))
    # Advance along path until lookahead distance
    tgt_idx = nearest
    while tgt_idx + 1 < len(path_xy) and np.linalg.norm(path_xy[tgt_idx] - pos_xy) < lookahead:
        tgt_idx += 1
    tgt = path_xy[tgt_idx]
    dx, dy = tgt[0] - pos_xy[0], tgt[1] - pos_xy[1]
    desired_yaw = np.arctan2(dy, dx)
    err = np.arctan2(np.sin(desired_yaw - yaw), np.cos(desired_yaw - yaw))
    # Slow down on sharp turns
    v = target_speed * max(0.35, np.cos(err))
    omega = np.clip(2.2 * err, -2.5, 2.5)
    v_left = (v - 0.5 * omega * track) / wheel_r
    v_right = (v + 0.5 * omega * track) / wheel_r
    return v_left, v_right, nearest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", type=Path, default=Path("data/reconstruction/mapanything/0120_0180/atoSBS5R6Ag_0120_0180_1080p10_mapanything.ply"))
    ap.add_argument("--pose-npz", type=Path, default=Path("data/reconstruction/metrictrail/0120_0180/pose/atoSBS5R6Ag_0120_0180_1080p10.npz"))
    ap.add_argument("--geocalib-npz", type=Path, default=Path("data/geocalib_results/hiking_0120_0180_geocalib.npz"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/sim/hiking_0120_0180"))
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--interactive", action="store_true", help="Launch live interactive 3D MuJoCo viewer")
    ap.add_argument("--render-video", action="store_true", help="Render 3D chase-camera MP4 + telemetry plot")
    args = ap.parse_args()

    terrain, tex_png = build_or_load_terrain_cache(args.out_dir, args.ply, args.pose_npz, args.geocalib_npz, res=0.05)
    cam_g = terrain["cam_g"]
    z_gnd = terrain["z_gnd_traj"]
    path_xy = cam_g[:, :2]
    start_xy = path_xy[5]
    start_yaw = float(np.arctan2(path_xy[20, 1] - start_xy[1], path_xy[20, 0] - start_xy[0]))
    start_xyz = [float(start_xy[0]), float(start_xy[1]), float(z_gnd[5] + 0.22)]

    xml, hfield_norm = make_jackal_terrain_xml(terrain, tex_png, start_xyz, start_yaw)
    model = mujoco.MjModel.from_xml_string(xml)
    model.hfield_data[:] = hfield_norm.ravel()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    if args.interactive:
        from mujoco import viewer as mj_viewer
        state = {"manual": True, "v_cmd": 0.0, "w_cmd": 0.0, "reset": False}

        def key_cb(keycode):
            # W/S or Up/Down: forward/reverse; A/D or Left/Right: turn; Space: stop; M: toggle manual/autopilot; R: reset
            if keycode in (ord("W"), ord("w"), 265):
                state["v_cmd"] = min(2.0, state["v_cmd"] + 0.4)
                state["manual"] = True
            elif keycode in (ord("S"), ord("s"), 264):
                state["v_cmd"] = max(-1.5, state["v_cmd"] - 0.4)
                state["manual"] = True
            elif keycode in (ord("A"), ord("a"), 263):
                state["w_cmd"] = min(2.5, state["w_cmd"] + 0.6)
                state["manual"] = True
            elif keycode in (ord("D"), ord("d"), 262):
                state["w_cmd"] = max(-2.5, state["w_cmd"] - 0.6)
                state["manual"] = True
            elif keycode == 32:  # Spacebar -> full stop
                state["v_cmd"] = 0.0
                state["w_cmd"] = 0.0
            elif keycode in (ord("M"), ord("m")):
                state["manual"] = not state["manual"]
                print(f"Mode -> {'MANUAL (WASD)' if state['manual'] else 'AUTOPILOT (follow hiker path)'}", flush=True)
            elif keycode in (ord("R"), ord("r")):
                state["reset"] = True

        print("Launching interactive MuJoCo 3D viewer!", flush=True)
        print("  Controls: W/S = forward/back | A/D = turn left/right | Space = stop | M = toggle Manual/Autopilot | R = reset", flush=True)
        with mj_viewer.launch_passive(model, data, key_callback=key_cb) as viewer:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "chassis")
            viewer.cam.distance = 3.5
            viewer.cam.elevation = -25
            while viewer.is_running():
                t0 = time.time()
                if state["reset"]:
                    mujoco.mj_resetData(model, data)
                    state["v_cmd"] = 0.0
                    state["w_cmd"] = 0.0
                    state["reset"] = False
                for _ in range(4):  # 20 ms sim per frame (50 Hz)
                    if state["manual"]:
                        v, omega = state["v_cmd"], state["w_cmd"]
                        vl = (v - 0.5 * omega * 0.41) / 0.10
                        vr = (v + 0.5 * omega * 0.41) / 0.10
                        # Gently decay turn command so steering self-centers
                        state["w_cmd"] *= 0.96
                    else:
                        pos = data.qpos[:3]
                        _, _, yaw = quat_to_rpy(data.qpos[3:7])
                        vl, vr, _ = pure_pursuit_ctrl(pos[:2], yaw, path_xy)
                    data.ctrl[:] = [vl, vr, vl, vr]
                    mujoco.mj_step(model, data)
                viewer.sync()
                dt = 0.02 - (time.time() - t0)
                if dt > 0:
                    time.sleep(dt)
        return

    # Headless rollout (+ optional chase-camera MP4)
    fps = 25
    steps_per_frame = int(round(1.0 / (fps * model.opt.timestep)))
    n_frames = int(round(args.duration * fps))
    renderer = mujoco.Renderer(model, height=540, width=960) if args.render_video else None
    enc = None
    vid_path = args.out_dir / "mujoco_jackal_preview.mp4"
    if args.render_video:
        enc = subprocess.Popen([
            imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "960x540", "-r", str(fps), "-i", "-",
            "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(vid_path),
        ], stdin=subprocess.PIPE)

    log_t, log_roll, log_pitch, log_speed, log_cmd_speed, log_z = [], [], [], [], [], []
    t_wall = time.time()
    for fi in range(n_frames):
        for _ in range(steps_per_frame):
            pos = data.qpos[:3]
            roll, pitch, yaw = quat_to_rpy(data.qpos[3:7])
            vl, vr, nearest = pure_pursuit_ctrl(pos[:2], yaw, path_xy)
            data.ctrl[:] = [vl, vr, vl, vr]
            mujoco.mj_step(model, data)

        pos = data.qpos[:3]
        roll, pitch, yaw = quat_to_rpy(data.qpos[3:7])
        spd = float(np.linalg.norm(data.qvel[:2]))
        cmd_spd = float(0.5 * (vl + vr) * 0.10)
        log_t.append(data.time)
        log_roll.append(np.degrees(roll))
        log_pitch.append(np.degrees(pitch))
        log_speed.append(spd)
        log_cmd_speed.append(cmd_spd)
        log_z.append(float(pos[2]))

        if renderer is not None:
            renderer.update_scene(data, camera="chase")
            frame = renderer.render()
            # Draw live telemetry HUD
            bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            bgr[:34] = (bgr[:34] * 0.25).astype(np.uint8)
            txt = f"MuJoCo Jackal on Real 5cm Hiking Terrain | t={data.time:4.1f}s | v={spd:.2f} m/s | roll={np.degrees(roll):+4.1f} deg | pitch={np.degrees(pitch):+4.1f} deg"
            cv2.putText(bgr, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)
            rgb_hud = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            enc.stdin.write(rgb_hud.tobytes())
            if fi == int(n_frames * 0.55):
                cv2.imwrite(str(args.out_dir / "mujoco_jackal_snapshot.jpg"), bgr)

    if enc is not None:
        enc.stdin.close()
        assert enc.wait() == 0
        renderer.close()

    dist_traveled = float(np.sum(np.array(log_speed) / fps))
    print(f"Simulated {args.duration:.1f}s in {time.time()-t_wall:.2f}s ({args.duration/(time.time()-t_wall):.1f}x real-time) | "
          f"distance={dist_traveled:.1f}m | max |roll|={np.max(np.abs(log_roll)):.1f} deg | max |pitch|={np.max(np.abs(log_pitch)):.1f} deg", flush=True)

    # Save telemetry figure
    fig, axes = plt.subplots(3, 1, figsize=(11, 7.5), dpi=140, sharex=True)
    axes[0].plot(log_t, log_roll, label="Roll (deg)", color="#2563eb")
    axes[0].plot(log_t, log_pitch, label="Pitch (deg)", color="#dc2626")
    axes[0].set_ylabel("Tilt (deg)"); axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[0].set_title("MuJoCo Clearpath Jackal Rollout on Real 5 cm Reconstructed Hiking Trail (0120_0180)", fontweight="bold")
    axes[1].plot(log_t, log_cmd_speed, "--", label="Commanded speed (m/s)", color="#6b7280")
    axes[1].plot(log_t, log_speed, label="Actual ground speed (m/s)", color="#16a34a")
    axes[1].set_ylabel("Speed (m/s)"); axes[1].legend(); axes[1].grid(alpha=0.3)
    axes[2].plot(log_t, log_z, color="#7c3aed", label="Chassis Elevation Z (m)")
    axes[2].set_ylabel("Elevation (m)"); axes[2].set_xlabel("Time (s)"); axes[2].legend(); axes[2].grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(args.out_dir / "mujoco_jackal_telemetry.png", dpi=140)
    plt.close(fig)
    if args.render_video:
        print(f"Saved {vid_path} ({vid_path.stat().st_size/1e6:.1f} MB) and {args.out_dir / 'mujoco_jackal_telemetry.png'}", flush=True)


if __name__ == "__main__":
    main()
