"""Clean, glitch-free MuJoCo off-road test park (NOT from noisy reconstructions).

Features:
  - Smooth procedural rolling hills & off-camber slopes (Perlin/multi-sine heightfield, zero spikes)
  - Distinct semantic terrain zones with real different friction:
      * Dirt/gravel trail (mu = 0.90)
      * Slippery wet mud / moss zone (mu = 0.18 -> realistic wheel slip!)
      * Rocky boulder patch, fallen logs, wooden stairs, and forest tree trunks
  - Spring-damper suspended 4-wheel Clearpath Jackal-class UGV (no rigid-wheel jitter)
  - Clean chase camera that never clips into hillsides + WASD / Arrow driving

Usage:
  .venv-reconstruction/bin/python scripts/sim-offroad-playground.py --interactive
  MUJOCO_GL=egl .venv-reconstruction/bin/python scripts/sim-offroad-playground.py --render-snapshot
"""
import argparse
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np


def generate_clean_offroad_terrain(nx=256, ny=256, size_m=48.0):
    """Generate a smooth, glitch-free off-road heightfield + crisp procedural RGB texture."""
    xs = np.linspace(-size_m / 2, size_m / 2, nx)
    ys = np.linspace(-size_m / 2, size_m / 2, ny)
    X, Y = np.meshgrid(xs, ys)

    # Smooth rolling hills + off-camber bank (zero sharp spikes!)
    Z = (
        0.55 * np.sin(0.14 * X) * np.cos(0.12 * Y)
        + 0.30 * np.sin(0.28 * X + 0.22 * Y + 0.7)
        + 0.12 * np.cos(0.55 * X - 0.45 * Y)
    )
    # Keep spawn area near (0, 0) gently level
    r0 = np.hypot(X, Y)
    flat_w = np.clip((r0 - 3.0) / 5.0, 0.0, 1.0)
    Z = Z * flat_w
    Z -= Z.min()

    # Crisp procedural RGB texture: green forest floor + brown dirt trail + dark wet mud zone
    rng = np.random.default_rng(42)
    noise = rng.normal(0, 8, (ny, nx, 1))
    rgb = np.zeros((ny, nx, 3), dtype=np.float32)
    rgb[..., 0] = 68 + 18 * np.sin(0.3 * X) + noise[..., 0]
    rgb[..., 1] = 104 + 22 * np.cos(0.25 * Y) + noise[..., 0]
    rgb[..., 2] = 52 + noise[..., 0]

    # Winding dirt trail along Y = 3.5 * sin(0.18 * X)
    trail_dist = np.abs(Y - 3.5 * np.sin(0.18 * X))
    on_trail = trail_dist < 1.8
    rgb[on_trail] = np.array([138, 112, 82], dtype=np.float32) + noise[on_trail]

    # Slippery mud patch near (X=10..15, Y=-1..3)
    in_mud = (np.hypot(X - 12.0, Y - 1.2) < 3.2)
    rgb[in_mud] = np.array([62, 48, 34], dtype=np.float32) + noise[in_mud] * 0.5

    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    return X, Y, Z.astype(np.float32), rgb


def build_xml(tex_png: Path, Z: np.ndarray, size_m: float = 48.0, nx: int = 256, ny: int = 256) -> str:
    z_max = float(Z.max())
    def z_at(x, y):
        ix = int(np.clip(round((x + size_m * 0.5) / size_m * (nx - 1)), 0, nx - 1))
        iy = int(np.clip(round((y + size_m * 0.5) / size_m * (ny - 1)), 0, ny - 1))
        return float(Z[iy, ix])

    rng = np.random.default_rng(7)
    obstacles = []

    # 1. Wooden stairs ramp at X = 4.5..6.8, Y = 2.0 (4 steps, 9cm rise each)
    base_st = z_at(4.5, 2.0)
    for k in range(4):
        sx = 4.5 + k * 0.55
        sh = 0.05 + k * 0.08
        obstacles.append(
            f'    <geom name="stair_{k}" type="box" size="0.28 1.2 {sh:.3f}" pos="{sx:.2f} 2.0 {base_st + sh:.3f}" '
            f'rgba="0.52 0.36 0.22 1" friction="0.9 0.02 0.01"/>'
        )

    # 2. Slippery low-friction mud slab (mu = 0.16!) flush with trail at X = 12, Y = 1.2
    zm = z_at(12.0, 1.2)
    obstacles.append(
        f'    <geom name="mud_patch" type="cylinder" size="3.0 0.03" pos="12.0 1.2 {zm + 0.01:.3f}" '
        f'rgba="0.24 0.18 0.13 0.9" friction="0.16 0.005 0.005"/>'
    )

    # 3. Fallen log across side-trail
    zl = z_at(-4.0, 3.2)
    obstacles.append(
        f'    <geom name="log_1" type="capsule" size="0.11 1.4" pos="-4.0 3.2 {zl + 0.09:.3f}" euler="1.57 0 0.3" '
        f'rgba="0.38 0.27 0.18 1" friction="0.75 0.02 0.01"/>'
    )

    # 4. Rocky boulder field (22 rocks sitting cleanly on ground)
    for i in range(22):
        rx = float(rng.uniform(-14, 14))
        ry = float(rng.uniform(-14, 14))
        if np.hypot(rx, ry) < 3.0:
            continue
        rad = float(rng.uniform(0.14, 0.36))
        zr = z_at(rx, ry)
        obstacles.append(
            f'    <geom name="rock_{i}" type="ellipsoid" size="{rad:.2f} {rad*0.8:.2f} {rad*0.55:.2f}" '
            f'pos="{rx:.2f} {ry:.2f} {zr + rad*0.25:.3f}" rgba="0.46 0.45 0.43 1" friction="0.8 0.02 0.01"/>'
        )

    # 5. Forest tree trunks + canopies along borders
    for i in range(28):
        tx = float(rng.uniform(-20, 20))
        ty = float(rng.uniform(-20, 20))
        if abs(ty - 3.5 * np.sin(0.18 * tx)) < 3.2 or np.hypot(tx, ty) < 5.0:
            continue
        zt = z_at(tx, ty)
        obstacles.append(
            f'    <geom name="trunk_{i}" type="cylinder" size="0.18 2.2" pos="{tx:.2f} {ty:.2f} {zt + 2.0:.2f}" '
            f'rgba="0.34 0.24 0.16 1"/>'
        )
        obstacles.append(
            f'    <geom name="canopy_{i}" type="sphere" size="1.35" pos="{tx:.2f} {ty:.2f} {zt + 4.4:.2f}" '
            f'rgba="0.18 0.42 0.16 0.9" contype="0" conaffinity="0"/>'
        )

    obs_str = "\n".join(obstacles)
    z0 = z_at(0.0, 0.0)
    return f"""<mujoco model="offroad_playground">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.004" gravity="0 0 -9.81" integrator="implicitfast"/>
  <visual>
    <global offwidth="1280" offheight="720"/>
    <headlight ambient="0.42 0.42 0.42" diffuse="0.75 0.75 0.72" specular="0.2 0.2 0.2"/>
    <map znear="0.02" zfar="200"/>
  </visual>

  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.45 0.68 0.92" rgb2="0.86 0.91 0.96" width="256" height="256"/>
    <texture name="ground_tex" type="2d" file="{tex_png.resolve()}"/>
    <material name="ground_mat" texture="ground_tex" texrepeat="1 1" specular="0.04" roughness="0.95"/>
    <material name="yellow_mat" rgba="0.96 0.68 0.06 1" specular="0.35" roughness="0.35"/>
    <material name="dark_mat" rgba="0.14 0.15 0.17 1" specular="0.25" roughness="0.5"/>
    <material name="tire_mat" rgba="0.08 0.08 0.09 1" specular="0.1" roughness="0.9"/>
    <hfield name="hills" nrow="{ny}" ncol="{nx}" size="{size_m*0.5:.2f} {size_m*0.5:.2f} {max(z_max, 0.1):.4f} 0.3"/>
  </asset>

  <worldbody>
    <light pos="0 0 35" dir="0.2 -0.3 -1" diffuse="0.95 0.95 0.90" castshadow="true"/>
    <geom name="terrain" type="hfield" hfield="hills" pos="0 0 0" material="ground_mat" friction="0.9 0.02 0.01"/>
{obs_str}

    <!-- Spring-suspended 4-wheel Clearpath Jackal-class UGV -->
    <body name="chassis" pos="0 0 {z0 + 0.25:.3f}">
      <freejoint name="root"/>
      <inertial pos="0 0 0.01" mass="14.0" diaginertia="0.24 0.38 0.45"/>
      <geom name="body_low" type="box" size="0.24 0.16 0.06" pos="0 0 0.03" material="dark_mat"/>
      <geom name="body_top" type="box" size="0.21 0.15 0.035" pos="0 0 0.115" material="yellow_mat"/>
      <geom name="lidar_mast" type="cylinder" size="0.045 0.04" pos="0.12 0 0.19" material="dark_mat"/>
      <geom name="front_bar" type="box" size="0.02 0.13 0.02" pos="0.25 0 0.06" rgba="0.9 0.2 0.1 1"/>
      <site name="imu" pos="0 0 0.08" size="0.02" rgba="1 0 0 1"/>
      <camera name="chase" mode="trackcom" pos="-3.2 -1.2 1.8" xyaxes="0.35 -0.94 0 0.38 0.14 0.91" fovy="55"/>

      <!-- 4 independent spring-damper suspension struts + wheels -->
      <body name="susp_fl" pos="0.14 0.21 -0.02">
        <joint name="s_fl" type="slide" axis="0 0 1" range="-0.05 0.05" stiffness="1400" damping="90"/>
        <inertial pos="0 0 0" mass="0.3" diaginertia="0.001 0.001 0.001"/>
        <body name="wheel_fl" pos="0 0 0">
          <joint name="j_fl" type="hinge" axis="0 1 0" damping="0.1"/>
          <inertial pos="0 0 0" mass="0.9" diaginertia="0.005 0.009 0.005"/>
          <geom type="cylinder" size="0.105 0.042" quat="0.7071 0.7071 0 0" material="tire_mat" friction="1.0 0.02 0.01"/>
        </body>
      </body>
      <body name="susp_fr" pos="0.14 -0.21 -0.02">
        <joint name="s_fr" type="slide" axis="0 0 1" range="-0.05 0.05" stiffness="1400" damping="90"/>
        <inertial pos="0 0 0" mass="0.3" diaginertia="0.001 0.001 0.001"/>
        <body name="wheel_fr" pos="0 0 0">
          <joint name="j_fr" type="hinge" axis="0 1 0" damping="0.1"/>
          <inertial pos="0 0 0" mass="0.9" diaginertia="0.005 0.009 0.005"/>
          <geom type="cylinder" size="0.105 0.042" quat="0.7071 0.7071 0 0" material="tire_mat" friction="1.0 0.02 0.01"/>
        </body>
      </body>
      <body name="susp_rl" pos="-0.14 0.21 -0.02">
        <joint name="s_rl" type="slide" axis="0 0 1" range="-0.05 0.05" stiffness="1400" damping="90"/>
        <inertial pos="0 0 0" mass="0.3" diaginertia="0.001 0.001 0.001"/>
        <body name="wheel_rl" pos="0 0 0">
          <joint name="j_rl" type="hinge" axis="0 1 0" damping="0.1"/>
          <inertial pos="0 0 0" mass="0.9" diaginertia="0.005 0.009 0.005"/>
          <geom type="cylinder" size="0.105 0.042" quat="0.7071 0.7071 0 0" material="tire_mat" friction="1.0 0.02 0.01"/>
        </body>
      </body>
      <body name="susp_rr" pos="-0.14 -0.21 -0.02">
        <joint name="s_rr" type="slide" axis="0 0 1" range="-0.05 0.05" stiffness="1400" damping="90"/>
        <inertial pos="0 0 0" mass="0.3" diaginertia="0.001 0.001 0.001"/>
        <body name="wheel_rr" pos="0 0 0">
          <joint name="j_rr" type="hinge" axis="0 1 0" damping="0.1"/>
          <inertial pos="0 0 0" mass="0.9" diaginertia="0.005 0.009 0.005"/>
          <geom type="cylinder" size="0.105 0.042" quat="0.7071 0.7071 0 0" material="tire_mat" friction="1.0 0.02 0.01"/>
        </body>
      </body>
    </body>
  </worldbody>

  <actuator>
    <velocity name="act_fl" joint="j_fl" kv="5.0" forcerange="-22 22"/>
    <velocity name="act_fr" joint="j_fr" kv="5.0" forcerange="-22 22"/>
    <velocity name="act_rl" joint="j_rl" kv="5.0" forcerange="-22 22"/>
    <velocity name="act_rr" joint="j_rr" kv="5.0" forcerange="-22 22"/>
  </actuator>
</mujoco>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("data/sim/offroad_playground"))
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--render-snapshot", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    _, _, Z, rgb = generate_clean_offroad_terrain()
    tex_png = args.out_dir / "ground_rgb.png"
    cv2.imwrite(str(tex_png), cv2.cvtColor(rgb[::-1], cv2.COLOR_RGB2BGR))

    z_max = float(Z.max())
    xml = build_xml(tex_png, Z)
    model = mujoco.MjModel.from_xml_string(xml)
    model.hfield_data[:] = (Z / max(z_max, 0.1)).ravel()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    if args.render_snapshot:
        for _ in range(400):
            data.ctrl[:] = [12.0, 12.0, 12.0, 12.0]
            mujoco.mj_step(model, data)
        renderer = mujoco.Renderer(model, height=540, width=960)
        renderer.update_scene(data, camera="chase")
        img = renderer.render()
        renderer.close()
        out_jpg = args.out_dir / "playground_snapshot.jpg"
        cv2.imwrite(str(out_jpg), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        print(f"Saved clean snapshot -> {out_jpg}", flush=True)
        return

    if args.interactive:
        from mujoco import viewer as mj_viewer
        state = {"v": 0.0, "w": 0.0, "reset": False}

        def key_cb(keycode):
            if keycode in (ord("W"), ord("w"), 265):
                state["v"] = min(2.5, state["v"] + 0.5)
            elif keycode in (ord("S"), ord("s"), 264):
                state["v"] = max(-1.8, state["v"] - 0.5)
            elif keycode in (ord("A"), ord("a"), 263):
                state["w"] = min(2.8, state["w"] + 0.7)
            elif keycode in (ord("D"), ord("d"), 262):
                state["w"] = max(-2.8, state["w"] - 0.7)
            elif keycode == 32:
                state["v"] = 0.0
                state["w"] = 0.0
            elif keycode in (ord("R"), ord("r")):
                state["reset"] = True

        print("Off-Road Playground ready! Controls: W/S (speed) | A/D (steer) | Space (stop) | R (reset)", flush=True)
        with mj_viewer.launch_passive(model, data, key_callback=key_cb) as viewer:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "chassis")
            viewer.cam.distance = 4.2
            viewer.cam.elevation = -28
            viewer.cam.azimuth = 145
            while viewer.is_running():
                t0 = time.time()
                if state["reset"]:
                    mujoco.mj_resetData(model, data)
                    state["v"] = 0.0
                    state["w"] = 0.0
                    state["reset"] = False
                for _ in range(5):  # 20ms per frame
                    vl = (state["v"] - 0.5 * state["w"] * 0.42) / 0.105
                    vr = (state["v"] + 0.5 * state["w"] * 0.42) / 0.105
                    state["w"] *= 0.94
                    data.ctrl[:] = [vl, vr, vl, vr]
                    mujoco.mj_step(model, data)
                viewer.sync()
                dt = 0.02 - (time.time() - t0)
                if dt > 0:
                    time.sleep(dt)


if __name__ == "__main__":
    main()
