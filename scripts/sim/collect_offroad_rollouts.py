#!/usr/bin/env python3
"""Vectorized Isaac Lab off-road rollout collector for BEV world-model training.

Generates procedural rough off-road terrains (zero overlap with human hiking data) via
`isaaclab.terrains`, drives Clearpath Jackal, Clearpath Husky, or Ghost Robotics Vision 60
in parallel on GPU, rasterizes the terrain into the exact 5 cm BEV channels used by the
real hiking pipeline (`z_ground`, `z_roughness`, `obstacle_height`, `observed`), and logs
10 Hz proprioceptive & physical-outcome rollouts for world-model training.

Usage:
    OMNI_KIT_ACCEPT_EULA=YES .venv-isaacsim/bin/python scripts/sim/collect_offroad_rollouts.py \
        --robot jackal --num-envs 32 --steps 100 --friction 0.7 --out data/sim_rollouts/jackal_mu07.npz
"""
import argparse
import math
import os
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--robot", choices=["jackal", "husky", "vision60"], default="jackal")
parser.add_argument("--terrain", choices=["mixed", "rough_dirt", "slopes", "rocks_roots", "ruts_waves"], default="mixed")
parser.add_argument("--num-envs", type=int, default=32)
parser.add_argument("--steps", type=int, default=100, help="Logged 10 Hz steps (100 = 10s/env)")
parser.add_argument("--friction", type=float, default=0.75, help="Terrain static/dynamic friction mu")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--out", type=Path, default=Path("data/sim_rollouts/rollout.npz"))
parser.add_argument("--gui", action="store_true", help="Open interactive Isaac Sim viewport window (use small --num-envs like 4-8 on 8GB VRAM)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = not args_cli.gui

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np
import torch
from scipy.ndimage import gaussian_filter, percentile_filter

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.assets import Articulation
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.terrains import TerrainGeneratorCfg, TerrainImporterCfg
from isaaclab.utils import configclass

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robot_configs import ROBOT_SPECS, get_robot_cfg


def make_procedural_terrain_cfg(friction: float, terrain_mode: str = "mixed") -> TerrainImporterCfg:
    """Procedural off-road terrain suite matching outdoor trail geometry (slopes, rocks, ruts, uneven dirt)."""
    all_sub = {
        "rough_dirt": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.35, noise_range=(0.01, 0.11), noise_step=0.01, border_width=0.5,
        ),
        "slopes": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.25, slope_range=(0.06, 0.26), platform_width=2.0, border_width=0.5,
        ),
        "rocks_roots": terrain_gen.HfDiscreteObstaclesTerrainCfg(
            proportion=0.25, obstacle_height_mode="choice", obstacle_width_range=(0.15, 0.55),
            obstacle_height_range=(0.04, 0.20), num_obstacles=45, platform_width=2.0,
        ),
        "ruts_waves": terrain_gen.HfWaveTerrainCfg(
            proportion=0.15, amplitude_range=(0.03, 0.14), num_waves=4, border_width=0.5,
        ),
    }
    if terrain_mode == "mixed":
        sub_terrains = all_sub
    else:
        chosen = all_sub[terrain_mode]
        chosen.proportion = 1.0
        sub_terrains = {terrain_mode: chosen}

    gen_cfg = TerrainGeneratorCfg(
        size=(12.0, 12.0),
        border_width=10.0,
        num_rows=4,
        num_cols=4,
        horizontal_scale=0.05,  # Exact 5 cm horizontal resolution!
        vertical_scale=0.005,
        slope_threshold=0.75,
        use_cache=False,
        sub_terrains=sub_terrains,
    )
    return TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=gen_cfg,
        max_init_terrain_level=3,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=friction,
            dynamic_friction=friction * 0.9,
            restitution=0.05,
        ),
        debug_vis=False,
    )


def extract_ground_vertices_from_stage(stage, root_path: str = "/World/ground") -> np.ndarray:
    """Read world-space vertices of all UsdGeom.Mesh prims under root_path."""
    from pxr import Usd, UsdGeom
    xform_cache = UsdGeom.XformCache()
    all_pts = []
    root_prim = stage.GetPrimAtPath(root_path)
    for prim in Usd.PrimRange(root_prim):
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            pts = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float32)
            if len(pts) == 0:
                continue
            mat = np.asarray(xform_cache.GetLocalToWorldTransform(prim), dtype=np.float32)
            pts_w = pts @ mat[:3, :3] + mat[3, :3]
            all_pts.append(pts_w)
    if not all_pts:
        raise RuntimeError(f"No UsdGeom.Mesh found under {root_path}")
    return np.concatenate(all_pts, axis=0)


def rasterize_verts_to_5cm_bev(verts: np.ndarray, res: float = 0.05):
    """Rasterize the Isaac Lab procedural terrain vertices into the exact 5 cm BEV schema:
    z_ground, z_roughness (local IQR p75-p25), obstacle_height, observed."""
    xmin, ymin = float(verts[:, 0].min()), float(verts[:, 1].min())
    xmax, ymax = float(verts[:, 0].max()), float(verts[:, 1].max())
    nx = int(math.ceil((xmax - xmin) / res)) + 1
    ny = int(math.ceil((ymax - ymin) / res)) + 1

    ix = np.clip(np.floor((verts[:, 0] - xmin) / res).astype(np.int32), 0, nx - 1)
    iy = np.clip(np.floor((verts[:, 1] - ymin) / res).astype(np.int32), 0, ny - 1)
    flat = iy * nx + ix

    # Bin max/median z per 5 cm cell
    z_sum = np.zeros(ny * nx, dtype=np.float64)
    cnt = np.zeros(ny * nx, dtype=np.int32)
    np.add.at(z_sum, flat, verts[:, 2])
    np.add.at(cnt, flat, 1)
    obs = (cnt > 0).reshape(ny, nx)
    z_grid = np.where(obs, (z_sum / np.maximum(cnt, 1)).reshape(ny, nx), 0.0).astype(np.float32)

    # Local micro-roughness (IQR over 3x3 = 15cm neighborhood) & obstacle protrusion above 1m smooth surface
    z_p75 = percentile_filter(z_grid, percentile=75, size=3)
    z_p25 = percentile_filter(z_grid, percentile=25, size=3)
    z_roughness = np.clip(np.where(obs, z_p75 - z_p25, 0.0), 0.0, 1.0).astype(np.float32)

    w = obs.astype(np.float32)
    z_smooth = gaussian_filter(np.where(obs, z_grid, 0.0), sigma=8.0) / np.maximum(gaussian_filter(w, sigma=8.0), 1e-6)
    obstacle_height = np.clip(np.where(obs, z_grid - z_smooth, 0.0), 0.0, 1.0).astype(np.float32)

    return {
        "observed": obs,
        "z_ground": z_grid,
        "z_roughness": z_roughness,
        "obstacle_height": obstacle_height,
        "xmin": np.float32(xmin),
        "ymin": np.float32(ymin),
        "res": np.float32(res),
    }


def quat_wxyz_to_rpy(q: torch.Tensor):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = torch.asin(torch.clamp(2 * (w * y - z * x), -1.0, 1.0))
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def main():
    t0 = time.time()
    torch.manual_seed(args_cli.seed)
    np.random.seed(args_cli.seed)

    sim_cfg = sim_utils.SimulationCfg(dt=1.0 / 100.0, render_interval=10, device="cuda:0")
    sim = sim_utils.SimulationContext(sim_cfg)

    @configclass
    class OffroadSceneCfg(InteractiveSceneCfg):
        terrain = make_procedural_terrain_cfg(args_cli.friction, args_cli.terrain)
        robot = get_robot_cfg(args_cli.robot)

    scene_cfg = OffroadSceneCfg(num_envs=args_cli.num_envs, env_spacing=2.5)
    scene = InteractiveScene(scene_cfg)
    if args_cli.gui:
        cfg_light = sim_utils.DomeLightCfg(intensity=2200.0, color=(0.95, 0.97, 1.0))
        cfg_light.func("/World/DomeLight", cfg_light)
        cfg_sun = sim_utils.DistantLightCfg(intensity=3000.0, color=(1.0, 0.96, 0.88))
        cfg_sun.func("/World/SunLight", cfg_sun, orientation=(0.88, 0.32, 0.28, 0.20))
    sim.reset()

    robot: Articulation = scene["robot"]
    spec = ROBOT_SPECS[args_cli.robot]
    n_envs = args_cli.num_envs
    device = robot.device

    # Rasterize exact 5 cm BEV from the generated procedural terrain USD mesh
    verts_w = extract_ground_vertices_from_stage(sim.stage, "/World/ground")
    bev = rasterize_verts_to_5cm_bev(verts_w, res=0.05)

    # Spawn robots spread across terrain origins with exact ground-height Z offset
    origins = scene.terrain.env_origins.clone()  # (n_envs, 3)
    if origins.shape[0] != n_envs:
        origins = scene.env_origins.clone()
    root_state = robot.data.default_root_state.clone()
    root_state[:, :3] = origins
    root_state[:, 2] += spec["spawn_z"] + 0.08
    # Randomize initial yaw
    rand_yaw = torch.rand(n_envs, device=device) * 2.0 * math.pi
    root_state[:, 3] = torch.cos(rand_yaw * 0.5)
    root_state[:, 4] = 0.0
    root_state[:, 5] = 0.0
    root_state[:, 6] = torch.sin(rand_yaw * 0.5)
    robot.write_root_state_to_sim(root_state)
    robot.write_joint_state_to_sim(robot.data.default_joint_pos, robot.data.default_joint_vel)
    scene.write_data_to_sim()

    if args_cli.gui:
        p0 = origins[0].cpu().numpy()
        sim.set_camera_view(eye=[float(p0[0] + 6.0), float(p0[1] + 6.0), float(p0[2] + 4.5)], target=[float(p0[0]), float(p0[1]), float(p0[2] + 0.4)])

    # Let robots settle for 0.3s
    for _ in range(30):
        sim.step(render=False)
        scene.update(sim_cfg.dt)

    # Joint index lookup
    jnames = robot.joint_names
    if spec["kind"] == "skid_steer":
        left_ids = [i for i, n in enumerate(jnames) if "left" in n]
        right_ids = [i for i, n in enumerate(jnames) if "right" in n]
    else:
        jmap = {n: i for i, n in enumerate(jnames)}

    # Sample smooth piecewise-constant (v_cmd, omega_cmd) commands changing every 2.0s
    steps = args_cli.steps
    substeps = 10  # 100 Hz physics -> 10 Hz logging
    cmd_v = torch.empty((steps, n_envs), device=device)
    cmd_w = torch.empty((steps, n_envs), device=device)
    for t in range(0, steps, 20):
        t_end = min(steps, t + 20)
        v_seg = (torch.rand(n_envs, device=device) * 0.8 + 0.2) * spec["max_v"]
        w_seg = (torch.rand(n_envs, device=device) * 2.0 - 1.0) * (0.6 * spec["max_omega"])
        cmd_v[t:t_end] = v_seg
        cmd_w[t:t_end] = w_seg

    # Rollout buffers (T, N, ...)
    log_pos = np.zeros((steps, n_envs, 3), dtype=np.float32)
    log_rpy = np.zeros((steps, n_envs, 3), dtype=np.float32)
    log_vel_b = np.zeros((steps, n_envs, 3), dtype=np.float32)
    log_ang_b = np.zeros((steps, n_envs, 3), dtype=np.float32)
    log_acc_z = np.zeros((steps, n_envs), dtype=np.float32)
    log_slip = np.zeros((steps, n_envs), dtype=np.float32)
    log_tipped = np.zeros((steps, n_envs), dtype=bool)

    prev_vz = robot.data.root_lin_vel_w[:, 2].clone()
    sim_t = 0.0

    render_flag = bool(args_cli.gui)
    for t in range(steps):
        v_t = cmd_v[t]
        w_t = cmd_w[t]
        for sub_i in range(substeps):
            if spec["kind"] == "skid_steer":
                r = spec["wheel_radius"]
                W = spec["track_width"]
                wl = (v_t - 0.5 * W * w_t) / r
                wr = (v_t + 0.5 * W * w_t) / r
                vel_tgt = torch.zeros((n_envs, len(jnames)), device=device)
                for idx in left_ids:
                    vel_tgt[:, idx] = wl
                for idx in right_ids:
                    vel_tgt[:, idx] = wr
                robot.set_joint_velocity_target(vel_tgt)
            else:
                # Diagonal-pair CPG trotting gait for Ghost Vision 60
                phase = 2.0 * math.pi * 2.6 * sim_t
                pos_tgt = robot.data.default_joint_pos.clone()
                v_scale = (v_t / spec["max_v"]).clamp(0.0, 1.0)
                w_scale = (w_t / spec["max_omega"]).clamp(-1.0, 1.0)
                for leg, ph_off, side in [("FL", 0.0, 1.0), ("RR", 0.0, -1.0), ("FR", math.pi, -1.0), ("RL", math.pi, 1.0)]:
                    s = math.sin(phase + ph_off)
                    c = math.cos(phase + ph_off)
                    swing = max(0.0, s)
                    stride = (-0.34 * v_scale - 0.12 * side * w_scale) * c
                    pos_tgt[:, jmap[f"{leg}_hip_joint"]] = 0.06 * side * w_scale * swing
                    pos_tgt[:, jmap[f"{leg}_thigh_joint"]] = 0.62 + stride + 0.40 * swing
                    pos_tgt[:, jmap[f"{leg}_calf_joint"]] = -1.28 - 0.75 * swing
                robot.set_joint_position_target(pos_tgt)

            scene.write_data_to_sim()
            sim.step(render=(render_flag and sub_i == substeps - 1))
            scene.update(sim_cfg.dt)
            sim_t += sim_cfg.dt

        pos = robot.data.root_pos_w
        quat = robot.data.root_quat_w
        roll, pitch, yaw = quat_wxyz_to_rpy(quat)
        vel_b = robot.data.root_lin_vel_b
        ang_b = robot.data.root_ang_vel_b
        vz = robot.data.root_lin_vel_w[:, 2]
        acc_z = (vz - prev_vz) / (substeps * sim_cfg.dt)
        prev_vz = vz.clone()

        slip = torch.clamp(torch.abs(v_t - vel_b[:, 0]) / torch.clamp(torch.abs(v_t), min=0.25), 0.0, 2.0)
        tipped = (torch.abs(roll) > 0.78) | (torch.abs(pitch) > 0.78)  # > ~45 deg rollover

        log_pos[t] = pos.cpu().numpy()
        log_rpy[t] = torch.stack((roll, pitch, yaw), dim=-1).cpu().numpy()
        log_vel_b[t] = vel_b.cpu().numpy()
        log_ang_b[t] = ang_b.cpu().numpy()
        log_acc_z[t] = acc_z.cpu().numpy()
        log_slip[t] = slip.cpu().numpy()
        log_tipped[t] = tipped.cpu().numpy()

    args_cli.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args_cli.out,
        robot=args_cli.robot,
        terrain_mode=args_cli.terrain,
        friction=np.float32(args_cli.friction),
        dt_log=np.float32(0.1),
        pos_w=log_pos,
        rpy=log_rpy,
        vel_b=log_vel_b,
        ang_b=log_ang_b,
        acc_z=log_acc_z,
        slip_ratio=log_slip,
        tipped_over=log_tipped,
        cmd_v=cmd_v.cpu().numpy(),
        cmd_omega=cmd_w.cpu().numpy(),
        **bev,
    )
    dt_all = time.time() - t0
    mean_spd = float(np.abs(log_vel_b[:, :, 0]).mean())
    tip_rate = float(log_tipped.any(axis=0).mean() * 100.0)
    mean_slip = float(log_slip.mean())
    print(
        f"ROLLOUT_OK | robot={args_cli.robot} envs={n_envs} steps={steps} mu={args_cli.friction:.2f} | "
        f"mean_vx={mean_spd:.2f}m/s slip={mean_slip:.2f} tipped={tip_rate:.1f}% | "
        f"bev={bev['z_ground'].shape} | saved {args_cli.out} ({args_cli.out.stat().st_size/1e6:.2f} MB) in {dt_all:.1f}s",
        flush=True,
    )
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
