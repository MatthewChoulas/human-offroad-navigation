"""Project frozen Meta DINOv3 ViT-S/16 patch features from perspective keyframes
onto the 5 cm gravity-aligned BEV ground surface for both hiking clips
(0120_0180 and 0900_0960), fit a shared PCA across both clips, and render
side-by-side Global & Ego-Centric BEV visualizations.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
import numpy as np
from plyfile import PlyData
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F

# Allow importing build-bev-map helpers & vipe DINOv3
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_dinov3_vits16(ckpt_path: Path, device: str):
    from vipe.priors.depth.dap.dino import make_dinov3_backbone
    backbone = make_dinov3_backbone("vits")
    sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "model" in sd:
        sd = sd["model"]
    backbone.load_state_dict(sd, strict=True)
    backbone = backbone.to(device).eval()
    return backbone


def load_ply(path: Path):
    ply = PlyData.read(str(path))
    v = ply["vertex"]
    xyz = np.column_stack((v["x"], v["y"], v["z"])).astype(np.float32)
    rgb = np.column_stack((v["red"], v["green"], v["blue"])).astype(np.uint8)
    return xyz, rgb


def build_gravity_frame(cam_pos: np.ndarray, g_world_up: np.ndarray):
    z_up = g_world_up / (np.linalg.norm(g_world_up) + 1e-9)
    delta = cam_pos[-1] - cam_pos[0]
    x_fwd = delta - np.dot(delta, z_up) * z_up
    x_fwd /= np.linalg.norm(x_fwd) + 1e-9
    y_left = np.cross(z_up, x_fwd)
    y_left /= np.linalg.norm(y_left) + 1e-9
    return np.vstack((x_fwd, y_left, z_up))


def estimate_ground_contact(pts_g: np.ndarray, cam_g: np.ndarray):
    step = max(1, len(pts_g) // 1_500_000)
    sub = pts_g[::step]
    tree = cKDTree(sub[:, :2])
    z_gnd = np.full(len(cam_g), np.nan, dtype=np.float64)
    for i, c in enumerate(cam_g):
        idxs = tree.query_ball_point(c[:2], r=1.2)
        if not idxs:
            continue
        zs = sub[idxs, 2]
        valid = zs[(zs < c[2] - 0.5) & (zs > c[2] - 2.5)]
        if len(valid) >= 15:
            z_gnd[i] = np.percentile(valid, 15)
    valid_mask = np.isfinite(z_gnd)
    t = np.arange(len(cam_g))
    z_gnd = np.interp(t, t[valid_mask], z_gnd[valid_mask])
    cam_height = float(np.median(cam_g[valid_mask, 2] - z_gnd[valid_mask]))
    z_gnd = gaussian_filter1d(z_gnd, sigma=5.0, mode="nearest")
    return z_gnd, cam_height


def rasterize_bev(pts_g, rgb, cam_g, z_gnd, res=0.05, margin=8.0):
    xmin, xmax = float(cam_g[:, 0].min() - margin), float(cam_g[:, 0].max() + margin)
    ymin, ymax = float(cam_g[:, 1].min() - margin), float(cam_g[:, 1].max() + margin)
    nx = int(np.ceil((xmax - xmin) / res))
    ny = int(np.ceil((ymax - ymin) / res))

    in_xy = (pts_g[:, 0] >= xmin) & (pts_g[:, 0] < xmax) & (pts_g[:, 1] >= ymin) & (pts_g[:, 1] < ymax)
    p, c = pts_g[in_xy], rgb[in_xy]

    traj_tree = cKDTree(cam_g[:, :2])
    _, nearest_t = traj_tree.query(p[:, :2], workers=-1)
    ref_z = z_gnd[nearest_t]
    keep = (p[:, 2] >= ref_z - 2.5) & (p[:, 2] <= ref_z + 2.2)
    p, c = p[keep], c[keep]

    ix = np.clip(((p[:, 0] - xmin) / res).astype(np.int32), 0, nx - 1)
    iy = np.clip(((p[:, 1] - ymin) / res).astype(np.int32), 0, ny - 1)
    cell_id = iy * nx + ix

    order = np.lexsort((p[:, 2], cell_id))
    cid_s, z_s, c_s = cell_id[order], p[order, 2], c[order].astype(np.float32)
    uniq_cid, start_idx, counts = np.unique(cid_s, return_index=True, return_counts=True)
    good = counts >= 2
    u_cid, s_idx, cnt = uniq_cid[good], start_idx[good], counts[good]

    z_p10 = np.full(nx * ny, np.nan, dtype=np.float32)
    z_p25 = np.full(nx * ny, np.nan, dtype=np.float32)
    z_p75 = np.full(nx * ny, np.nan, dtype=np.float32)
    z_p95 = np.full(nx * ny, np.nan, dtype=np.float32)
    z_p10[u_cid] = z_s[s_idx + np.floor(0.10 * (cnt - 1)).astype(np.int64)]
    z_p25[u_cid] = z_s[s_idx + np.floor(0.25 * (cnt - 1)).astype(np.int64)]
    z_p75[u_cid] = z_s[s_idx + np.floor(0.75 * (cnt - 1)).astype(np.int64)]
    z_p95[u_cid] = z_s[s_idx + np.floor(0.95 * (cnt - 1)).astype(np.int64)]

    cell_z10_per_pt = z_p10[cid_s]
    near_gnd = np.isfinite(cell_z10_per_pt) & (z_s <= cell_z10_per_pt + 0.30)
    cid_g, c_g = cid_s[near_gnd], c_s[near_gnd]
    rgb_sum = np.zeros((nx * ny, 3), dtype=np.float64)
    rgb_cnt = np.bincount(cid_g, minlength=nx * ny)
    for ch in range(3):
        rgb_sum[:, ch] = np.bincount(cid_g, weights=c_g[:, ch], minlength=nx * ny)
    rgb_bev = np.zeros((nx * ny, 3), dtype=np.uint8)
    has_rgb = rgb_cnt > 0
    rgb_bev[has_rgb] = np.clip(rgb_sum[has_rgb] / rgb_cnt[has_rgb, None], 0, 255).astype(np.uint8)

    z_gnd_map = z_p10.reshape(ny, nx)
    obs_map = np.isfinite(z_gnd_map)
    obst_map = np.where(obs_map, np.clip(z_p95.reshape(ny, nx) - z_gnd_map, 0.0, 2.5), np.nan).astype(np.float32)
    z_rough_map = np.where(obs_map, np.clip((z_p75 - z_p25).reshape(ny, nx), 0.0, 1.0), np.nan).astype(np.float32)

    w = obs_map.astype(np.float32)
    z_filled = np.where(obs_map, z_gnd_map, 0.0)
    sigma_s = max(1.5, 0.20 / res)
    z_smooth = gaussian_filter(z_filled, sigma=sigma_s) / np.maximum(gaussian_filter(w, sigma=sigma_s), 1e-6)
    dz_dy, dz_dx = np.gradient(z_smooth, res, res)
    slope_deg = np.where(obs_map, np.degrees(np.arctan(np.hypot(dz_dx, dz_dy))), np.nan).astype(np.float32)

    return {
        "xmin": xmin, "ymin": ymin, "res": res, "nx": nx, "ny": ny,
        "z_ground": z_gnd_map, "obstacle_height": obst_map, "z_roughness": z_rough_map, "slope_deg": slope_deg,
        "rgb": rgb_bev.reshape(ny, nx, 3), "observed": obs_map,
    }


@torch.no_grad()
def project_dinov3_to_bev(backbone, video_path: Path, poses: np.ndarray, fx_1920: float, bev: dict,
                          R_align: np.ndarray, p0: np.ndarray, device: str, stride: int = 5,
                          mask_dynamic: bool = True, dilate_px: int = 15):
    """Extract DINOv3 ViT-S/16 features on keyframes (1024x576 -> 64x36x384) and
    inverse-project every observed 5 cm BEV ground cell into the nearest unobstructed keyframes."""
    W_orig, H_orig = 1920, 1080
    W_in, H_in = 1024, 576  # exact multiples of 16 -> 64 x 36 patches
    Ph, Pw = H_in // 16, W_in // 16
    sx, sy = W_in / W_orig, H_in / H_orig
    fx, fy = fx_1920 * sx, fx_1920 * sy
    cx, cy = W_in * 0.5, H_in * 0.5

    # Read keyframes
    cap = cv2.VideoCapture(str(video_path))
    kf_idxs = list(range(0, len(poses), stride))
    imgs = []
    for idx in kf_idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(cv2.resize(bgr, (W_in, H_in), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        imgs.append(rgb)
    cap.release()
    kf_idxs = kf_idxs[:len(imgs)]

    # Run DINOv3 in batches on GPU
    t0 = time.time()
    mean = IMAGENET_MEAN.to(device)
    std = IMAGENET_STD.to(device)
    feat_maps = []
    bs = 16
    for i in range(0, len(imgs), bs):
        batch = torch.from_numpy(np.stack(imgs[i:i+bs])).permute(0, 3, 1, 2).float().to(device) / 255.0
        batch = (batch - mean) / std
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            tok1 = backbone.get_intermediate_layers(batch, n=1, reshape=False, norm=True)[0]
            tok2 = backbone.get_intermediate_layers(torch.flip(batch, dims=[-1]), n=1, reshape=False, norm=True)[0]
        fmap1 = tok1.float().transpose(1, 2).reshape(-1, 384, Ph, Pw)
        fmap2 = torch.flip(tok2.float().transpose(1, 2).reshape(-1, 384, Ph, Pw), dims=[-1])
        fmap = 0.5 * (fmap1 + fmap2)
        feat_maps.append(fmap.cpu())
    feat_maps = torch.cat(feat_maps, dim=0)  # (K, 384, 36, 64)
    print(f"  Extracted DINOv3 features for {len(kf_idxs)} keyframes ({Ph}x{Pw}x384) in {time.time()-t0:.2f}s", flush=True)

    # Optional dynamic-actor mask (person=15, dog=12, bicycle=2, horse=13) so hikers never paint the ground BEV
    dyn_masks_t = None
    if mask_dynamic:
        from torchvision.models.segmentation import deeplabv3_resnet50, DeepLabV3_ResNet50_Weights
        t_seg = time.time()
        seg_model = deeplabv3_resnet50(weights=DeepLabV3_ResNet50_Weights.DEFAULT).eval().to(device)
        w_seg, h_seg = 640, 360
        kernel = np.ones((dilate_px, dilate_px), np.uint8) if dilate_px > 0 else None
        dm_list = []
        for i in range(0, len(imgs), bs):
            b_np = np.stack([cv2.resize(im, (w_seg, h_seg), interpolation=cv2.INTER_AREA) for im in imgs[i:i+bs]])
            xb = (torch.from_numpy(b_np).permute(0, 3, 1, 2).float().to(device) / 255.0 - mean) / std
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                pr = seg_model(xb)["out"].argmax(1).cpu().numpy()
            for p in pr:
                dyn = ((p == 15) | (p == 12) | (p == 2) | (p == 13)).astype(np.uint8)
                if kernel is not None and dyn.any():
                    dyn = cv2.dilate(dyn, kernel)
                dm_list.append(cv2.resize(dyn, (W_in, H_in), interpolation=cv2.INTER_NEAREST).astype(bool))
        del seg_model
        if device == "cuda":
            torch.cuda.empty_cache()
        dyn_masks_t = [torch.from_numpy(m).to(device) for m in dm_list]
        pct_m = 100.0 * sum(m.mean() for m in dm_list) / max(len(dm_list), 1)
        print(f"  Dynamic actor mask for DINOv3 BEV in {time.time()-t_seg:.2f}s ({pct_m:.2f}% pixels masked)", flush=True)

    # Build 3D MetricTrail-world coordinates of every observed BEV ground cell
    iy, ix = np.where(bev["observed"])
    xg = bev["xmin"] + (ix + 0.5) * bev["res"]
    yg = bev["ymin"] + (iy + 0.5) * bev["res"]
    zg = bev["z_ground"][iy, ix]
    P_g = np.column_stack((xg, yg, zg)).astype(np.float64)
    P_w = p0[None] + P_g @ R_align  # inverse of (P_w - p0) @ R_align.T
    P_w_t = torch.from_numpy(P_w.astype(np.float32)).to(device)  # (M, 3)
    M = len(P_w_t)

    feat_acc = torch.zeros((M, 384), dtype=torch.float32, device=device)
    w_acc = torch.zeros((M, 1), dtype=torch.float32, device=device)

    t1 = time.time()
    for k_i, fi in enumerate(kf_idxs):
        pose = poses[fi]
        R_c2w = torch.from_numpy(pose[:3, :3].astype(np.float32)).to(device)
        t_c2w = torch.from_numpy(pose[:3, 3].astype(np.float32)).to(device)
        # World -> camera: P_c = (P_w - t) @ R_c2w
        P_c = (P_w_t - t_c2w[None]) @ R_c2w
        z = P_c[:, 2]
        in_z = (z >= 1.2) & (z <= 9.0)
        if not in_z.any():
            continue
        idx_z = torch.where(in_z)[0]
        pc = P_c[idx_z]
        u = fx * (pc[:, 0] / pc[:, 2]) + cx
        v = fy * (pc[:, 1] / pc[:, 2]) + cy
        in_img = (u >= 8) & (u <= W_in - 8) & (v >= 8) & (v <= H_in - 8)
        if not in_img.any():
            continue
        idx_v = idx_z[in_img]
        u_v, v_v, z_v = u[in_img], v[in_img], pc[in_img, 2]
        if dyn_masks_t is not None:
            not_dyn = ~dyn_masks_t[k_i][v_v.long().clamp(0, H_in - 1), u_v.long().clamp(0, W_in - 1)]
            if not not_dyn.any():
                continue
            idx_v, u_v, v_v, z_v = idx_v[not_dyn], u_v[not_dyn], v_v[not_dyn], z_v[not_dyn]

        # Normalized grid [-1, 1] for grid_sample on (1, 384, Ph, Pw)
        gx = (u_v / (W_in - 1.0)) * 2.0 - 1.0
        gy = (v_v / (H_in - 1.0)) * 2.0 - 1.0
        grid = torch.stack((gx, gy), dim=-1).view(1, -1, 1, 2)
        fmap_k = feat_maps[k_i : k_i + 1].to(device)
        sampled = F.grid_sample(fmap_k, grid, mode="bilinear", align_corners=False)  # (1, 384, N, 1)
        sampled = sampled[0, :, :, 0].T  # (N, 384)

        # Closer views have sharper ground resolution & fewer occlusions
        wt = torch.exp(-z_v / 2.5).unsqueeze(1)
        feat_acc.index_add_(0, idx_v, sampled * wt)
        w_acc.index_add_(0, idx_v, wt)

    valid_f = (w_acc[:, 0] > 1e-6)
    feats = torch.zeros_like(feat_acc)
    feats[valid_f] = feat_acc[valid_f] / w_acc[valid_f]
    feats[valid_f] = F.normalize(feats[valid_f], dim=-1)
    cov_pct = float(valid_f.float().mean().item() * 100.0)
    print(f"  Projected DINOv3 onto {M:,} BEV cells ({cov_pct:.1f}% covered) in {time.time()-t1:.2f}s", flush=True)
    return iy, ix, feats.cpu().numpy(), valid_f.cpu().numpy()


def hillshade_elevation(z_rel, res, vmin=-1.5, vmax=1.5):
    valid = np.isfinite(z_rel)
    z_clean = np.where(valid, z_rel, np.nanmedian(z_rel) if valid.any() else 0.0)
    ls = LightSource(azdeg=315, altdeg=38)
    shaded = ls.shade(z_clean, cmap=plt.get_cmap("terrain"), blend_mode="soft", vert_exag=2.5, dx=res, dy=res, vmin=vmin, vmax=vmax)
    rgb = (shaded[..., :3] * 255).astype(np.uint8)
    rgb[~valid] = (20, 20, 24)
    return rgb


def extract_ego_rgb_and_fields(bev, dino_rgb_map, cx, cy, cz_gnd, yaw, x_range=(-2.8, 10.0), y_range=(-6.4, 6.4), res=0.05):
    W = int(round((y_range[1] - y_range[0]) / res))
    H = int(round((x_range[1] - x_range[0]) / res))
    xs = np.linspace(x_range[1] - 0.5 * res, x_range[0] + 0.5 * res, H)
    ys = np.linspace(y_range[1] - 0.5 * res, y_range[0] + 0.5 * res, W)
    xg, yg = np.meshgrid(xs, ys, indexing="ij")
    cos_y, sin_y = np.cos(yaw), np.sin(yaw)
    wx = cx + cos_y * xg - sin_y * yg
    wy = cy + sin_y * xg + cos_y * yg
    ix = np.round((wx - bev["xmin"]) / bev["res"]).astype(np.int32)
    iy = np.round((wy - bev["ymin"]) / bev["res"]).astype(np.int32)
    valid = (ix >= 0) & (ix < bev["nx"]) & (iy >= 0) & (iy < bev["ny"])
    ix_c = np.clip(ix, 0, bev["nx"] - 1)
    iy_c = np.clip(iy, 0, bev["ny"] - 1)
    obs = valid & bev["observed"][iy_c, ix_c]
    z_rel = np.where(obs, bev["z_ground"][iy_c, ix_c] - cz_gnd, np.nan).astype(np.float32)
    rgb = np.where(obs[..., None], bev["rgb"][iy_c, ix_c], 20).astype(np.uint8)
    dino = np.where(obs[..., None], dino_rgb_map[iy_c, ix_c], 20).astype(np.uint8)
    return z_rel, rgb, dino


def world_path_to_ego_px(path_xy, cx, cy, yaw, x_range=(-2.8, 10.0), y_range=(-6.4, 6.4), res=0.05):
    dx, dy = path_xy[:, 0] - cx, path_xy[:, 1] - cy
    cos_y, sin_y = np.cos(yaw), np.sin(yaw)
    ex = cos_y * dx + sin_y * dy
    ey = -sin_y * dx + cos_y * dy
    return np.column_stack(((y_range[1] - ey) / res, (x_range[1] - ex) / res))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--res", type=float, default=0.05)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt = args.project / "torch-cache/hub/checkpoints/dinov3_vits16_pretrain_lvd1689m-08c60483.pth"
    print(f"Loading DINOv3 ViT-S/16 on {device}...", flush=True)
    backbone = load_dinov3_vits16(ckpt, device)

    clips = [
        {
            "name": "0120_0180",
            "title": "Hiking 0120_0180 (Trailhead Stairs -> Rocky Forest Climb)",
            "video": args.project / "data/atoSBS5R6Ag_0120_0180_1080p10.mp4",
            "ply": args.project / "mapanything_results/atoSBS5R6Ag_0120_0180_1080p10/atoSBS5R6Ag_0120_0180_1080p10_mapanything.ply",
            "pose_npz": args.project / "vipe_results/atoSBS5R6Ag_0120_0180_1080p10/pose/atoSBS5R6Ag_0120_0180_1080p10.npz",
            "geocalib_npz": args.project / "geocalib_results/hiking_0120_0180_geocalib.npz",
            "fx_1920": 802.1,
            "sample_frames": [210, 420, 480, 540],
        },
        {
            "name": "0900_0960",
            "title": "Hiking 0900_0960 (GeoCalib-Guided Steep Rocky Mountain Ridge)",
            "video": args.project / "data/atoSBS5R6Ag_0900_0960_1080p10.mp4",
            "ply": args.project / "mapanything_results/atoSBS5R6Ag_0900_0960_1080p10_geocalib/atoSBS5R6Ag_0900_0960_1080p10_mapanything_geocalib.ply",
            "pose_npz": args.project / "vipe_results/atoSBS5R6Ag_0900_0960_1080p10_geocalib/pose/atoSBS5R6Ag_0900_0960_1080p10.npz",
            "geocalib_npz": args.project / "geocalib_results/hiking_0900_0960_geocalib.npz",
            "fx_1920": 804.91,
            "sample_frames": [80, 220, 380, 500],
        },
    ]

    # Step 1: Build 5 cm BEV + project DINOv3 for both clips
    data = []
    for c in clips:
        print(f"\n=== Processing {c['name']} ===", flush=True)
        pts, rgb = load_ply(c["ply"])
        poses = np.load(c["pose_npz"])["data"].astype(np.float64)
        gc = np.load(c["geocalib_npz"])
        # Recompute world gravity in this exact pose frame
        idxs_gc = gc["idxs"]
        g_cam = gc["g_cam"]
        g_w = np.einsum("nij,nj->ni", poses[idxs_gc, :3, :3], g_cam)
        g_w /= np.linalg.norm(g_w, axis=1, keepdims=True) + 1e-9
        mu = np.median(g_w, axis=0); mu /= np.linalg.norm(mu)
        for _ in range(20):
            w = 1.0 / np.linalg.norm(g_w - mu[None], axis=1).clip(min=1e-4)
            mu = (w[:, None] * g_w).sum(axis=0); mu /= np.linalg.norm(mu)

        cam_pos = poses[:, :3, 3]
        R_align = build_gravity_frame(cam_pos, mu)
        p0 = cam_pos[0].copy()
        pts_g = ((pts.astype(np.float64) - p0) @ R_align.T).astype(np.float32)
        cam_g = (cam_pos - p0) @ R_align.T
        cam_fwd_g = poses[:, :3, 2] @ R_align.T
        yaw = gaussian_filter1d(np.unwrap(np.arctan2(cam_fwd_g[:, 1], cam_fwd_g[:, 0])), sigma=3.0, mode="nearest")
        z_gnd, cam_h = estimate_ground_contact(pts_g, cam_g)
        bev = rasterize_bev(pts_g, rgb, cam_g, z_gnd, res=args.res)
        iy, ix, feats, valid_f = project_dinov3_to_bev(backbone, c["video"], poses, c["fx_1920"], bev, R_align, p0, device, stride=5)
        data.append({"cfg": c, "bev": bev, "cam_g": cam_g, "z_gnd": z_gnd, "yaw": yaw, "iy": iy, "ix": ix, "feats": feats, "valid_f": valid_f})

    # Step 2: Fit ONE shared PCA across BOTH clips so colors are semantically consistent!
    print("\nFitting shared PCA across both clips' DINOv3 BEV cells...", flush=True)
    all_valid = np.concatenate([d["feats"][d["valid_f"]][::8] for d in data], axis=0)
    mean_f = all_valid.mean(axis=0, keepdims=True)
    centered = all_valid - mean_f
    _, S, Vt = np.linalg.svd(centered, full_matrices=False)
    var_ratio = (S ** 2) / (S ** 2).sum()
    print(f"  PCA variance explained: top-3={var_ratio[:3].sum()*100:.1f}%, top-16={var_ratio[:16].sum()*100:.1f}%, top-32={var_ratio[:32].sum()*100:.1f}%", flush=True)
    W3 = Vt[:3].T  # (384, 3)

    # Compute global 2-98% bounds for top-3 PCs across both clips
    proj_all = (all_valid - mean_f) @ W3
    lo = np.percentile(proj_all, 2, axis=0)
    hi = np.percentile(proj_all, 98, axis=0)

    # Step 3: Render Global & Ego-Centric comparison figures for each clip
    for d in data:
        c = d["cfg"]
        bev = d["bev"]
        ny, nx = bev["ny"], bev["nx"]
        dino_rgb = np.full((ny, nx, 3), 20, dtype=np.uint8)
        vf = d["valid_f"]
        proj3 = (d["feats"][vf] - mean_f) @ W3
        norm3 = np.clip((proj3 - lo) / (hi - lo + 1e-9), 0.0, 1.0)
        dino_rgb[d["iy"][vf], d["ix"][vf]] = (norm3 * 255).astype(np.uint8)

        # ---- Global 4-panel figure (Hillshade | Slope | Ground RGB | DINOv3 PCA RGB) ----
        extent = [bev["xmin"], bev["xmin"] + nx * args.res, bev["ymin"], bev["ymin"] + ny * args.res]
        fig, axes = plt.subplots(2, 2, figsize=(16, 11.5), dpi=160)
        z_lo, z_hi = np.nanpercentile(bev["z_ground"], [2, 98])
        shaded_g = hillshade_elevation(bev["z_ground"], args.res, vmin=z_lo, vmax=z_hi)

        axes[0, 0].imshow(shaded_g, origin="lower", extent=extent)
        axes[0, 0].plot(d["cam_g"][:, 0], d["cam_g"][:, 1], color="#ff2a6d", lw=2.0, label="Walking Path")
        axes[0, 0].set_title("5 cm Hillshaded Ground Elevation (GeoCalib Gravity Up)", fontsize=11.5, fontweight="bold")
        axes[0, 0].set_xlabel("X (m)"); axes[0, 0].set_ylabel("Y (m)"); axes[0, 0].set_facecolor("#141418"); axes[0, 0].legend(loc="upper left")

        im = axes[0, 1].imshow(bev["slope_deg"], origin="lower", extent=extent, cmap="inferno", vmin=0, vmax=35)
        axes[0, 1].plot(d["cam_g"][:, 0], d["cam_g"][:, 1], color="#00e5ff", lw=2.0, label="Walking Path")
        axes[0, 1].set_title("5 cm Terrain Slope Magnitude (deg)", fontsize=11.5, fontweight="bold")
        axes[0, 1].set_xlabel("X (m)"); axes[0, 1].set_ylabel("Y (m)"); axes[0, 1].set_facecolor("#141418"); axes[0, 1].legend(loc="upper left")
        plt.colorbar(im, ax=axes[0, 1], fraction=0.04, pad=0.03, label="Slope (deg)")

        axes[1, 0].imshow(bev["rgb"], origin="lower", extent=extent)
        axes[1, 0].plot(d["cam_g"][:, 0], d["cam_g"][:, 1], color="#00ff88", lw=2.0, label="Walking Path")
        axes[1, 0].set_title("5 cm Ground-Level RGB BEV (Canopy Stripped)", fontsize=11.5, fontweight="bold")
        axes[1, 0].set_xlabel("X (m)"); axes[1, 0].set_ylabel("Y (m)"); axes[1, 0].set_facecolor("#141418"); axes[1, 0].legend(loc="upper left")

        axes[1, 1].imshow(dino_rgb, origin="lower", extent=extent)
        axes[1, 1].plot(d["cam_g"][:, 0], d["cam_g"][:, 1], color="white", lw=2.0, label="Walking Path")
        axes[1, 1].set_title("5 cm Flip-Avg DINOv3 ViT-S/16 BEV (Shared Top-3 PCA)", fontsize=11.5, fontweight="bold")
        axes[1, 1].set_xlabel("X (m)"); axes[1, 1].set_ylabel("Y (m)"); axes[1, 1].set_facecolor("#141418"); axes[1, 1].legend(loc="upper left")

        fig.suptitle(f"{c['title']} — 5 cm Geometry + RGB + DINOv3 Semantics", fontsize=14, fontweight="bold")
        plt.tight_layout()
        p_glob = args.out_dir / f"global_bev_dinov3_{c['name']}.png"
        fig.savefig(p_glob, dpi=160)
        plt.close(fig)
        print(f"Saved {p_glob}", flush=True)

        # ---- Ego-Centric 4x4 figure (Perspective RGB | Hillshade | Ground RGB | DINOv3 PCA RGB) ----
        cap = cv2.VideoCapture(str(c["video"]))
        sframes = c["sample_frames"]
        fig, axes = plt.subplots(len(sframes), 4, figsize=(18, 4.3 * len(sframes)), dpi=160)
        for ri, fi in enumerate(sframes):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, bgr = cap.read()
            assert ok
            z_rel, e_rgb, e_dino = extract_ego_rgb_and_fields(bev, dino_rgb, d["cam_g"][fi, 0], d["cam_g"][fi, 1], d["z_gnd"][fi], d["yaw"][fi], res=args.res)
            fut_px = world_path_to_ego_px(d["cam_g"][fi:min(len(d["cam_g"]), fi+50), :2], d["cam_g"][fi, 0], d["cam_g"][fi, 1], d["yaw"][fi], res=args.res)
            ego_pt = world_path_to_ego_px(d["cam_g"][fi:fi+1, :2], d["cam_g"][fi, 0], d["cam_g"][fi, 1], d["yaw"][fi], res=args.res)[0]

            axes[ri, 0].imshow(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            axes[ri, 0].set_title(f"t = {fi/10:.1f}s (Perspective RGB)", fontsize=10.5, fontweight="bold")
            axes[ri, 0].axis("off")

            axes[ri, 1].imshow(hillshade_elevation(z_rel, args.res, vmin=-1.5, vmax=1.5))
            axes[ri, 1].plot(fut_px[:, 0], fut_px[:, 1], color="#ff2a6d", lw=2.2)
            axes[ri, 1].scatter([ego_pt[0]], [ego_pt[1]], c="white", s=40, edgecolors="k", zorder=5)
            axes[ri, 1].set_title("5 cm Hillshaded Elevation (±1.5m)", fontsize=10.5, fontweight="bold")
            axes[ri, 1].set_xticks([]); axes[ri, 1].set_yticks([])

            axes[ri, 2].imshow(e_rgb)
            axes[ri, 2].plot(fut_px[:, 0], fut_px[:, 1], color="#00e5ff", lw=2.2)
            axes[ri, 2].scatter([ego_pt[0]], [ego_pt[1]], c="white", s=40, edgecolors="k", zorder=5)
            axes[ri, 2].set_title("5 cm Ground RGB BEV", fontsize=10.5, fontweight="bold")
            axes[ri, 2].set_xticks([]); axes[ri, 2].set_yticks([])

            axes[ri, 3].imshow(e_dino)
            axes[ri, 3].plot(fut_px[:, 0], fut_px[:, 1], color="white", lw=2.4)
            axes[ri, 3].scatter([ego_pt[0]], [ego_pt[1]], c="black", s=44, edgecolors="white", zorder=5)
            axes[ri, 3].set_title("5 cm Flip-Avg DINOv3 (Shared PCA)", fontsize=10.5, fontweight="bold")
            axes[ri, 3].set_xticks([]); axes[ri, 3].set_yticks([])
        cap.release()
        fig.suptitle(f"{c['title']} — Ego-Centric BEV (12.8m × 12.8m @ 5cm, Forward = Up)", fontsize=14, fontweight="bold")
        plt.tight_layout()
        p_ego = args.out_dir / f"ego_bev_dinov3_{c['name']}.png"
        fig.savefig(p_ego, dpi=160)
        plt.close(fig)
        print(f"Saved {p_ego}", flush=True)


if __name__ == "__main__":
    main()
