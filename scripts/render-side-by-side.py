"""Render a 10 fps side-by-side video: original clip (left) vs. full point-cloud
reconstruction with smoothed in-scene camera trajectory (right)."""
import argparse
import ctypes as C
import subprocess
import tempfile
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from plyfile import PlyData
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

CPP_SOURCE = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

static std::vector<float> path_pts;

extern "C" void setpath(const float* p, int n) {
    path_pts.assign(p, p + 3 * n);
}

extern "C" void render(const float* xyz, const uint8_t* rgb, int n,
                       const float* m, int W, int H, float f, int max_rad, uint8_t* out) {
    const int S = W * H;
    const float cx = W * 0.5f;
    const float cy = H * 0.5f;

    std::vector<float> depth(S, INFINITY);
    std::vector<int> ids(S, -1);

    for (int i = 0; i < n; i++) {
        const float* p = xyz + 3 * i;
        float z = m[8]*p[0] + m[9]*p[1] + m[10]*p[2] + m[11];
        if (z <= 0.05f) continue;
        float x = (m[0]*p[0] + m[1]*p[1] + m[2]*p[2] + m[3]) * f + cx * z;
        float y = (m[4]*p[0] + m[5]*p[1] + m[6]*p[2] + m[7]) * f + cy * z;
        if (x < 0 || y < 0 || x >= W * z || y >= H * z) continue;
        int u = int(x / z);
        int v = int(y / z);
        if (u >= W || v >= H) continue;
        int k = v * W + u;
        if (z < depth[k]) {
            depth[k] = z;
            ids[k] = i;
        }
    }

    std::vector<float> splat(S, INFINITY);
    std::memset(out, 20, 3 * S);

    for (int k = 0; k < S; k++) {
        if (ids[k] < 0) continue;
        float z = depth[k];
        int radius = std::clamp(int(std::min((float)max_rad, 0.003f * f / z) + 0.5f), 1, max_rad);
        int u0 = k % W, v0 = k / W;
        for (int dy = -radius; dy <= radius; dy++) {
            for (int dx = -radius; dx <= radius; dx++) {
                if (dx*dx + dy*dy > radius*radius) continue;
                int x = u0 + dx, y = v0 + dy;
                if (x < 0 || x >= W || y < 0 || y >= H) continue;
                int j = y * W + x;
                if (z < splat[j]) {
                    splat[j] = z;
                    std::memcpy(out + 3 * j, rgb + 3 * ids[k], 3);
                }
            }
        }
    }

    // Draw smoothed 3D trajectory in-scene (pink/magenta, depth-tested)
    constexpr float near_z = 0.15f;
    for (size_t k = 3; k < path_pts.size(); k += 3) {
        float a[3], b[3];
        for (int j = 0; j < 3; j++) {
            const float* r = m + 4 * j;
            a[j] = r[0]*path_pts[k-3] + r[1]*path_pts[k-2] + r[2]*path_pts[k-1] + r[3];
            b[j] = r[0]*path_pts[k]   + r[1]*path_pts[k+1] + r[2]*path_pts[k+2] + r[3];
        }
        if (a[2] < near_z && b[2] < near_z) continue;
        if (a[2] < near_z || b[2] < near_z) {
            float* low = a[2] < near_z ? a : b;
            float* high = low == a ? b : a;
            float t = (near_z - low[2]) / (high[2] - low[2]);
            for (int j = 0; j < 3; j++) low[j] += t * (high[j] - low[j]);
        }
        float ax = cx + f * a[0] / a[2], ay = cy + f * a[1] / a[2];
        float bx = cx + f * b[0] / b[2], by = cy + f * b[1] / b[2];
        int steps = std::max(1, (int)std::ceil(std::max(std::fabs(bx - ax), std::fabs(by - ay))));
        for (int i = 0; i <= steps; i++) {
            float t = (float)i / steps;
            int x = std::lround(ax + (bx - ax) * t);
            int y = std::lround(ay + (by - ay) * t);
            if (x < -8 || x >= W + 8 || y < -8 || y >= H + 8) continue;
            float z = 1.0f / ((1.0f - t) / a[2] + t / b[2]);
            int radius = std::clamp(int(f * 0.012f / z + 0.5f), 2, 5);
            for (int dy = -radius; dy <= radius; dy++) {
                for (int dx = -radius; dx <= radius; dx++) {
                    int u = x + dx, v = y + dy;
                    if (u < 0 || v < 0 || u >= W || v >= H || dx*dx + dy*dy > radius*radius) continue;
                    int j = v * W + u;
                    if (z <= splat[j]) {
                        splat[j] = z;
                        out[3 * j]     = 170; // B
                        out[3 * j + 1] = 35;  // G
                        out[3 * j + 2] = 255; // R
                    }
                }
            }
        }
    }
}
"""


def compile_renderer() -> C.CDLL:
    tmpdir = Path(tempfile.mkdtemp(prefix="hiking_render_"))
    cpp_path = tmpdir / "renderer.cpp"
    so_path = tmpdir / "renderer.so"
    cpp_path.write_text(CPP_SOURCE)
    subprocess.run(
        ["g++", "-O3", "-march=native", "-shared", "-fPIC", str(cpp_path), "-o", str(so_path)],
        check=True,
    )
    lib = C.CDLL(str(so_path))
    lib.setpath.argtypes = [C.c_void_p, C.c_int]
    lib.setpath.restype = None
    lib.render.argtypes = [
        C.c_void_p, C.c_void_p, C.c_int, C.c_void_p,
        C.c_int, C.c_int, C.c_float, C.c_int, C.c_void_p,
    ]
    lib.render.restype = None
    return lib


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--ply", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--sigma", type=float, default=2.0)
    parser.add_argument("--label", type=str, default="Original")
    parser.add_argument("--focal", type=float, default=0.0)
    parser.add_argument("--max-radius", type=int, default=2)
    parser.add_argument("--ply-z-up", action="store_true", help="Convert Z-up PLY (x,z,-y) back to OpenCV Y-down pose frame")
    args = parser.parse_args()

    folder = args.folder
    ply_path = args.ply or next(folder.glob("*.ply"))
    out_path = args.out or (folder / "side-by-side-10fps-smoothed.mp4")

    poses = np.loadtxt(folder / "all-frame-poses.txt")
    valid = np.isfinite(poses[:, 1:]).all(axis=1)
    print(f"Loaded {len(poses)} poses, valid: {valid.sum()}/{len(poses)}", flush=True)
    assert valid.all(), f"Found invalid poses at frames: {np.flatnonzero(~valid).tolist()}"

    # Smooth positions and orientations at 10 fps
    times = poses[:, 0]
    smooth_pos = gaussian_filter1d(poses[:, 1:4], sigma=args.sigma, axis=0, mode="nearest").astype(np.float32)
    raw_rot = Rotation.from_quat(poses[:, 4:])
    half_w = int(np.ceil(3 * args.sigma))
    offsets = np.arange(-half_w, half_w + 1)
    weights = np.exp(-0.5 * (offsets / args.sigma) ** 2)
    smooth_quats = []
    for i in range(len(raw_rot)):
        idx = np.clip(i + offsets, 0, len(raw_rot) - 1)
        smooth_quats.append(raw_rot[idx].mean(weights=weights).as_quat())
    smooth_rot = Rotation.from_quat(smooth_quats)
    rot_mats = smooth_rot.as_matrix().astype(np.float32)

    np.savetxt(
        folder / "smoothed-camera-10fps.txt",
        np.column_stack([times, smooth_pos, smooth_rot.as_quat()]),
        fmt="%.9f",
    )

    print(f"Loading point cloud {ply_path}...", flush=True)
    v = PlyData.read(ply_path)["vertex"].data
    xyz = np.column_stack([v["x"], v["y"], v["z"]]).astype(np.float64)
    if args.ply_z_up:
        # Invert vipe.metrictrail.pointcloud's exact up_to_z_rotation(up_from_poses(c2w))
        raw_mats = raw_rot.as_matrix()
        up = -np.mean(raw_mats[:, :, 1], axis=0)
        source = up / np.linalg.norm(up)
        target = np.array([0.0, 0.0, 1.0])
        axis = np.cross(source, target)
        sine = float(np.linalg.norm(axis))
        cosine = float(source @ target)
        if sine < 1e-9:
            R_zup = np.eye(3) if cosine > 0 else np.diag([1.0, -1.0, -1.0])
        else:
            axis = axis / sine
            cross = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
            R_zup = np.eye(3) + sine * cross + (1.0 - cosine) * (cross @ cross)
        xyz = xyz @ R_zup
    xyz = np.ascontiguousarray(xyz, dtype=np.float32)
    rgb = np.ascontiguousarray(np.column_stack([v["blue"], v["green"], v["red"]]), dtype=np.uint8)
    print(f"Loaded {len(xyz):,} points", flush=True)

    lib = compile_renderer()
    path_arr = np.ascontiguousarray(smooth_pos, dtype=np.float32)
    lib.setpath(path_arr.ctypes.data, len(path_arr))

    W, H = 960, 540
    focal = args.focal if args.focal > 0 else float(W / (2.0 * np.tan(np.deg2rad(40.0))))

    cap = cv2.VideoCapture(str(args.video))
    enc = subprocess.Popen(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{W * 2}x{H}", "-r", "10", "-i", "-",
            "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(out_path),
        ],
        stdin=subprocess.PIPE,
    )

    rendered = np.empty((H, W, 3), dtype=np.uint8)
    for i, (center, R) in enumerate(zip(smooth_pos, rot_mats)):
        ok, src_im = cap.read()
        if not ok:
            raise RuntimeError(f"Failed reading source frame {i}")
        left = cv2.resize(src_im, (W, H), interpolation=cv2.INTER_AREA)
        m = np.ascontiguousarray(np.column_stack((R.T, -R.T @ center)), dtype=np.float32)
        lib.render(xyz.ctypes.data, rgb.ctypes.data, len(xyz), m.ctypes.data, W, H, focal, args.max_radius, rendered.ctypes.data)

        right = rendered.copy()
        cv2.putText(left, f"{args.label} ({times[i]:.1f}s)", (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(right, "Reconstruction + Smoothed Path (10 fps)", (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        enc.stdin.write(np.hstack((left, right)).tobytes())
        if i % 100 == 0:
            print(f"Rendered frame {i}/{len(times)}", flush=True)

    enc.stdin.close()
    if enc.wait() != 0:
        raise RuntimeError("ffmpeg encoding failed")
    check = cv2.VideoCapture(str(out_path))
    print(f"Saved {out_path}: {int(check.get(7))} frames @ {check.get(5)} fps, {out_path.stat().st_size / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
