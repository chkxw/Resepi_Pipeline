#!/usr/bin/env python3
"""
Georeferenced LiDAR viewer — applies trajectory poses to sensor-frame points.

Usage:
    python view_cloud.py <scan_dir>
    python view_cloud.py <lidar.scan> --traj <trajectory.txt>
    python view_cloud.py cloud.laz   # pre-georeferenced, no trajectory needed

Example:
    python view_cloud.py Tunnel-2-RESEPI-A84717-1980-01-06-00-06-53
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import open3d as o3d


# ---------------------------------------------------------------------------
# Trajectory loader
# ---------------------------------------------------------------------------

def load_trajectory(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load trajectory.txt → (times, positions, quaternions).
    Returns:
        times:  (M,) float64
        pos:    (M,3) float64 — tx, ty, tz
        quat:   (M,4) float64 — qx, qy, qz, qw
    """
    data = np.loadtxt(path, comments="#")
    times = data[:, 0]
    pos = data[:, 1:4]
    quat = data[:, 4:8]  # qx, qy, qz, qw
    return times, pos, quat


# ---------------------------------------------------------------------------
# Quaternion math (vectorised, no scipy needed)
# ---------------------------------------------------------------------------

def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """(4,) quaternion [qx,qy,qz,qw] → (3,3) rotation matrix."""
    x, y, z, w = q
    return np.array([
        [1 - 2*(y*y + z*z),     2*(x*y - z*w),     2*(x*z + y*w)],
        [    2*(x*y + z*w), 1 - 2*(x*x + z*z),     2*(y*z - x*w)],
        [    2*(x*z - y*w),     2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ])


def interp_pose(traj_t, traj_pos, traj_quat, query_t):
    """
    Linearly interpolate trajectory at query times.
    Returns (N,3) positions and (N,4) quaternions (qx,qy,qz,qw).
    """
    # Clamp to trajectory range
    query_t = np.clip(query_t, traj_t[0], traj_t[-1])

    # Position: simple linear interp per axis
    pos = np.column_stack([
        np.interp(query_t, traj_t, traj_pos[:, i]) for i in range(3)
    ])

    # Quaternion: component-wise interp + renormalize (fine for small steps)
    quat = np.column_stack([
        np.interp(query_t, traj_t, traj_quat[:, i]) for i in range(4)
    ])
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)

    return pos, quat


# ---------------------------------------------------------------------------
# Georeference: sensor XYZ → world XYZ
# ---------------------------------------------------------------------------

def georeference(scan, traj_path: str, time_offset: float = 10000.0,
                 stride: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply trajectory to sensor-frame points.

    Args:
        scan: ScanData from parse_scan
        traj_path: path to trajectory.txt
        time_offset: scan_time + offset = traj_time
        stride: subsample every N-th packet for speed

    Returns:
        world_xyz: (M,3) float64
        reflectivity: (M,) uint8
    """
    traj_t, traj_pos, traj_quat = load_trajectory(traj_path)

    # Per-packet timestamps → trajectory time
    ts = scan.timestamps[::stride].astype(np.float64) / 1e6 + time_offset  # µs → s
    n_packets = ts.shape[0]

    # Interpolate pose for each packet
    positions, quaternions = interp_pose(traj_t, traj_pos, traj_quat, ts)

    # Sensor-frame points: (n_packets, 8, 32)
    sx = scan.x[::stride].astype(np.float64)
    sy = scan.y[::stride].astype(np.float64)
    sz = scan.z[::stride].astype(np.float64)
    refl = scan.reflectivity[::stride]
    dist = scan.distances[::stride]

    # Flatten to (n_packets, 256) for batch rotation
    pts = np.stack([sx.reshape(n_packets, -1),
                    sy.reshape(n_packets, -1),
                    sz.reshape(n_packets, -1)], axis=-1)  # (N, 256, 3)

    # Apply rotation + translation per packet
    world = np.empty_like(pts)
    for i in range(n_packets):
        R = quat_to_rotmat(quaternions[i])
        world[i] = pts[i] @ R.T + positions[i]

    world = world.reshape(-1, 3)
    refl_flat = refl.reshape(-1)
    dist_flat = dist.reshape(-1)

    # Filter zero-distance
    mask = dist_flat > 0
    return world[mask], refl_flat[mask]


# ---------------------------------------------------------------------------
# Height-based colormap
# ---------------------------------------------------------------------------

def height_colormap(z: np.ndarray) -> np.ndarray:
    """Map Z values to a blue→cyan→green→yellow→red colormap."""
    z_min, z_max = np.percentile(z, [2, 98])
    t = np.clip((z - z_min) / max(z_max - z_min, 1e-6), 0, 1)

    colors = np.zeros((len(t), 3), dtype=np.float64)
    # blue → cyan → green → yellow → red (5 stops)
    for i, (r, g, b) in enumerate([
        (0.0, 0.0, 1.0),  # 0.00 blue
        (0.0, 1.0, 1.0),  # 0.25 cyan
        (0.0, 1.0, 0.0),  # 0.50 green
        (1.0, 1.0, 0.0),  # 0.75 yellow
        (1.0, 0.0, 0.0),  # 1.00 red
    ]):
        pass  # build below

    # Vectorised piecewise linear
    stops = np.array([
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 1.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
    ])
    edges = np.array([0.0, 0.25, 0.5, 0.75, 1.0])

    idx = np.searchsorted(edges, t, side="right") - 1
    idx = np.clip(idx, 0, 3)
    local_t = (t - edges[idx]) / 0.25
    local_t = np.clip(local_t, 0, 1)

    c0 = stops[idx]
    c1 = stops[idx + 1]
    colors = c0 + (c1 - c0) * local_t[:, np.newaxis]
    return colors


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------

def render(xyz: np.ndarray, colors: np.ndarray, title: str = "LiDAR",
           traj_pos: np.ndarray = None):
    """Open3D viewer with optional trajectory line."""
    geometries = []

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    geometries.append(pcd)

    # Trajectory as red line
    if traj_pos is not None and len(traj_pos) > 1:
        lines = [[i, i + 1] for i in range(len(traj_pos) - 1)]
        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector(traj_pos)
        line_set.lines = o3d.utility.Vector2iVector(lines)
        line_set.colors = o3d.utility.Vector3dVector(
            [[1.0, 0.0, 0.0]] * len(lines)
        )
        geometries.append(line_set)

    print("Rendering... (close window to exit)")
    o3d.visualization.draw_geometries(
        geometries,
        window_name=title,
        width=1600,
        height=900,
        point_show_normal=False,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Georeferenced LiDAR point cloud viewer"
    )
    parser.add_argument("input", help="Scan directory, lidar.scan, or .las/.laz file")
    parser.add_argument("--traj", help="Path to trajectory.txt (auto-detected if input is a directory)")
    parser.add_argument("--time-offset", type=float, default=10000.0,
                        help="Scan time + offset = trajectory time (default: 10000)")
    parser.add_argument("--stride", type=int, default=1,
                        help="Use every N-th packet (default: 1, use 4-8 for faster preview)")
    parser.add_argument("--max-points", type=int, default=20_000_000,
                        help="Max points to render (default: 20M)")
    parser.add_argument("--color", choices=["height", "intensity"], default="height",
                        help="Coloring mode (default: height)")
    args = parser.parse_args()

    inp = Path(args.input)

    # --- Mode 1: Pre-georeferenced LAS/LAZ ---
    if inp.suffix.lower() in (".las", ".laz"):
        import laspy
        print(f"Loading {inp}...")
        t0 = time.perf_counter()
        las = laspy.read(str(inp))
        xyz = np.stack([las.x, las.y, las.z], axis=-1)
        intensity = np.asarray(las.intensity)
        print(f"Loaded {xyz.shape[0]:,} points in {time.perf_counter()-t0:.2f}s")

        if xyz.shape[0] > args.max_points:
            stride = xyz.shape[0] // args.max_points + 1
            xyz = xyz[::stride]
            intensity = intensity[::stride]
            print(f"Subsampled to {xyz.shape[0]:,} pts")

        if args.color == "height":
            colors = height_colormap(xyz[:, 2])
        else:
            inorm = intensity.astype(np.float64) / max(intensity.max(), 1)
            colors = np.stack([inorm, inorm, inorm], axis=-1)

        render(xyz, colors, title=f"LiDAR — {xyz.shape[0]:,} pts")
        return

    # --- Mode 2: Raw scan + trajectory ---
    from parse_scan import parse_scan

    # Auto-detect paths from directory
    if inp.is_dir():
        scan_path = inp / "lidar" / "lidar.scan"
        if not scan_path.exists():
            # Try finding it
            candidates = list(inp.rglob("lidar.scan"))
            if not candidates:
                print(f"ERROR: No lidar.scan found in {inp}")
                sys.exit(1)
            scan_path = candidates[0]

        if args.traj is None:
            candidates = list(inp.rglob("trajectory.txt"))
            if not candidates:
                print(f"ERROR: No trajectory.txt found in {inp}")
                sys.exit(1)
            traj_path = str(candidates[0])
        else:
            traj_path = args.traj
        scan_path = str(scan_path)
    else:
        scan_path = str(inp)
        if args.traj is None:
            print("ERROR: --traj required when input is a .scan file")
            sys.exit(1)
        traj_path = args.traj

    print(f"Scan: {scan_path}")
    print(f"Traj: {traj_path}")

    # Auto-compute stride to stay under max_points
    # Each packet = 256 pts, estimate non-zero ~99%
    scan_size = Path(scan_path).stat().st_size
    n_packets = (scan_size - 1536) // 808
    total_pts = n_packets * 256
    auto_stride = max(1, total_pts // args.max_points)
    stride = max(args.stride, auto_stride)

    print(f"Stride: {stride} (targeting ~{args.max_points//1_000_000}M pts)")
    print()

    # Parse
    t0 = time.perf_counter()
    scan = parse_scan(scan_path, compute_xyz=True)
    print(f"Parsed scan in {time.perf_counter()-t0:.2f}s")

    # Georeference
    t1 = time.perf_counter()
    world_xyz, refl = georeference(scan, traj_path,
                                   time_offset=args.time_offset,
                                   stride=stride)
    print(f"Georeferenced {world_xyz.shape[0]:,} pts in {time.perf_counter()-t1:.2f}s")

    # Final subsample if still over limit
    if world_xyz.shape[0] > args.max_points:
        s = world_xyz.shape[0] // args.max_points + 1
        world_xyz = world_xyz[::s]
        refl = refl[::s]
        print(f"Subsampled to {world_xyz.shape[0]:,} pts")

    # Color
    if args.color == "height":
        colors = height_colormap(world_xyz[:, 2])
    else:
        inorm = refl.astype(np.float64) / max(refl.max(), 1)
        colors = np.stack([inorm, inorm, inorm], axis=-1)

    # Load trajectory line for overlay
    traj_t, traj_pos, _ = load_trajectory(traj_path)

    print(f"\nXYZ bounds:")
    print(f"  X: [{world_xyz[:,0].min():.2f}, {world_xyz[:,0].max():.2f}]")
    print(f"  Y: [{world_xyz[:,1].min():.2f}, {world_xyz[:,1].max():.2f}]")
    print(f"  Z: [{world_xyz[:,2].min():.2f}, {world_xyz[:,2].max():.2f}]")

    render(world_xyz, colors,
           title=f"Georeferenced LiDAR — {world_xyz.shape[0]:,} pts",
           traj_pos=traj_pos)


if __name__ == "__main__":
    main()
