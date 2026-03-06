#!/usr/bin/env python3
"""
PCMP-driven georeferenced point cloud generator for RESEPI mobile mapping.

Reads all calibration parameters from a .pcmp XML project file, applies
per-laser angle corrections, boresight rotation, lever arm offset, and
SLAM trajectory interpolation to produce a georeferenced LAS point cloud.

Usage:
    python georef_pcmp.py path/to/ppk-slam.pcmp -o output.las
    python georef_pcmp.py path/to/ppk-slam.pcmp -o output.las --variant A
    python georef_pcmp.py path/to/ppk-slam.pcmp -o output.las --compare ref.las
"""

import argparse
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation, Slerp

from parse_scan import parse_scan, DISTANCE_UNIT_M

# ---------------------------------------------------------------------------
# PCMP Config
# ---------------------------------------------------------------------------

@dataclass
class PcmpConfig:
    """Calibration parameters extracted from a .pcmp XML file."""
    scan_path: str
    trajectory_path: str
    slam_dense_map_folder: str
    slam_trajectory_path: str
    imu_path: str
    rover_path: str

    boresight_yaw: float        # degrees
    boresight_pitch: float
    boresight_roll: float

    lever_arm: np.ndarray       # (3,) metres [x, y, z]

    mount_yaw: float            # degrees
    mount_pitch: float
    mount_roll: float

    laser_az_offsets: np.ndarray  # (32,) degrees
    laser_el_offsets: np.ndarray  # (32,) degrees

    range_min: float            # metres
    range_max: float

    path_start: int
    path_finish: int
    export_lasers: list


def parse_pcmp(path: str) -> PcmpConfig:
    """Parse .pcmp XML into PcmpConfig."""
    tree = ET.parse(path)
    root = tree.getroot()

    scan = root.find(".//scan")
    traj = root.find(".//Files/trajectory")
    imu = root.find(".//imu")
    rover = root.find(".//rover")
    slam_folder = root.find(".//SLAM/denseMapFolder")
    slam_traj = root.find(".//SLAM/trajectory")

    linear = root.find(".//Offsets/linear")
    angular = root.find(".//Offsets/angular")
    orient = root.find(".//Offsets/orientation")

    laser_az = np.zeros(32, dtype=np.float64)
    laser_el = np.zeros(32, dtype=np.float64)
    for el in root.findall(".//Offsets/laser"):
        i = int(el.get("number"))
        laser_az[i] = float(el.get("azimuth"))
        laser_el[i] = float(el.get("elevation"))

    range_el = root.find(".//Filters/range")
    path_el = root.find(".//Selection/path")
    export_lasers = [
        int(el.get("number"))
        for el in root.findall(".//Selection/laser")
        if el.get("export") == "1"
    ]

    return PcmpConfig(
        scan_path=scan.get("path"),
        trajectory_path=traj.get("path"),
        slam_dense_map_folder=slam_folder.get("path"),
        slam_trajectory_path=slam_traj.get("path"),
        imu_path=imu.get("path"),
        rover_path=rover.get("path"),
        boresight_yaw=float(angular.get("yaw")),
        boresight_pitch=float(angular.get("pitch")),
        boresight_roll=float(angular.get("roll")),
        lever_arm=np.array([float(linear.get(a)) for a in "xyz"]),
        mount_yaw=float(orient.get("yaw")),
        mount_pitch=float(orient.get("pitch")),
        mount_roll=float(orient.get("roll")),
        laser_az_offsets=laser_az,
        laser_el_offsets=laser_el,
        range_min=float(range_el.get("min")),
        range_max=float(range_el.get("max")),
        path_start=int(path_el.get("start")),
        path_finish=int(path_el.get("finish")),
        export_lasers=export_lasers,
    )


# ---------------------------------------------------------------------------
# Trajectory loading
# ---------------------------------------------------------------------------

def load_trajectory(path: str):
    """
    Load trajectory TSV (timestamp tx ty tz qx qy qz qw).

    Returns:
        times:     (N,) float64 seconds
        positions: (N, 3) float64 metres
        quats:     (N, 4) float64 [qx, qy, qz, qw] (scipy convention)
    """
    data = np.loadtxt(path, skiprows=1)
    return data[:, 0], data[:, 1:4], data[:, 4:8]


# ---------------------------------------------------------------------------
# Rotation helpers
# ---------------------------------------------------------------------------

def euler_to_matrix(yaw_deg, pitch_deg, roll_deg):
    """ZYX intrinsic Euler → 3x3 rotation matrix.  R = Rz(yaw) Ry(pitch) Rx(roll)."""
    return Rotation.from_euler(
        "ZYX", [yaw_deg, pitch_deg, roll_deg], degrees=True
    ).as_matrix()


# ---------------------------------------------------------------------------
# Dense trajectory via IMU gyro integration
# ---------------------------------------------------------------------------

def build_dense_trajectory(slam_times, slam_pos, slam_quats, imu):
    """
    Build a ~200Hz trajectory by integrating IMU gyro between SLAM keyframes,
    with drift correction at each keyframe boundary. Position uses cubic spline.

    Args:
        slam_times:  (K,) float64 — SLAM keyframe timestamps
        slam_pos:    (K, 3) float64 — SLAM keyframe positions
        slam_quats:  (K, 4) float64 — SLAM keyframe quaternions [qx,qy,qz,qw]
        imu:         IMRData — parsed IMU with .time, .gyro (deg/s)

    Returns:
        (dense_times, dense_pos_interp, dense_rots) where dense_rots is a
        Rotation object at IMU rate, and dense_pos_interp is a CubicSpline.
    """
    from scipy.interpolate import CubicSpline

    slam_rots = Rotation.from_quat(slam_quats)
    pos_spline = CubicSpline(slam_times, slam_pos)

    dense_times_list = []
    dense_quats_list = []

    for k in range(len(slam_times) - 1):
        t0, t1 = slam_times[k], slam_times[k + 1]
        q0 = slam_rots[k]
        q1 = slam_rots[k + 1]

        # IMU samples in [t0, t1)
        mask = (imu.time >= t0) & (imu.time < t1)
        imu_t = imu.time[mask]
        imu_w = imu.gyro[mask]  # (N, 3) deg/s

        if len(imu_t) == 0:
            dense_times_list.append(t0)
            dense_quats_list.append(q0)
            continue

        # Forward-integrate gyro from q0
        quats = [q0]
        for i in range(len(imu_t) - 1):
            dt = imu_t[i + 1] - imu_t[i]
            omega_rad = np.deg2rad(imu_w[i])  # rad/s
            dq = Rotation.from_rotvec(omega_rad * dt)
            quats.append(quats[-1] * dq)

        # Drift correction: distribute error linearly across interval
        q_prop_end = quats[-1]
        q_err = q1 * q_prop_end.inv()
        err_rv = q_err.as_rotvec()

        n = len(quats)
        corrected = []
        for i in range(n):
            alpha = i / max(n - 1, 1)
            correction = Rotation.from_rotvec(err_rv * alpha)
            corrected.append(correction * quats[i])

        dense_times_list.extend(imu_t[:n].tolist())
        dense_quats_list.extend(corrected)

    # Add final keyframe
    dense_times_list.append(slam_times[-1])
    dense_quats_list.append(slam_rots[-1])

    dense_times = np.array(dense_times_list)
    dense_rots = Rotation.concatenate(dense_quats_list)

    return dense_times, pos_spline, dense_rots


# ---------------------------------------------------------------------------
# Sensor-frame XYZ with PCMP per-laser corrections
# ---------------------------------------------------------------------------

def compute_sensor_xyz(scan, cfg, single_return=True):
    """
    Spherical → Cartesian using header angles + PCMP per-laser fine corrections.

    Args:
        single_return: If True and data is dual-return, keep only the first
                       return (even blocks: 0,2,4,6). n_firings in header
                       indicates the number of unique firing positions.

    Returns (x, y, z, distances, reflectivity, azimuths):
        x, y, z:       (N, F, 32) float32  where F = n_firings or 8
        distances:     (N, F, 32) uint16
        reflectivity:  (N, F, 32) uint8
        azimuths:      (N, F) uint16
    """
    hdr = scan.header

    # Dual-return detection: if blocks pair up (n_firings < 8), keep first return
    if single_return and hdr.n_firings < 8:
        first_ret = slice(None, None, 2)  # even blocks: 0,2,4,6
        distances = scan.distances[:, first_ret, :]
        reflectivity = scan.reflectivity[:, first_ret, :]
        azimuths = scan.azimuths[:, first_ret]
    else:
        distances = scan.distances
        reflectivity = scan.reflectivity
        azimuths = scan.azimuths

    # Combined per-channel angles: header baseline + pcmp fine offsets
    az_corr = hdr.azimuth_corrections.astype(np.float64) + cfg.laser_az_offsets
    el_corr = hdr.vertical_angles.astype(np.float64) + cfg.laser_el_offsets

    dist_m = distances.astype(np.float32) * DISTANCE_UNIT_M

    az_deg = (
        (azimuths.astype(np.float32) / 100.0)[:, :, np.newaxis]
        + az_corr.astype(np.float32)[np.newaxis, np.newaxis, :]
    )
    az_rad = np.deg2rad(az_deg)

    el_rad = np.deg2rad(el_corr.astype(np.float32))

    xy = dist_m * np.cos(el_rad)
    x = (xy * np.sin(az_rad)).astype(np.float32)
    y = (xy * np.cos(az_rad)).astype(np.float32)
    z = (dist_m * np.sin(el_rad)).astype(np.float32)

    return x, y, z, distances, reflectivity, azimuths


# ---------------------------------------------------------------------------
# Main georeferencing pipeline
# ---------------------------------------------------------------------------

CHUNK_SIZE = 10_000  # packets per chunk to limit peak memory


def _export_las(path, wx, wy, wz, refl, gps_times):
    """Write LAS 1.4, point format 1."""
    import laspy

    hdr = laspy.LasHeader(point_format=1, version="1.4")
    hdr.scales = np.array([0.0001, 0.0001, 0.0001])
    hdr.offsets = np.array([
        np.round(wx.mean(), 4),
        np.round(wy.mean(), 4),
        np.round(wz.mean(), 4),
    ])

    las = laspy.LasData(hdr)
    las.x = wx
    las.y = wy
    las.z = wz
    las.intensity = refl.astype(np.uint16)
    las.gps_time = gps_times
    las.write(path)


def _export_ply(path, wx, wy, wz, refl, gps_times):
    """Write binary little-endian PLY with x,y,z,intensity,gps_time."""
    n = len(wx)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar intensity\n"
        "property double gps_time\n"
        "end_header\n"
    )

    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        # Pack as interleaved struct: 3×float32 + uint8 + float64 = 21 bytes/pt
        vertex = np.empty(n, dtype=[
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("intensity", "u1"),
            ("gps_time", "<f8"),
        ])
        vertex["x"] = wx.astype(np.float32)
        vertex["y"] = wy.astype(np.float32)
        vertex["z"] = wz.astype(np.float32)
        vertex["intensity"] = refl.astype(np.uint8)
        vertex["gps_time"] = gps_times
        vertex.tofile(f)


def georef(pcmp_path, output_path, variant="B", trajectory_override=None,
           use_imu=False):
    """
    Full georeferencing pipeline.

    Args:
        pcmp_path:  Path to .pcmp XML.
        output_path: Output .las path.
        variant:    'A' = with mount rotation, 'B' = no mount (SLAM in sensor frame).
        trajectory_override: Optional explicit trajectory path.
        use_imu:    If True, integrate IMU gyro between SLAM keyframes for
                    ~200Hz orientation (instead of 10Hz SLERP).
    """
    pcmp_dir = Path(pcmp_path).parent

    # 1. Parse PCMP
    print("Parsing PCMP config...")
    cfg = parse_pcmp(pcmp_path)
    print(f"  Scan:       {cfg.scan_path}")
    print(f"  Boresight:  yaw={cfg.boresight_yaw}  pitch={cfg.boresight_pitch}  roll={cfg.boresight_roll} deg")
    print(f"  Lever arm:  {cfg.lever_arm} m")
    print(f"  Mount:      yaw={cfg.mount_yaw}  pitch={cfg.mount_pitch}  roll={cfg.mount_roll} deg")
    print(f"  Range:      [{cfg.range_min}, {cfg.range_max}] m")
    print(f"  Variant:    {variant} ({'with mount' if variant == 'A' else 'no mount'})")
    print()

    # 2. Load scan (raw only — we compute our own XYZ with PCMP corrections)
    scan_path = str(pcmp_dir / cfg.scan_path)
    print(f"Loading scan: {scan_path}")
    t0 = time.perf_counter()
    scan = parse_scan(scan_path, compute_xyz=False)
    print(f"  {scan.n_packets:,} packets, {scan.n_points:,} raw points  ({time.perf_counter()-t0:.1f}s)")

    # 3. Compute sensor-frame XYZ with PCMP corrections (single-return)
    print("Computing sensor-frame XYZ (single-return)...")
    t0 = time.perf_counter()
    sx, sy, sz, s_dist, s_refl, s_az = compute_sensor_xyz(scan, cfg, single_return=True)
    n_firings = sx.shape[1]
    pts_per_pkt = n_firings * 32
    print(f"  Shape: {sx.shape}  ({n_firings} firings/pkt, {pts_per_pkt} pts/pkt)")
    print(f"  Done ({time.perf_counter()-t0:.1f}s)")

    # 4. Load trajectory
    if trajectory_override:
        traj_path = trajectory_override
    else:
        slam_dir = pcmp_dir / cfg.slam_dense_map_folder
        true_traj = slam_dir / "true_trajectory.txt"
        if true_traj.exists():
            traj_path = str(true_traj)
        else:
            traj_path = str(pcmp_dir / cfg.slam_trajectory_path)
            print(f"  WARNING: true_trajectory.txt not found, using {traj_path}")

    print(f"Loading trajectory: {traj_path}")
    traj_times, traj_pos, traj_quats = load_trajectory(traj_path)
    print(f"  {len(traj_times)} poses, t=[{traj_times[0]:.3f}, {traj_times[-1]:.3f}]s")

    # 5. Build calibration rotation matrices
    R_boresight = euler_to_matrix(cfg.boresight_yaw, cfg.boresight_pitch, cfg.boresight_roll)
    R_mount = euler_to_matrix(cfg.mount_yaw, cfg.mount_pitch, cfg.mount_roll)
    lever_arm = cfg.lever_arm

    # 6. Build trajectory interpolators
    if use_imu:
        from parse_imr import parse_imr
        imu_path = str(pcmp_dir / cfg.imu_path)
        print(f"Loading IMU: {imu_path}")
        t0 = time.perf_counter()
        imu = parse_imr(imu_path)
        print(f"  {imu.n_records:,} records at {imu.header.data_rate_hz:.0f}Hz  ({time.perf_counter()-t0:.1f}s)")

        print("Building dense trajectory (IMU gyro integration)...")
        t0 = time.perf_counter()
        dense_times, pos_spline, dense_rots = build_dense_trajectory(
            traj_times, traj_pos, traj_quats, imu
        )
        print(f"  {len(dense_times):,} dense poses at ~{imu.header.data_rate_hz:.0f}Hz")
        print(f"  Done ({time.perf_counter()-t0:.1f}s)")

        rot_slerp = Slerp(dense_times, dense_rots)
        pos_interp = pos_spline  # CubicSpline, callable
        traj_range = (dense_times[0], dense_times[-1])
    else:
        print("Building interpolators...")
        pos_interp = interp1d(traj_times, traj_pos, axis=0, kind="linear",
                              bounds_error=False, fill_value="extrapolate")
        rot_slerp = Slerp(traj_times, Rotation.from_quat(traj_quats))
        traj_range = (traj_times[0], traj_times[-1])

    # 7. Identify valid packets (within trajectory time range)
    scan_times = scan.timestamps.astype(np.float64) / 1e6  # us -> s
    valid_mask = (scan_times >= traj_range[0]) & (scan_times <= traj_range[1])
    valid_idx = np.where(valid_mask)[0]
    valid_times = scan_times[valid_idx]
    M = len(valid_idx)
    print(f"  Scan time: [{scan_times[0]:.3f}, {scan_times[-1]:.3f}]s")
    print(f"  Valid packets: {M:,} / {scan.n_packets:,}")

    if M == 0:
        print("ERROR: No scan packets within trajectory time range!")
        sys.exit(1)

    # 8. Compute per-firing timestamps and interpolate trajectory
    pkt_dt = np.median(np.diff(valid_times))
    firing_dt = pkt_dt / n_firings
    firing_offsets = np.arange(n_firings) * firing_dt
    firing_times = valid_times[:, np.newaxis] + firing_offsets[np.newaxis, :]
    firing_times_flat = np.clip(
        firing_times.ravel(), traj_range[0], traj_range[1]
    )

    print(f"Interpolating trajectory (per-firing, {M*n_firings:,} poses)...")
    t0 = time.perf_counter()
    interp_pos_arr = pos_interp(firing_times_flat).reshape(M, n_firings, 3)
    interp_rots = rot_slerp(firing_times_flat).as_matrix().reshape(M, n_firings, 3, 3)
    print(f"  firing_dt={firing_dt*1e6:.1f}µs  pkt_dt={pkt_dt*1e6:.1f}µs")
    print(f"  Done ({time.perf_counter()-t0:.1f}s)")

    # 9. Transform + filter in chunks
    print("Transforming to world frame (chunked)...")
    t0 = time.perf_counter()

    wx_parts, wy_parts, wz_parts = [], [], []
    refl_parts, gps_parts = [], []
    n_total_pre = 0
    n_total_post = 0

    for start in range(0, M, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, M)
        n = end - start
        chunk_idx = valid_idx[start:end]

        # Sensor-frame points: (n, F, 32, 3)
        pts = np.stack([
            sx[chunk_idx].astype(np.float64),
            sy[chunk_idx].astype(np.float64),
            sz[chunk_idx].astype(np.float64),
        ], axis=-1)

        # Boresight + lever arm (broadcast over all dims)
        pts = pts @ R_boresight.T + lever_arm

        # Mount rotation (variant A only)
        if variant == "A":
            pts = pts @ R_mount.T

        # Per-firing trajectory rotation + translation
        # R: (n,F,3,3), pts: (n,F,32,3) → world: (n,F,32,3)
        R_chunk = interp_rots[start:end]   # (n, F, 3, 3)
        t_chunk = interp_pos_arr[start:end]    # (n, F, 3)
        pts = (
            np.einsum("nfij,nfcj->nfci", R_chunk, pts)
            + t_chunk[:, :, np.newaxis, :]
        )

        # Flatten firings×channels → pts_per_pkt
        pts = pts.reshape(n, -1, 3)  # (n, pts_per_pkt, 3)

        # Range filter
        dist_m = (
            s_dist[chunk_idx].reshape(n, -1).astype(np.float32) * DISTANCE_UNIT_M
        )
        mask = (dist_m.ravel() >= cfg.range_min) & (dist_m.ravel() <= cfg.range_max)

        n_total_pre += n * pts_per_pkt
        n_total_post += mask.sum()

        wx_parts.append(pts[:, :, 0].ravel()[mask])
        wy_parts.append(pts[:, :, 1].ravel()[mask])
        wz_parts.append(pts[:, :, 2].ravel()[mask])
        refl_parts.append(s_refl[chunk_idx].reshape(n, -1).ravel()[mask])
        # Per-firing GPS time: repeat each firing time for its 32 channels
        chunk_ftimes = firing_times[start:end]  # (n, F)
        gps_flat = np.repeat(chunk_ftimes, 32, axis=1).ravel()  # (n * F * 32,)
        gps_parts.append(gps_flat[mask])

    # Concatenate all chunks
    wx = np.concatenate(wx_parts)
    wy = np.concatenate(wy_parts)
    wz = np.concatenate(wz_parts)
    refl_all = np.concatenate(refl_parts)
    gps_times = np.concatenate(gps_parts)

    elapsed = time.perf_counter() - t0
    print(f"  Before filter: {n_total_pre:,}")
    print(f"  After filter:  {n_total_post:,}  (removed {n_total_pre - n_total_post:,})")
    print(f"  Transform took {elapsed:.1f}s")

    # Free raw arrays
    del sx, sy, sz, s_dist, s_refl, s_az

    # 10. Export
    print(f"\nExporting to {output_path}...")
    t0 = time.perf_counter()

    ext = Path(output_path).suffix.lower()
    if ext == ".ply":
        _export_ply(output_path, wx, wy, wz, refl_all, gps_times)
    elif ext in (".las", ".laz"):
        _export_las(output_path, wx, wy, wz, refl_all, gps_times)
    else:
        print(f"ERROR: Unsupported format '{ext}'. Use .las, .laz, or .ply")
        sys.exit(1)

    fsize = Path(output_path).stat().st_size
    print(f"  Saved: {output_path}  ({len(wx):,} pts, {fsize / 1e6:.1f} MB)")
    print(f"  Export took {time.perf_counter()-t0:.1f}s")

    # 11. Summary
    print(f"\n{'='*50}")
    print(f"Points:   {len(wx):,}")
    print(f"X range:  [{wx.min():.3f}, {wx.max():.3f}]")
    print(f"Y range:  [{wy.min():.3f}, {wy.max():.3f}]")
    print(f"Z range:  [{wz.min():.3f}, {wz.max():.3f}]")
    print(f"GPS time: [{gps_times.min():.6f}, {gps_times.max():.6f}]")
    print(f"{'='*50}")

    return output_path


# ---------------------------------------------------------------------------
# Reference comparison
# ---------------------------------------------------------------------------

def compare_to_reference(output_path, ref_path):
    """Compare output to reference LAS: bounds and NN distances."""
    import laspy
    from scipy.spatial import cKDTree

    print(f"\n=== Comparison: {Path(output_path).name} vs {Path(ref_path).name} ===")
    out = laspy.read(output_path)
    ref = laspy.read(ref_path)

    print(f"Points:  output={len(out.points):,}  ref={len(ref.points):,}  "
          f"diff={len(out.points)-len(ref.points):+,}")

    for axis in "xyz":
        o = getattr(out, axis)
        r = getattr(ref, axis)
        print(f"  {axis.upper()}: output=[{o.min():.3f}, {o.max():.3f}]  "
              f"ref=[{r.min():.3f}, {r.max():.3f}]  "
              f"delta=[{o.min()-r.min():+.3f}, {o.max()-r.max():+.3f}]")

    # NN distance (subsampled for speed)
    n_sample = min(500_000, len(out.points), len(ref.points))
    rng = np.random.default_rng(42)

    ref_xyz = np.column_stack([ref.x, ref.y, ref.z])
    out_xyz = np.column_stack([out.x, out.y, out.z])
    idx = rng.choice(len(out_xyz), n_sample, replace=False)

    print(f"\nNN comparison ({n_sample:,} samples)...")
    tree = cKDTree(ref_xyz)
    dists, _ = tree.query(out_xyz[idx])

    print(f"  median: {np.median(dists):.4f} m")
    print(f"  mean:   {np.mean(dists):.4f} m")
    print(f"  p95:    {np.percentile(dists, 95):.4f} m")
    print(f"  max:    {np.max(dists):.4f} m")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="PCMP-driven georeferenced point cloud generator"
    )
    parser.add_argument("pcmp", help="Path to .pcmp project file")
    parser.add_argument("-o", "--output", required=True, help="Output LAS path")
    parser.add_argument("--variant", choices=["A", "B"], default="B",
                        help="A = with mount rotation, B = no mount (default: B)")
    parser.add_argument("--trajectory", help="Override trajectory file path")
    parser.add_argument("--imu", action="store_true",
                        help="Use IMU gyro for ~200Hz orientation interpolation")
    parser.add_argument("--compare", help="Reference LAS for NN comparison")
    args = parser.parse_args()

    t_total = time.perf_counter()
    output = georef(args.pcmp, args.output,
                    variant=args.variant,
                    trajectory_override=args.trajectory,
                    use_imu=args.imu)
    print(f"\nTotal time: {time.perf_counter()-t_total:.1f}s")

    if args.compare:
        compare_to_reference(output, args.compare)


if __name__ == "__main__":
    main()
