#!/usr/bin/env python3
"""
Convert RESEPI .scan + .imr data into HDMapping input format.

HDMapping expects:
  - laz_NNNN.laz  — per-revolution point clouds with timestamps
  - imu_NNNN.csv  — IMU data with: timestamp,gyroX,gyroY,gyroZ,accX,accY,accZ

Usage:
    python convert_for_hdmapping.py Tunnel-2-RESEPI-A84717-1980-01-06-00-06-53 -o hdmap_input/
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import laspy

from parse_scan import parse_scan, parse_header, DISTANCE_UNIT_M
from parse_imr import parse_imr


def find_revolution_boundaries(azimuths: np.ndarray) -> list[int]:
    """
    Find packet indices where azimuth wraps around (new revolution).
    azimuths: (N, 8) uint16 — hundredths of degree.
    Returns list of packet indices where each revolution starts.
    """
    # Use first azimuth column (block 0)
    az = azimuths[:, 0].astype(np.float32)
    # Detect wrap: large negative jump (e.g. 359° → 0°)
    diff = np.diff(az)
    wraps = np.where(diff < -18000)[0] + 1  # 180° negative jump threshold
    boundaries = [0] + wraps.tolist() + [len(az)]
    return boundaries


def export_revolution_laz(
    scan, rev_idx: int, pkt_start: int, pkt_end: int,
    output_dir: Path, min_range_m: float = 0.8,
):
    """Export one revolution's points as a LAZ file."""
    n = pkt_end - pkt_start
    if n == 0:
        return

    # Extract slice
    x = scan.x[pkt_start:pkt_end].ravel().astype(np.float64)
    y = scan.y[pkt_start:pkt_end].ravel().astype(np.float64)
    z = scan.z[pkt_start:pkt_end].ravel().astype(np.float64)
    dist = scan.distances[pkt_start:pkt_end].ravel()
    refl = scan.reflectivity[pkt_start:pkt_end].ravel()
    ts = scan.timestamps[pkt_start:pkt_end]

    # Per-point timestamps: repeat packet timestamp for all 256 points
    pt_times = np.repeat(ts.astype(np.float64) / 1e6, 256)  # seconds

    # Range filter
    dist_m = dist.astype(np.float32) * DISTANCE_UNIT_M
    mask = (dist_m >= min_range_m) & (dist_m <= 200.0)
    x, y, z = x[mask], y[mask], z[mask]
    refl = refl[mask]
    pt_times = pt_times[mask]

    if len(x) == 0:
        return

    # Write LAZ with GPS time
    hdr = laspy.LasHeader(point_format=1, version="1.2")
    hdr.offsets = np.array([np.floor(x.min()), np.floor(y.min()), np.floor(z.min())])
    hdr.scales = np.array([0.001, 0.001, 0.001])
    las = laspy.LasData(hdr)
    las.x = x
    las.y = y
    las.z = z
    las.intensity = refl.astype(np.uint16) * 256
    las.gps_time = pt_times

    outpath = output_dir / f"laz_{rev_idx:04d}.laz"
    las.write(str(outpath))
    return len(x)


def export_imu_csv_per_revolution(
    imu, boundaries: list[int], scan_timestamps: np.ndarray,
    output_dir: Path,
):
    """
    Export one imu_NNNN.csv per revolution, matching laz_NNNN.laz.
    Each CSV contains IMU records spanning the revolution's time range.
    """
    gyro_rad = np.deg2rad(imu.gyro)
    imu_times = imu.time  # seconds
    n_revs = len(boundaries) - 1

    for rev_idx in range(n_revs):
        # Revolution time range (from scan timestamps, in seconds)
        t_start = scan_timestamps[boundaries[rev_idx]] / 1e6
        t_end = scan_timestamps[min(boundaries[rev_idx + 1], len(scan_timestamps) - 1) - 1] / 1e6

        # Small overlap to ensure continuity
        mask = (imu_times >= t_start - 0.01) & (imu_times <= t_end + 0.01)
        idxs = np.where(mask)[0]

        outpath = output_dir / f"imu_{rev_idx:04d}.csv"
        with open(outpath, "w") as f:
            f.write("timestamp,timestampUnix,gyroX,gyroY,gyroZ,accX,accY,accZ\n")
            for i in idxs:
                t_ns = int(imu_times[i] * 1e9)
                f.write(f"{t_ns},{t_ns},"
                        f"{gyro_rad[i,0]:.9f},{gyro_rad[i,1]:.9f},{gyro_rad[i,2]:.9f},"
                        f"{imu.accel[i,0]:.9f},{imu.accel[i,1]:.9f},{imu.accel[i,2]:.9f}\n")

    print(f"  Saved: {n_revs} imu_NNNN.csv files ({imu.n_records:,} total IMU records)")


def main():
    parser = argparse.ArgumentParser(
        description="Convert RESEPI data to HDMapping input format"
    )
    parser.add_argument("input_dir", help="RESEPI session directory")
    parser.add_argument("-o", "--output", default="hdmap_input",
                        help="Output directory (default: hdmap_input)")
    parser.add_argument("--min-range", type=float, default=0.8,
                        help="Min range filter in metres (default: 0.8)")
    args = parser.parse_args()

    inp = Path(args.input_dir)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    # Find files
    scan_path = inp / "lidar" / "lidar.scan"
    imr_candidates = list(inp.rglob("*.imr"))
    if not scan_path.exists():
        print(f"ERROR: {scan_path} not found")
        sys.exit(1)
    if not imr_candidates:
        print("ERROR: No .imr file found")
        sys.exit(1)
    imr_path = imr_candidates[0]

    print(f"Scan: {scan_path}")
    print(f"IMU:  {imr_path}")
    print(f"Output: {out}/")
    print()

    # Parse scan (sensor-frame XYZ — HDMapping will do its own SLAM)
    t0 = time.perf_counter()
    scan = parse_scan(str(scan_path), compute_xyz=True)
    print(f"Parsed scan: {scan.n_packets:,} packets in {time.perf_counter()-t0:.2f}s")

    # Split into revolutions
    boundaries = find_revolution_boundaries(scan.azimuths)
    n_revs = len(boundaries) - 1
    print(f"Revolutions: {n_revs}")

    # Export per-revolution LAZ files
    t1 = time.perf_counter()
    total_pts = 0
    for i in range(n_revs):
        n = export_revolution_laz(
            scan, i, boundaries[i], boundaries[i + 1],
            out, min_range_m=args.min_range,
        )
        if n:
            total_pts += n
        if (i + 1) % 100 == 0:
            print(f"  ... {i+1}/{n_revs} revolutions exported")

    print(f"Exported {n_revs} LAZ files ({total_pts:,} pts) in {time.perf_counter()-t1:.2f}s")

    # Parse and export IMU (one CSV per revolution to match LAZ files)
    print()
    imu = parse_imr(str(imr_path))
    export_imu_csv_per_revolution(imu, boundaries, scan.timestamps, out)

    print(f"\nDone. HDMapping input directory: {out}/")
    print(f"  LAZ files: {n_revs}")
    print(f"  IMU files: {n_revs} (matched pairs)")


if __name__ == "__main__":
    main()
