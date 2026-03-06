#!/usr/bin/env python3
"""
Convert parsed RESEPI data → ROS 1 bag file for R3LIVE++.

Reads the output of parse_data.py (imu/imu.csv, lidar/header.bin + packets.bin,
camera/index.csv + images/) and produces a ROS 1 bag with:
  - /imu/data           (sensor_msgs/Imu, 200 Hz)
  - /laser_cloud_flat   (sensor_msgs/PointCloud2, ~10 Hz sweeps)
  - /camera/image_color/compressed (sensor_msgs/CompressedImage, ~0.5 Hz)

Usage:
    python resepi_to_rosbag.py /tmp/resepi_parsed/ -o /tmp/resepi.bag
"""

import argparse
import csv
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

from rosbags.rosbag1 import Writer
from rosbags.typesys import Stores, get_typestore

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PACKET_SIZE = 808
DISTANCE_UNIT_M = 0.004  # 4 mm per count
UINT32_WRAP = 2**32  # 4294967296 µs = 4294.967296 s

# OUST64-compatible point layout for R3LIVE++ (32 bytes per point)
POINT_STEP = 32
POINT_DTYPE = np.dtype([
    ("x", "<f4"),            # 0
    ("y", "<f4"),            # 4
    ("z", "<f4"),            # 8
    ("intensity", "<f4"),    # 12
    ("t", "<u4"),            # 16  (ns offset from sweep start)
    ("reflectivity", "<u2"), # 20
    ("ring", "u1"),          # 22
    ("_pad0", "u1"),         # 23
    ("ambient", "<u2"),      # 24
    ("_pad1", "<u2"),        # 26
    ("range", "<u4"),        # 28
])
assert POINT_DTYPE.itemsize == POINT_STEP

# Hesai XT-32 packet structure (808 bytes)
HESAI_PACKET_DTYPE = np.dtype([
    ("timestamp", "<u4"),         # 4 bytes
    ("_pad1", "u1", (4,)),        # 4 bytes
    ("azimuths", "<u2", (8,)),    # 16 bytes
    ("_pad2", "u1", (16,)),       # 16 bytes (total header: 40)
    ("point_data", "u1", (768,)), # 768 bytes (8 blocks × 32 ch × 3 B)
])
assert HESAI_PACKET_DTYPE.itemsize == PACKET_SIZE


# ---------------------------------------------------------------------------
# Time synchronization
# ---------------------------------------------------------------------------

def compute_gps_week_start(imu_first_s, cam_first_s):
    """
    Compute GPS week start (seconds since GPS epoch) from the relationship
    between IMU time (GPS seconds-of-week) and camera time (GPS total seconds).

    Returns GPS week start in total GPS seconds.
    """
    # GPS week start = camera_time - imu_time (approximately)
    # Round to nearest multiple of 604800 (seconds per week)
    approx_week_start = cam_first_s - imu_first_s
    gps_week = round(approx_week_start / 604800)
    return gps_week * 604800


def unwrap_lidar_timestamps(raw_timestamps_us):
    """
    Unwrap uint32 µs LiDAR timestamps that may wrap around at 2^32.
    Returns monotonically increasing timestamps in µs (float64).
    """
    ts = raw_timestamps_us.astype(np.float64)
    # Detect wraps: large negative jumps
    diffs = np.diff(ts)
    wrap_indices = np.where(diffs < -1e9)[0]  # wrap = huge negative jump

    offset = 0.0
    result = ts.copy()
    for idx in wrap_indices:
        offset += UINT32_WRAP
        result[idx + 1:] += UINT32_WRAP  # only shift once per wrap

    # Actually, re-do more carefully with cumulative wraps
    if len(wrap_indices) > 0:
        result = ts.copy()
        wrap_cumsum = np.zeros(len(ts))
        for idx in wrap_indices:
            wrap_cumsum[idx + 1:] += UINT32_WRAP
        result += wrap_cumsum

    return result


def align_lidar_to_imu(lidar_times_us, imu_first_s, lidar_header):
    """
    Align LiDAR timestamps to IMU GPS seconds-of-week.
    Returns LiDAR timestamps in GPS seconds-of-week.
    """
    lidar_unwrapped = unwrap_lidar_timestamps(lidar_times_us)
    lidar_s = lidar_unwrapped / 1e6

    # The LiDAR internal clock may differ from IMU clock.
    # We align the start of LiDAR data to the start of IMU data,
    # assuming they started at approximately the same time.
    lidar_offset = imu_first_s - lidar_s[0]
    return lidar_s + lidar_offset


# ---------------------------------------------------------------------------
# IMU conversion
# ---------------------------------------------------------------------------

def convert_imu(parsed_dir, typestore, writer, conn_imu, gps_week_start):
    """Read imu.csv and write sensor_msgs/Imu messages."""
    imu_csv = parsed_dir / "imu" / "imu.csv"
    if not imu_csv.exists():
        print("  WARNING: imu/imu.csv not found, skipping IMU")
        return 0, 0.0, 0.0

    Time = typestore.types["builtin_interfaces/msg/Time"]
    Header = typestore.types["std_msgs/msg/Header"]
    Imu = typestore.types["sensor_msgs/msg/Imu"]
    Vector3 = typestore.types["geometry_msgs/msg/Vector3"]
    Quaternion = typestore.types["geometry_msgs/msg/Quaternion"]

    DEG2RAD = np.pi / 180.0
    cov = np.zeros(9, dtype=np.float64)
    q_identity = Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)

    count = 0
    first_t = last_t = 0.0

    with open(imu_csv) as f:
        reader = csv.DictReader(f)
        for row in reader:
            t_sow = float(row["timestamp_s"])  # GPS seconds of week
            t_total = gps_week_start + t_sow    # GPS total seconds
            t_ns = int(t_total * 1e9)

            sec = int(t_total)
            nsec = int((t_total - sec) * 1e9)

            # gyro: deg/s → rad/s
            gx = float(row["gx_dps"]) * DEG2RAD
            gy = float(row["gy_dps"]) * DEG2RAD
            gz = float(row["gz_dps"]) * DEG2RAD

            # accel: already m/s²
            ax = float(row["ax_mss"])
            ay = float(row["ay_mss"])
            az = float(row["az_mss"])

            msg = Imu(
                header=Header(seq=count, stamp=Time(sec=sec, nanosec=nsec), frame_id="imu_link"),
                orientation=q_identity,
                orientation_covariance=cov,
                angular_velocity=Vector3(x=gx, y=gy, z=gz),
                angular_velocity_covariance=cov,
                linear_acceleration=Vector3(x=ax, y=ay, z=az),
                linear_acceleration_covariance=cov,
            )

            data = typestore.serialize_ros1(msg, "sensor_msgs/msg/Imu")
            writer.write(conn_imu, t_ns, data)

            if count == 0:
                first_t = t_sow
            last_t = t_sow
            count += 1

    return count, first_t, last_t


# ---------------------------------------------------------------------------
# LiDAR conversion
# ---------------------------------------------------------------------------

def load_lidar_header(parsed_dir):
    """Load LiDAR header info from header.json."""
    hdr_path = parsed_dir / "lidar" / "header.json"
    with open(hdr_path) as f:
        return json.load(f)


def decode_packets_to_sweeps(packets_bin, header_json):
    """
    Decode raw LiDAR packets into sweeps (360° rotations).

    Returns list of (sweep_time_us, points_array) where points_array has
    fields compatible with OUST64 PointCloud2.
    """
    raw = np.fromfile(packets_bin, dtype=HESAI_PACKET_DTYPE)
    n_packets = len(raw)

    vert_angles = np.array(header_json["vertical_angles_deg"], dtype=np.float32)
    az_corrections = np.array(header_json["azimuth_corrections_deg"], dtype=np.float32)

    # Extract packet data
    timestamps = raw["timestamp"]       # (N,) uint32 µs
    azimuths = raw["azimuths"]          # (N, 8) uint16 hundredths of degree
    pd = raw["point_data"].reshape(n_packets, 8, 32, 3)

    distances = (pd[:, :, :, 0].astype(np.uint16)
                 | (pd[:, :, :, 1].astype(np.uint16) << 8))
    reflectivity = pd[:, :, :, 2]       # uint8

    # Detect sweep boundaries by azimuth wrap-around
    # Use first azimuth of each packet
    az_first = azimuths[:, 0].astype(np.float64) / 100.0  # degrees
    az_diffs = np.diff(az_first)
    # Wrap-around: large negative jump (e.g., 359° → 1°)
    sweep_starts = np.where(az_diffs < -180.0)[0] + 1
    sweep_starts = np.concatenate([[0], sweep_starts, [n_packets]])

    sweeps = []
    for i in range(len(sweep_starts) - 1):
        s = sweep_starts[i]
        e = sweep_starts[i + 1]
        if e - s < 10:  # skip tiny partial sweeps
            continue

        pkt_slice = slice(s, e)
        n_pkt = e - s

        # Sweep timestamp = first packet timestamp
        sweep_ts = timestamps[s]

        # Compute XYZ for all points in this sweep
        dist_m = distances[pkt_slice].astype(np.float32) * DISTANCE_UNIT_M  # (n_pkt, 8, 32)

        # Azimuth per block: (n_pkt, 8) → (n_pkt, 8, 1) + corrections (32,)
        az_deg = (azimuths[pkt_slice].astype(np.float32) / 100.0)[:, :, np.newaxis] \
                 + az_corrections[np.newaxis, np.newaxis, :]
        az_rad = np.deg2rad(az_deg)

        el_rad = np.deg2rad(vert_angles)
        cos_el = np.cos(el_rad)
        sin_el = np.sin(el_rad)

        xy = dist_m * cos_el
        x = (xy * np.sin(az_rad)).astype(np.float32)
        y = (xy * np.cos(az_rad)).astype(np.float32)
        z = (dist_m * sin_el).astype(np.float32)

        # Per-point time offset from sweep start (ns)
        pkt_times = timestamps[pkt_slice]
        # Handle wrap within a sweep (unlikely but safe)
        pkt_rel = pkt_times.astype(np.int64) - int(sweep_ts)
        pkt_rel[pkt_rel < 0] += UINT32_WRAP
        # Expand to (n_pkt, 8, 32) — each block within a packet gets same time
        t_ns = (pkt_rel[:, np.newaxis, np.newaxis] * 1000).astype(np.uint32)
        t_ns = np.broadcast_to(t_ns, (n_pkt, 8, 32)).copy()

        # Ring number: channel index 0–31
        rings = np.broadcast_to(
            np.arange(32, dtype=np.uint8)[np.newaxis, np.newaxis, :],
            (n_pkt, 8, 32),
        ).copy()

        # Filter zero-distance points
        mask = distances[pkt_slice] > 0
        n_valid = np.count_nonzero(mask)

        if n_valid == 0:
            continue

        # Build OUST64-compatible point array
        points = np.zeros(n_valid, dtype=POINT_DTYPE)
        points["x"] = x[mask]
        points["y"] = y[mask]
        points["z"] = z[mask]
        points["intensity"] = reflectivity[pkt_slice][mask].astype(np.float32)
        points["t"] = t_ns[mask]
        points["reflectivity"] = reflectivity[pkt_slice][mask].astype(np.uint16)
        points["ring"] = rings[mask]
        points["range"] = distances[pkt_slice][mask].astype(np.uint32)

        sweeps.append((sweep_ts, points))

    return sweeps, timestamps


def convert_lidar(parsed_dir, typestore, writer, conn_lidar, gps_week_start, imu_first_s):
    """Read LiDAR packets.bin and write PointCloud2 sweep messages."""
    packets_bin = parsed_dir / "lidar" / "packets.bin"
    if not packets_bin.exists():
        print("  WARNING: lidar/packets.bin not found, skipping LiDAR")
        return 0

    header_json = load_lidar_header(parsed_dir)

    Time = typestore.types["builtin_interfaces/msg/Time"]
    Header = typestore.types["std_msgs/msg/Header"]
    PointCloud2 = typestore.types["sensor_msgs/msg/PointCloud2"]
    PointField = typestore.types["sensor_msgs/msg/PointField"]

    fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        PointField(name="intensity", offset=12, datatype=PointField.FLOAT32, count=1),
        PointField(name="t", offset=16, datatype=PointField.UINT32, count=1),
        PointField(name="reflectivity", offset=20, datatype=PointField.UINT16, count=1),
        PointField(name="ring", offset=22, datatype=PointField.UINT8, count=1),
        PointField(name="ambient", offset=24, datatype=PointField.UINT16, count=1),
        PointField(name="range", offset=28, datatype=PointField.UINT32, count=1),
    ]

    print("  Decoding LiDAR packets into sweeps...")
    t0 = time.perf_counter()
    sweeps, raw_timestamps = decode_packets_to_sweeps(packets_bin, header_json)
    print(f"  {len(sweeps)} sweeps decoded in {time.perf_counter() - t0:.1f}s")

    # Align LiDAR timestamps to IMU time
    lidar_sow = align_lidar_to_imu(raw_timestamps, imu_first_s, header_json)
    # Build a lookup: raw_timestamp → aligned GPS SOW
    # For sweeps, each sweep_ts is a raw uint32; look up its index
    raw_to_idx = {}
    for i, rt in enumerate(raw_timestamps):
        if int(rt) not in raw_to_idx:
            raw_to_idx[int(rt)] = i

    count = 0
    for sweep_ts_raw, points in sweeps:
        # Find aligned time for this sweep
        idx = raw_to_idx.get(int(sweep_ts_raw), 0)
        t_sow = lidar_sow[idx]
        t_total = gps_week_start + t_sow
        t_ns = int(t_total * 1e9)

        sec = int(t_total)
        nsec = int((t_total - sec) * 1e9)

        n_points = len(points)
        point_data = np.frombuffer(points.tobytes(), dtype=np.uint8)

        msg = PointCloud2(
            header=Header(seq=count, stamp=Time(sec=sec, nanosec=nsec), frame_id="lidar"),
            height=1,
            width=n_points,
            fields=fields,
            is_bigendian=False,
            point_step=POINT_STEP,
            row_step=n_points * POINT_STEP,
            data=point_data,
            is_dense=True,
        )

        data = typestore.serialize_ros1(msg, "sensor_msgs/msg/PointCloud2")
        writer.write(conn_lidar, t_ns, data)
        count += 1

    return count


# ---------------------------------------------------------------------------
# Camera conversion
# ---------------------------------------------------------------------------

def convert_camera(parsed_dir, typestore, writer, conn_cam, gps_week_start):
    """Read camera images and write CompressedImage messages."""
    cam_dir = parsed_dir / "camera"
    index_csv = cam_dir / "index.csv"
    img_dir = cam_dir / "images"

    if not index_csv.exists():
        print("  WARNING: camera/index.csv not found, skipping camera")
        return 0

    Time = typestore.types["builtin_interfaces/msg/Time"]
    Header = typestore.types["std_msgs/msg/Header"]
    CompressedImage = typestore.types["sensor_msgs/msg/CompressedImage"]

    count = 0
    with open(index_csv) as f:
        reader = csv.DictReader(f)
        for row in reader:
            t_total = float(row["timestamp_s"])  # GPS total seconds
            if t_total == 0:
                continue

            img_path = img_dir / row["filename"]
            if not img_path.exists():
                continue

            jpeg_bytes = img_path.read_bytes()
            t_ns = int(t_total * 1e9)
            sec = int(t_total)
            nsec = int((t_total - sec) * 1e9)

            msg = CompressedImage(
                header=Header(seq=count, stamp=Time(sec=sec, nanosec=nsec), frame_id="camera"),
                format="jpeg",
                data=np.frombuffer(jpeg_bytes, dtype=np.uint8),
            )

            data = typestore.serialize_ros1(msg, "sensor_msgs/msg/CompressedImage")
            writer.write(conn_cam, t_ns, data)
            count += 1

    return count


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Convert parsed RESEPI data → ROS 1 bag for R3LIVE++",
    )
    parser.add_argument("parsed_dir", help="Path to parsed RESEPI output directory")
    parser.add_argument("-o", "--output", default=None,
                        help="Output bag path (default: <parsed_dir>/resepi.bag)")
    args = parser.parse_args()

    parsed_dir = Path(args.parsed_dir).resolve()
    if not parsed_dir.is_dir():
        print(f"ERROR: {parsed_dir} is not a directory")
        sys.exit(1)

    bag_path = Path(args.output) if args.output else parsed_dir / "resepi.bag"
    bag_path = bag_path.resolve()

    # Ensure output directory exists
    bag_path.parent.mkdir(parents=True, exist_ok=True)
    # Remove existing bag (Writer won't overwrite)
    if bag_path.exists():
        bag_path.unlink()

    print(f"Input:  {parsed_dir}")
    print(f"Output: {bag_path}")
    print()

    # Determine time synchronization
    # Read first IMU timestamp (GPS seconds-of-week)
    imu_csv = parsed_dir / "imu" / "imu.csv"
    cam_index = parsed_dir / "camera" / "index.csv"

    imu_first_s = None
    if imu_csv.exists():
        with open(imu_csv) as f:
            reader = csv.DictReader(f)
            first_row = next(reader)
            imu_first_s = float(first_row["timestamp_s"])
        print(f"IMU first time (SOW): {imu_first_s:.6f} s")

    cam_first_s = None
    if cam_index.exists():
        with open(cam_index) as f:
            reader = csv.DictReader(f)
            for row in reader:
                t = float(row["timestamp_s"])
                if t > 0:
                    cam_first_s = t
                    break
        if cam_first_s:
            print(f"Camera first time (GPS total): {cam_first_s:.6f} s")

    # Compute GPS week start
    if imu_first_s is not None and cam_first_s is not None:
        gps_week_start = compute_gps_week_start(imu_first_s, cam_first_s)
        print(f"GPS week start: {gps_week_start:.0f} s (week {int(gps_week_start/604800)})")
    elif cam_first_s is not None:
        # No IMU — use camera time directly
        gps_week_start = 0  # camera times are already GPS total
        print("Using camera GPS total timestamps directly")
    elif imu_first_s is not None:
        # No camera — use IMU SOW with week 0 (relative time)
        gps_week_start = 0
        print("WARNING: No camera timestamps — using relative IMU time")
    else:
        print("ERROR: No IMU or camera data found")
        sys.exit(1)

    print()

    # Initialize typestore and writer
    typestore = get_typestore(Stores.ROS1_NOETIC)

    t_start = time.perf_counter()

    with Writer(bag_path) as writer:
        # Create connections
        conn_imu = writer.add_connection(
            "/imu/data", "sensor_msgs/msg/Imu", typestore=typestore,
        )
        conn_lidar = writer.add_connection(
            "/os_cloud_node/points", "sensor_msgs/msg/PointCloud2", typestore=typestore,
        )
        conn_cam = writer.add_connection(
            "/camera/image_color/compressed", "sensor_msgs/msg/CompressedImage",
            typestore=typestore,
        )

        # Convert IMU
        print("--- IMU ---")
        t0 = time.perf_counter()
        n_imu, imu_t0, imu_t1 = convert_imu(
            parsed_dir, typestore, writer, conn_imu, gps_week_start,
        )
        print(f"  {n_imu:,} messages written ({time.perf_counter() - t0:.1f}s)")

        # Convert LiDAR
        print("--- LiDAR ---")
        t0 = time.perf_counter()
        if imu_first_s is None:
            imu_first_s = 0.0
        n_lidar = convert_lidar(
            parsed_dir, typestore, writer, conn_lidar, gps_week_start, imu_first_s,
        )
        print(f"  {n_lidar:,} sweep messages written ({time.perf_counter() - t0:.1f}s)")

        # Convert Camera
        print("--- Camera ---")
        t0 = time.perf_counter()
        n_cam = convert_camera(
            parsed_dir, typestore, writer, conn_cam, gps_week_start,
        )
        print(f"  {n_cam:,} image messages written ({time.perf_counter() - t0:.1f}s)")

    elapsed = time.perf_counter() - t_start
    bag_size = bag_path.stat().st_size
    print()
    print(f"Bag written: {bag_path}")
    print(f"  Size: {bag_size / 1e6:.1f} MB")
    print(f"  IMU: {n_imu:,} | LiDAR sweeps: {n_lidar:,} | Camera: {n_cam:,}")
    print(f"  Total time: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
