#!/usr/bin/env python3
"""
Convert parsed RESEPI data -> ROS 1 bag file for FAST-LIVO2.

Reads the output of parse_data.py and produces a ROS 1 bag with:
  - /hesai/pandar              (sensor_msgs/PointCloud2, XT-32 format, ~10 Hz)
  - /imu/data                  (sensor_msgs/Imu, 200 Hz)
  - /camera/image/compressed   (sensor_msgs/CompressedImage, ~0.5-2 Hz)

The PointCloud2 uses the xt32_ros::Point layout (48 bytes per point) matching
FAST-LIVO2's xt32_handler() expectation: PCL_ADD_POINT4D + float intensity +
double timestamp + uint16_t ring, with EIGEN_ALIGN16 padding.

Usage:
    python resepi_to_rosbag_fastlivo2.py /tmp/resepi_parsed/ -o /tmp/resepi_fastlivo2.bag
    python resepi_to_rosbag_fastlivo2.py /tmp/resepi_parsed/ --no-camera  # LiDAR+IMU only
    python resepi_to_rosbag_fastlivo2.py /tmp/resepi_parsed/ --img-scale 0.25  # 1/4 res images
"""

import argparse
import csv
import json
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
UINT32_WRAP = 2**32

# XT-32 point layout (48 bytes per point, matching xt32_ros::Point with EIGEN_ALIGN16)
# struct EIGEN_ALIGN16 { PCL_ADD_POINT4D; float intensity; <pad4>; double timestamp; uint16_t ring; <pad14>; }
XT32_POINT_STEP = 48
XT32_POINT_DTYPE = np.dtype([
    ("x", "<f4"),            # offset 0
    ("y", "<f4"),            # offset 4
    ("z", "<f4"),            # offset 8
    ("_pad0", "<f4"),        # offset 12 (PCL_ADD_POINT4D padding)
    ("intensity", "<f4"),    # offset 16
    ("_pad1", "<f4"),        # offset 20 (alignment padding for double)
    ("timestamp", "<f8"),    # offset 24 (double, absolute GPS time in seconds)
    ("ring", "<u2"),         # offset 32
    ("_pad2", "u1", (14,)),  # offset 34 (EIGEN_ALIGN16 padding to 48)
])
assert XT32_POINT_DTYPE.itemsize == XT32_POINT_STEP

# Hesai XT-32 packet structure (808 bytes)
HESAI_PACKET_DTYPE = np.dtype([
    ("timestamp", "<u4"),         # 4 bytes
    ("_pad1", "u1", (4,)),        # 4 bytes
    ("azimuths", "<u2", (8,)),    # 16 bytes
    ("_pad2", "u1", (16,)),       # 16 bytes (total header: 40)
    ("point_data", "u1", (768,)), # 768 bytes (8 blocks x 32 ch x 3 B)
])
assert HESAI_PACKET_DTYPE.itemsize == PACKET_SIZE


# ---------------------------------------------------------------------------
# Time synchronization (shared with LIO-SAM converter)
# ---------------------------------------------------------------------------

def compute_gps_week_start(imu_first_s, cam_first_s):
    approx_week_start = cam_first_s - imu_first_s
    gps_week = round(approx_week_start / 604800)
    return gps_week * 604800


def unwrap_lidar_timestamps(raw_timestamps_us):
    ts = raw_timestamps_us.astype(np.float64)
    diffs = np.diff(ts)
    wrap_indices = np.where(diffs < -1e9)[0]
    if len(wrap_indices) > 0:
        result = ts.copy()
        wrap_cumsum = np.zeros(len(ts))
        for idx in wrap_indices:
            wrap_cumsum[idx + 1:] += UINT32_WRAP
        result += wrap_cumsum
        return result
    return ts


def align_lidar_to_imu(lidar_times_us, imu_first_s, lidar_header):
    lidar_unwrapped = unwrap_lidar_timestamps(lidar_times_us)
    lidar_s = lidar_unwrapped / 1e6
    lidar_offset = imu_first_s - lidar_s[0]
    return lidar_s + lidar_offset


# ---------------------------------------------------------------------------
# IMU conversion (identity quaternion — FAST-LIVO2 integrates internally)
# ---------------------------------------------------------------------------

def convert_imu(parsed_dir, typestore, writer, conn_imu, gps_week_start, max_seconds=None):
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
    # Identity quaternion — FAST-LIVO2's IEKF integrates gyro/accel internally
    q_identity = Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)

    count = 0
    first_t = last_t = 0.0

    with open(imu_csv) as f:
        reader = csv.DictReader(f)
        for row in reader:
            t_sow = float(row["timestamp_s"])
            t_total = gps_week_start + t_sow
            t_ns = int(t_total * 1e9)

            sec = int(t_total)
            nsec = int((t_total - sec) * 1e9)

            gx = float(row["gx_dps"]) * DEG2RAD
            gy = float(row["gy_dps"]) * DEG2RAD
            gz = float(row["gz_dps"]) * DEG2RAD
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

            if max_seconds is not None and (t_sow - first_t) >= max_seconds:
                break

    return count, first_t, last_t


# ---------------------------------------------------------------------------
# LiDAR conversion (xt32_ros::Point format for FAST-LIVO2)
# ---------------------------------------------------------------------------

def load_lidar_header(parsed_dir):
    hdr_path = parsed_dir / "lidar" / "header.json"
    with open(hdr_path) as f:
        return json.load(f)


def decode_packets_to_sweeps_xt32(packets_bin, header_json):
    """Decode raw LiDAR packets into sweeps with xt32_ros::Point format (48 bytes)."""
    raw = np.fromfile(packets_bin, dtype=HESAI_PACKET_DTYPE)
    n_packets = len(raw)

    vert_angles = np.array(header_json["vertical_angles_deg"], dtype=np.float32)
    az_corrections = np.array(header_json["azimuth_corrections_deg"], dtype=np.float32)

    timestamps = raw["timestamp"]
    azimuths = raw["azimuths"]
    pd = raw["point_data"].reshape(n_packets, 8, 32, 3)

    distances = (pd[:, :, :, 0].astype(np.uint16)
                 | (pd[:, :, :, 1].astype(np.uint16) << 8))
    reflectivity = pd[:, :, :, 2]

    # Detect sweep boundaries
    az_first = azimuths[:, 0].astype(np.float64) / 100.0
    az_diffs = np.diff(az_first)
    sweep_starts = np.where(az_diffs < -180.0)[0] + 1
    sweep_starts = np.concatenate([[0], sweep_starts, [n_packets]])

    sweeps = []
    for i in range(len(sweep_starts) - 1):
        s = sweep_starts[i]
        e = sweep_starts[i + 1]
        if e - s < 10:
            continue

        pkt_slice = slice(s, e)
        n_pkt = e - s
        sweep_ts = timestamps[s]

        dist_m = distances[pkt_slice].astype(np.float32) * DISTANCE_UNIT_M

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

        # Per-point absolute timestamp (us, will be converted to seconds later)
        pkt_times = timestamps[pkt_slice].astype(np.float64)
        pkt_rel = pkt_times - float(sweep_ts)
        pkt_rel[pkt_rel < -1e9] += UINT32_WRAP
        pkt_abs_us = float(sweep_ts) + pkt_rel
        pkt_abs_expanded = np.broadcast_to(
            pkt_abs_us[:, np.newaxis, np.newaxis], (n_pkt, 8, 32)
        ).copy()

        rings = np.broadcast_to(
            np.arange(32, dtype=np.uint16)[np.newaxis, np.newaxis, :],
            (n_pkt, 8, 32),
        ).copy()

        mask = distances[pkt_slice] > 0
        n_valid = np.count_nonzero(mask)
        if n_valid == 0:
            continue

        # Build xt32_ros::Point array (48 bytes per point)
        points = np.zeros(n_valid, dtype=XT32_POINT_DTYPE)
        points["x"] = x[mask]
        points["y"] = y[mask]
        points["z"] = z[mask]
        points["_pad0"] = 0.0
        points["intensity"] = reflectivity[pkt_slice][mask].astype(np.float32)
        points["_pad1"] = 0.0
        points["timestamp"] = pkt_abs_expanded[mask] / 1e6  # us -> seconds (aligned later)
        points["ring"] = rings[mask]

        sweeps.append((sweep_ts, points))

    return sweeps, timestamps


def convert_lidar(parsed_dir, typestore, writer, conn_lidar, gps_week_start, imu_first_s, max_seconds=None):
    packets_bin = parsed_dir / "lidar" / "packets.bin"
    if not packets_bin.exists():
        print("  WARNING: lidar/packets.bin not found, skipping LiDAR")
        return 0

    header_json = load_lidar_header(parsed_dir)

    Time = typestore.types["builtin_interfaces/msg/Time"]
    Header = typestore.types["std_msgs/msg/Header"]
    PointCloud2 = typestore.types["sensor_msgs/msg/PointCloud2"]
    PointField = typestore.types["sensor_msgs/msg/PointField"]

    # xt32_ros::Point fields (offsets match PCL struct with EIGEN_ALIGN16)
    fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        PointField(name="intensity", offset=16, datatype=PointField.FLOAT32, count=1),
        PointField(name="timestamp", offset=24, datatype=PointField.FLOAT64, count=1),
        PointField(name="ring", offset=32, datatype=PointField.UINT16, count=1),
    ]

    print("  Decoding LiDAR packets into sweeps (XT-32 format)...")
    t0 = time.perf_counter()
    sweeps, raw_timestamps = decode_packets_to_sweeps_xt32(packets_bin, header_json)
    print(f"  {len(sweeps)} sweeps decoded in {time.perf_counter() - t0:.1f}s")

    # Align LiDAR timestamps to IMU time
    lidar_sow = align_lidar_to_imu(raw_timestamps, imu_first_s, header_json)
    lidar_offset_s = lidar_sow[0] - unwrap_lidar_timestamps(raw_timestamps)[0] / 1e6

    raw_to_idx = {}
    for i, rt in enumerate(raw_timestamps):
        if int(rt) not in raw_to_idx:
            raw_to_idx[int(rt)] = i

    count = 0
    first_sow = None
    for sweep_ts_raw, points in sweeps:
        idx = raw_to_idx.get(int(sweep_ts_raw), 0)
        t_sow = lidar_sow[idx]

        if first_sow is None:
            first_sow = t_sow
        if max_seconds is not None and (t_sow - first_sow) >= max_seconds:
            break

        t_total = gps_week_start + t_sow
        t_ns = int(t_total * 1e9)

        sec = int(t_total)
        nsec = int((t_total - sec) * 1e9)

        # Adjust per-point timestamps to GPS total seconds
        points["timestamp"] = points["timestamp"] + lidar_offset_s + gps_week_start

        n_points = len(points)
        point_data = np.frombuffer(points.tobytes(), dtype=np.uint8)

        msg = PointCloud2(
            header=Header(seq=count, stamp=Time(sec=sec, nanosec=nsec), frame_id="hesai"),
            height=1,
            width=n_points,
            fields=fields,
            is_bigendian=False,
            point_step=XT32_POINT_STEP,
            row_step=n_points * XT32_POINT_STEP,
            data=point_data,
            is_dense=True,
        )

        data = typestore.serialize_ros1(msg, "sensor_msgs/msg/PointCloud2")
        writer.write(conn_lidar, t_ns, data)
        count += 1

    return count


# ---------------------------------------------------------------------------
# Camera conversion (CompressedImage, optionally downscaled)
# ---------------------------------------------------------------------------

def convert_camera(parsed_dir, typestore, writer, conn_cam, gps_week_start, img_scale=None):
    """Read camera images and write CompressedImage messages.

    If img_scale is given (e.g. 0.125), images are decoded, resized, and re-encoded.
    Requires Pillow for resizing.
    """
    cam_dir = parsed_dir / "camera"
    index_csv = cam_dir / "index.csv"
    img_dir = cam_dir / "images"

    if not index_csv.exists():
        print("  WARNING: camera/index.csv not found, skipping camera")
        return 0

    Time = typestore.types["builtin_interfaces/msg/Time"]
    Header = typestore.types["std_msgs/msg/Header"]
    CompressedImage = typestore.types["sensor_msgs/msg/CompressedImage"]

    resize_fn = None
    if img_scale is not None and img_scale < 1.0:
        try:
            from PIL import Image
            import io

            def resize_fn(jpeg_bytes):
                img = Image.open(io.BytesIO(jpeg_bytes))
                new_w = int(img.width * img_scale)
                new_h = int(img.height * img_scale)
                img = img.resize((new_w, new_h), Image.LANCZOS)
                buf = io.BytesIO()
                img.save(buf, format='JPEG', quality=85)
                return buf.getvalue(), new_w, new_h

            print(f"  [camera] Image downscale: {img_scale}x (using Pillow)")
        except ImportError:
            print("  WARNING: Pillow not installed, publishing full-resolution images")
            print("  Install with: pip install Pillow")
            resize_fn = None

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

            if resize_fn is not None:
                jpeg_bytes, w, h = resize_fn(jpeg_bytes)
                if count == 0:
                    print(f"  [camera] First image resized to {w}x{h}")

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
        description="Convert parsed RESEPI data -> ROS 1 bag for FAST-LIVO2",
    )
    parser.add_argument("parsed_dir", help="Path to parsed RESEPI output directory")
    parser.add_argument("-o", "--output", default=None,
                        help="Output bag path (default: <parsed_dir>/resepi_fastlivo2.bag)")
    parser.add_argument("--no-camera", action="store_true",
                        help="Skip camera data (LiDAR+IMU only, set img_en=0 in config)")
    parser.add_argument("--img-scale", type=float, default=0.125,
                        help="Image downscale factor (default: 0.125 = 1/8 of original)")
    parser.add_argument("--max-seconds", type=float, default=None,
                        help="Only convert first N seconds of data (for fast testing)")
    args = parser.parse_args()

    parsed_dir = Path(args.parsed_dir).resolve()
    if not parsed_dir.is_dir():
        print(f"ERROR: {parsed_dir} is not a directory")
        sys.exit(1)

    bag_path = Path(args.output) if args.output else parsed_dir / "resepi_fastlivo2.bag"
    bag_path = bag_path.resolve()
    bag_path.parent.mkdir(parents=True, exist_ok=True)
    if bag_path.exists():
        bag_path.unlink()

    print(f"Input:  {parsed_dir}")
    print(f"Output: {bag_path}")
    print(f"Camera: {'disabled' if args.no_camera else f'enabled (scale={args.img_scale})'}")
    if args.max_seconds:
        print(f"Duration: first {args.max_seconds}s only")
    print()

    # Time synchronization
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

    if imu_first_s is not None and cam_first_s is not None:
        gps_week_start = compute_gps_week_start(imu_first_s, cam_first_s)
        print(f"GPS week start: {gps_week_start:.0f} s (week {int(gps_week_start/604800)})")
    elif cam_first_s is not None:
        gps_week_start = 0
    elif imu_first_s is not None:
        gps_week_start = 0
        print("WARNING: No camera timestamps -- using relative IMU time")
    else:
        print("ERROR: No IMU or camera data found")
        sys.exit(1)

    print()

    typestore = get_typestore(Stores.ROS1_NOETIC)
    t_start = time.perf_counter()

    with Writer(bag_path) as writer:
        conn_imu = writer.add_connection(
            "/imu/data", "sensor_msgs/msg/Imu", typestore=typestore,
        )
        conn_lidar = writer.add_connection(
            "/hesai/pandar", "sensor_msgs/msg/PointCloud2", typestore=typestore,
        )

        conn_cam = None
        if not args.no_camera:
            conn_cam = writer.add_connection(
                "/camera/image/compressed", "sensor_msgs/msg/CompressedImage",
                typestore=typestore,
            )

        # IMU
        print("--- IMU ---")
        t0 = time.perf_counter()
        n_imu, imu_t0, imu_t1 = convert_imu(
            parsed_dir, typestore, writer, conn_imu, gps_week_start,
            max_seconds=args.max_seconds,
        )
        print(f"  {n_imu:,} messages written ({time.perf_counter() - t0:.1f}s)")

        # LiDAR
        print("--- LiDAR ---")
        t0 = time.perf_counter()
        if imu_first_s is None:
            imu_first_s = 0.0
        n_lidar = convert_lidar(
            parsed_dir, typestore, writer, conn_lidar, gps_week_start, imu_first_s,
            max_seconds=args.max_seconds,
        )
        print(f"  {n_lidar:,} sweep messages written ({time.perf_counter() - t0:.1f}s)")

        # Camera
        n_cam = 0
        if not args.no_camera and conn_cam is not None:
            print("--- Camera ---")
            t0 = time.perf_counter()
            n_cam = convert_camera(
                parsed_dir, typestore, writer, conn_cam, gps_week_start,
                img_scale=args.img_scale,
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
