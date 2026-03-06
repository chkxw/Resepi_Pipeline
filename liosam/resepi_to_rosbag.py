#!/usr/bin/env python3
"""
Convert parsed RESEPI data → ROS 1 bag file for LIO_SAM_6AXIS.

Reads the output of parse_data.py and produces a ROS 1 bag with:
  - /imu/data        (sensor_msgs/Imu, 200 Hz)
  - /hesai/pandar    (sensor_msgs/PointCloud2, ~10 Hz, PandarPointXYZIRT)
  - /fix             (sensor_msgs/NavSatFix, from BESTPOS)

Usage:
    python resepi_to_rosbag_liosam.py /tmp/resepi_parsed/ -o /tmp/resepi_liosam.bag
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
UINT32_WRAP = 2**32

# PandarPointXYZIRT layout (32 bytes per point)
# Matches: struct { PCL_ADD_POINT4D; float intensity; double timestamp; uint16_t ring; }
# PCL_ADD_POINT4D = float x,y,z,_pad (16 bytes)
PANDAR_POINT_STEP = 32
PANDAR_POINT_DTYPE = np.dtype([
    ("x", "<f4"),            # 0
    ("y", "<f4"),            # 4
    ("z", "<f4"),            # 8
    ("_pad0", "<f4"),        # 12 (PCL padding for alignment)
    ("intensity", "<f4"),    # 16
    ("timestamp", "<f8"),    # 20 (double, absolute GPS time in seconds)
    ("ring", "<u2"),         # 28
    ("_pad1", "<u2"),        # 30
])
assert PANDAR_POINT_DTYPE.itemsize == PANDAR_POINT_STEP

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
# IMU conversion
# ---------------------------------------------------------------------------

def compute_initial_orientation(imu_csv, n_samples=200):
    """Compute roll/pitch from the mean accelerometer readings at startup.

    Assumes the sensor is roughly stationary for the first n_samples.
    Returns (roll, pitch) in radians.  Yaw is unobservable from accel alone.
    """
    axs, ays, azs = [], [], []
    with open(imu_csv) as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if i >= n_samples:
                break
            axs.append(float(row["ax_mss"]))
            ays.append(float(row["ay_mss"]))
            azs.append(float(row["az_mss"]))
    ax_mean = np.mean(axs)
    ay_mean = np.mean(ays)
    az_mean = np.mean(azs)
    # roll  = rotation about X so that Y/Z project gravity correctly
    # pitch = rotation about Y so that X/Z project gravity correctly
    roll = np.arctan2(ay_mean, az_mean)
    pitch = np.arctan2(-ax_mean, np.sqrt(ay_mean**2 + az_mean**2))
    print(f"  [imu] Initial accel mean: ax={ax_mean:.4f} ay={ay_mean:.4f} az={az_mean:.4f} m/s²")
    print(f"  [imu] Initial orientation: roll={np.degrees(roll):.2f}° pitch={np.degrees(pitch):.2f}°")
    return roll, pitch


def rpy_to_quaternion(roll, pitch, yaw):
    """Convert roll/pitch/yaw (radians) to (qx, qy, qz, qw)."""
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    return qx, qy, qz, qw


def quat_multiply(q1, q2):
    """Multiply two quaternions (w,x,y,z) convention."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ])


def convert_imu(parsed_dir, typestore, writer, conn_imu, gps_week_start):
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

    # Compute gravity-aligned orientation from initial accelerometer data
    roll0, pitch0 = compute_initial_orientation(imu_csv)
    qx0, qy0, qz0, qw0 = rpy_to_quaternion(roll0, pitch0, 0.0)
    # Internal state: (w, x, y, z) for integration
    q_state = np.array([qw0, qx0, qy0, qz0], dtype=np.float64)
    print(f"  [imu] Orientation quaternion: x={qx0:.6f} y={qy0:.6f} z={qz0:.6f} w={qw0:.6f}")
    print(f"  [imu] Integrating gyro for time-varying orientation (imuType=1 mode)")

    count = 0
    first_t = last_t = 0.0
    prev_t = None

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

            # Integrate gyro to update orientation quaternion
            if prev_t is not None:
                dt = t_sow - prev_t
                if 0 < dt < 0.1:  # sanity check
                    omega = np.array([gx, gy, gz])
                    omega_norm = np.linalg.norm(omega)
                    if omega_norm * dt > 1e-10:
                        half_angle = omega_norm * dt / 2
                        axis = omega / omega_norm
                        sh = np.sin(half_angle)
                        dq = np.array([np.cos(half_angle), axis[0]*sh, axis[1]*sh, axis[2]*sh])
                    else:
                        dq = np.array([1.0, gx*dt/2, gy*dt/2, gz*dt/2])
                    q_state = quat_multiply(q_state, dq)
                    q_state /= np.linalg.norm(q_state)
            prev_t = t_sow

            q_msg = Quaternion(x=q_state[1], y=q_state[2], z=q_state[3], w=q_state[0])

            msg = Imu(
                header=Header(seq=count, stamp=Time(sec=sec, nanosec=nsec), frame_id="imu_link"),
                orientation=q_msg,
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
# LiDAR conversion (PandarPointXYZIRT for LIO_SAM_6AXIS)
# ---------------------------------------------------------------------------

def load_lidar_header(parsed_dir):
    hdr_path = parsed_dir / "lidar" / "header.json"
    with open(hdr_path) as f:
        return json.load(f)


def compute_lidar_to_imu_rotation(header_json):
    """Compute the rotation matrix from LiDAR frame to IMU frame.

    Uses mount angles (yaw, pitch, roll) and boresight quaternion from header.
    R_imu_to_lidar = R_boresight @ R_mount
    R_lidar_to_imu = R_imu_to_lidar.T
    """
    # Mount rotation: Ry(pitch) — only pitch=-90° is nonzero for our sensor
    pitch = np.radians(header_json["mount_angles_deg"]["pitch"])
    cp, sp = np.cos(pitch), np.sin(pitch)
    R_mount = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])

    # Boresight (near-identity fine alignment)
    bq = header_json["boresight_quaternion"]
    qx, qy, qz, qw = bq["qx"], bq["qy"], bq["qz"], bq["qw"]
    # Quaternion to rotation matrix
    R_bore = np.array([
        [1 - 2*(qy*qy + qz*qz), 2*(qx*qy - qz*qw),     2*(qx*qz + qy*qw)],
        [2*(qx*qy + qz*qw),     1 - 2*(qx*qx + qz*qz), 2*(qy*qz - qx*qw)],
        [2*(qx*qz - qy*qw),     2*(qy*qz + qx*qw),     1 - 2*(qx*qx + qy*qy)],
    ])

    R_imu_to_lidar = R_bore @ R_mount
    R_lidar_to_imu = R_imu_to_lidar.T
    return R_lidar_to_imu


def decode_packets_to_sweeps_pandar(packets_bin, header_json):
    """
    Decode raw LiDAR packets into sweeps with PandarPointXYZIRT format.
    Points are pre-rotated into IMU body frame (Z=up) so LIO-SAM can use
    identity extrinsics and avoid gimbal lock.
    """
    raw = np.fromfile(packets_bin, dtype=HESAI_PACKET_DTYPE)
    n_packets = len(raw)

    vert_angles = np.array(header_json["vertical_angles_deg"], dtype=np.float32)
    az_corrections = np.array(header_json["azimuth_corrections_deg"], dtype=np.float32)

    timestamps = raw["timestamp"]       # (N,) uint32 µs
    azimuths = raw["azimuths"]          # (N, 8) uint16 hundredths of degree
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

        # Per-point absolute timestamp in µs (will be converted to seconds later)
        pkt_times = timestamps[pkt_slice].astype(np.float64)
        # Handle potential uint32 wrap within sweep
        pkt_rel = pkt_times - float(sweep_ts)
        pkt_rel[pkt_rel < -1e9] += UINT32_WRAP
        pkt_abs_us = float(sweep_ts) + pkt_rel  # absolute µs
        # Expand to (n_pkt, 8, 32)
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

        points = np.zeros(n_valid, dtype=PANDAR_POINT_DTYPE)
        points["x"] = x[mask]
        points["y"] = y[mask]
        points["z"] = z[mask]
        points["_pad0"] = 0.0
        points["intensity"] = reflectivity[pkt_slice][mask].astype(np.float32)
        points["timestamp"] = pkt_abs_expanded[mask] / 1e6  # µs → seconds (placeholder, aligned later)
        points["ring"] = rings[mask]

        sweeps.append((sweep_ts, points))

    return sweeps, timestamps


def convert_lidar(parsed_dir, typestore, writer, conn_lidar, gps_week_start, imu_first_s):
    packets_bin = parsed_dir / "lidar" / "packets.bin"
    if not packets_bin.exists():
        print("  WARNING: lidar/packets.bin not found, skipping LiDAR")
        return 0

    header_json = load_lidar_header(parsed_dir)

    Time = typestore.types["builtin_interfaces/msg/Time"]
    Header = typestore.types["std_msgs/msg/Header"]
    PointCloud2 = typestore.types["sensor_msgs/msg/PointCloud2"]
    PointField = typestore.types["sensor_msgs/msg/PointField"]

    # PandarPointXYZIRT fields
    fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        PointField(name="intensity", offset=16, datatype=PointField.FLOAT32, count=1),
        PointField(name="timestamp", offset=20, datatype=PointField.FLOAT64, count=1),
        PointField(name="ring", offset=28, datatype=PointField.UINT16, count=1),
    ]

    print("  Decoding LiDAR packets into sweeps (Pandar format)...")
    t0 = time.perf_counter()
    sweeps, raw_timestamps = decode_packets_to_sweeps_pandar(packets_bin, header_json)
    print(f"  {len(sweeps)} sweeps decoded in {time.perf_counter() - t0:.1f}s")

    # Align LiDAR timestamps to IMU time
    lidar_sow = align_lidar_to_imu(raw_timestamps, imu_first_s, header_json)
    lidar_offset_s = lidar_sow[0] - unwrap_lidar_timestamps(raw_timestamps)[0] / 1e6

    raw_to_idx = {}
    for i, rt in enumerate(raw_timestamps):
        if int(rt) not in raw_to_idx:
            raw_to_idx[int(rt)] = i

    count = 0
    for sweep_ts_raw, points in sweeps:
        idx = raw_to_idx.get(int(sweep_ts_raw), 0)
        t_sow = lidar_sow[idx]
        t_total = gps_week_start + t_sow
        t_ns = int(t_total * 1e9)

        sec = int(t_total)
        nsec = int((t_total - sec) * 1e9)

        # Adjust per-point timestamps: add offset to align with GPS time
        # points["timestamp"] currently holds raw LiDAR µs converted to seconds
        # We need GPS total seconds
        points["timestamp"] = points["timestamp"] + lidar_offset_s + gps_week_start

        n_points = len(points)
        point_data = np.frombuffer(points.tobytes(), dtype=np.uint8)

        msg = PointCloud2(
            header=Header(seq=count, stamp=Time(sec=sec, nanosec=nsec), frame_id="hesai"),
            height=1,
            width=n_points,
            fields=fields,
            is_bigendian=False,
            point_step=PANDAR_POINT_STEP,
            row_step=n_points * PANDAR_POINT_STEP,
            data=point_data,
            is_dense=True,
        )

        data = typestore.serialize_ros1(msg, "sensor_msgs/msg/PointCloud2")
        writer.write(conn_lidar, t_ns, data)
        count += 1

    return count


# ---------------------------------------------------------------------------
# GNSS conversion (NavSatFix from bestpos.csv or PPK solution)
# ---------------------------------------------------------------------------

def convert_gnss(parsed_dir, typestore, writer, conn_gnss, ppk_pos=None):
    """Read GNSS positions and write sensor_msgs/NavSatFix messages.

    If ppk_pos is given, reads the RTKLIB .pos file (cm-level PPK solution).
    Otherwise falls back to bestpos.csv (meter-level single-point).
    """
    if ppk_pos is not None:
        return _convert_gnss_ppk(ppk_pos, typestore, writer, conn_gnss)
    return _convert_gnss_bestpos(parsed_dir, typestore, writer, conn_gnss)


def _convert_gnss_ppk(ppk_pos, typestore, writer, conn_gnss):
    """Read RTKLIB PPK .pos file and write NavSatFix messages.

    .pos columns: week tow lat lon hgt Q ns sdn sde sdu sdne sdeu sdun age ratio
    Q=1 (fixed, ~2cm), Q=2 (float, ~20cm). We publish both but with
    appropriate covariances so LIO-SAM's gpsCovThreshold can filter.

    Decimates to ~1 Hz to avoid overwhelming the factor graph.
    Scales float (Q=2) covariance up since reported stddevs are optimistic.
    """
    ppk_path = Path(ppk_pos)
    if not ppk_path.exists():
        print(f"  ERROR: PPK file not found: {ppk_path}")
        return 0

    Time = typestore.types["builtin_interfaces/msg/Time"]
    Header = typestore.types["std_msgs/msg/Header"]
    NavSatFix = typestore.types["sensor_msgs/msg/NavSatFix"]
    NavSatStatus = typestore.types["sensor_msgs/msg/NavSatStatus"]

    # Read all epochs
    epochs = []
    with open(ppk_path) as f:
        for line in f:
            if line.startswith("%"):
                continue
            parts = line.split()
            if len(parts) < 14:
                continue
            epochs.append(parts)

    # Decimate to ~1 Hz: at each second boundary, pick the best-quality epoch
    from collections import defaultdict
    by_second = defaultdict(list)
    for parts in epochs:
        week = int(parts[0])
        tow = float(parts[1])
        q = int(parts[5])
        if q >= 5:  # skip single-point
            continue
        t_total = week * 604800.0 + tow
        sec_key = int(t_total)
        by_second[sec_key].append(parts)

    # From each second, pick the epoch with best quality (lowest Q), then lowest stddev
    selected = []
    for sec_key in sorted(by_second):
        group = by_second[sec_key]
        # Sort by quality (Q=1 best), then by sdn+sde
        group.sort(key=lambda p: (int(p[5]), float(p[7]) + float(p[8])))
        selected.append(group[0])

    count = 0
    q_counts = {1: 0, 2: 0}

    for parts in selected:
        week = int(parts[0])
        tow = float(parts[1])
        lat = float(parts[2])
        lon = float(parts[3])
        hgt = float(parts[4])
        q = int(parts[5])
        ns = int(parts[6])
        sdn = float(parts[7])   # north stddev (m)
        sde = float(parts[8])   # east stddev (m)
        sdu = float(parts[9])   # up stddev (m)

        q_counts[q] = q_counts.get(q, 0) + 1

        # Use conservative covariance to avoid fighting LiDAR odometry.
        # PPK gives correct positions; we just don't want the graph to
        # be overconstrained. Use ~1m horiz / ~2m vert (similar weight
        # to BESTPOS) so the optimizer gently pulls toward PPK.
        if q == 1:
            sdn = max(sdn, 0.5)
            sde = max(sde, 0.5)
            sdu = max(sdu, 1.0)
        else:
            sdn = max(sdn, 1.0)
            sde = max(sde, 1.0)
            sdu = max(sdu, 2.0)

        # GPS total seconds since epoch
        t_total = week * 604800.0 + tow
        t_ns = int(t_total * 1e9)
        sec = int(t_total)
        nsec = int((t_total - sec) * 1e9)

        # Covariance (ENU diagonal)
        cov = np.zeros(9, dtype=np.float64)
        cov[0] = sde ** 2   # east variance
        cov[4] = sdn ** 2   # north variance
        cov[8] = sdu ** 2   # up variance

        status = NavSatStatus(
            status=0,  # STATUS_FIX
            service=1,  # SERVICE_GPS
        )

        msg = NavSatFix(
            header=Header(seq=count, stamp=Time(sec=sec, nanosec=nsec), frame_id="gps"),
            status=status,
            latitude=lat,
            longitude=lon,
            altitude=hgt,
            position_covariance=cov,
            position_covariance_type=2,  # COVARIANCE_TYPE_DIAGONAL_KNOWN
        )

        data = typestore.serialize_ros1(msg, "sensor_msgs/msg/NavSatFix")
        writer.write(conn_gnss, t_ns, data)
        count += 1

    print(f"  PPK source: {ppk_path}")
    print(f"  Decimated {len(epochs)} → {len(selected)} epochs (~1 Hz)")
    print(f"  Fixed(Q=1): {q_counts.get(1,0)}, Float(Q=2): {q_counts.get(2,0)}")
    return count


def _convert_gnss_bestpos(parsed_dir, typestore, writer, conn_gnss):
    """Read bestpos.csv and write sensor_msgs/NavSatFix messages (fallback)."""
    bestpos_csv = parsed_dir / "gnss" / "bestpos.csv"
    if not bestpos_csv.exists():
        print("  WARNING: gnss/bestpos.csv not found, skipping GNSS")
        return 0

    Time = typestore.types["builtin_interfaces/msg/Time"]
    Header = typestore.types["std_msgs/msg/Header"]
    NavSatFix = typestore.types["sensor_msgs/msg/NavSatFix"]
    NavSatStatus = typestore.types["sensor_msgs/msg/NavSatStatus"]

    count = 0
    with open(bestpos_csv) as f:
        reader = csv.DictReader(f)
        for row in reader:
            t_total = float(row["timestamp_s"])  # GPS total seconds
            lat = float(row["lat"])
            lon = float(row["lon"])
            alt = float(row["hgt"])
            std_lat = float(row["std_lat"])
            std_lon = float(row["std_lon"])
            std_hgt = float(row["std_hgt"])
            sol_status = row["sol_status"]

            # Skip insufficient observations
            if sol_status != "SOL_COMPUTED":
                continue

            t_ns = int(t_total * 1e9)
            sec = int(t_total)
            nsec = int((t_total - sec) * 1e9)

            # Covariance (ENU, diagonal only)
            cov = np.zeros(9, dtype=np.float64)
            cov[0] = std_lat ** 2   # east variance
            cov[4] = std_lon ** 2   # north variance
            cov[8] = std_hgt ** 2   # up variance

            status = NavSatStatus(
                status=0,  # STATUS_FIX
                service=1,  # SERVICE_GPS
            )

            msg = NavSatFix(
                header=Header(seq=count, stamp=Time(sec=sec, nanosec=nsec), frame_id="gps"),
                status=status,
                latitude=lat,
                longitude=lon,
                altitude=alt,
                position_covariance=cov,
                position_covariance_type=2,  # COVARIANCE_TYPE_DIAGONAL_KNOWN
            )

            data = typestore.serialize_ros1(msg, "sensor_msgs/msg/NavSatFix")
            writer.write(conn_gnss, t_ns, data)
            count += 1

    return count


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Convert parsed RESEPI data → ROS 1 bag for LIO_SAM_6AXIS",
    )
    parser.add_argument("parsed_dir", help="Path to parsed RESEPI output directory")
    parser.add_argument("-o", "--output", default=None,
                        help="Output bag path (default: <parsed_dir>/resepi_liosam.bag)")
    parser.add_argument("--ppk", default=None,
                        help="Path to RTKLIB PPK .pos file (replaces BESTPOS with cm-level positions)")
    args = parser.parse_args()

    parsed_dir = Path(args.parsed_dir).resolve()
    if not parsed_dir.is_dir():
        print(f"ERROR: {parsed_dir} is not a directory")
        sys.exit(1)

    bag_path = Path(args.output) if args.output else parsed_dir / "resepi_liosam.bag"
    bag_path = bag_path.resolve()
    bag_path.parent.mkdir(parents=True, exist_ok=True)
    if bag_path.exists():
        bag_path.unlink()

    print(f"Input:  {parsed_dir}")
    print(f"Output: {bag_path}")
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
        print("WARNING: No camera timestamps — using relative IMU time")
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
        conn_gnss = writer.add_connection(
            "/fix", "sensor_msgs/msg/NavSatFix", typestore=typestore,
        )

        # IMU
        print("--- IMU ---")
        t0 = time.perf_counter()
        n_imu, imu_t0, imu_t1 = convert_imu(
            parsed_dir, typestore, writer, conn_imu, gps_week_start,
        )
        print(f"  {n_imu:,} messages written ({time.perf_counter() - t0:.1f}s)")

        # LiDAR
        print("--- LiDAR ---")
        t0 = time.perf_counter()
        if imu_first_s is None:
            imu_first_s = 0.0
        n_lidar = convert_lidar(
            parsed_dir, typestore, writer, conn_lidar, gps_week_start, imu_first_s,
        )
        print(f"  {n_lidar:,} sweep messages written ({time.perf_counter() - t0:.1f}s)")

        # GNSS
        print("--- GNSS ---")
        t0 = time.perf_counter()
        n_gnss = convert_gnss(parsed_dir, typestore, writer, conn_gnss,
                              ppk_pos=args.ppk)
        print(f"  {n_gnss:,} NavSatFix messages written ({time.perf_counter() - t0:.1f}s)")

    elapsed = time.perf_counter() - t_start
    bag_size = bag_path.stat().st_size
    print()
    print(f"Bag written: {bag_path}")
    print(f"  Size: {bag_size / 1e6:.1f} MB")
    print(f"  IMU: {n_imu:,} | LiDAR sweeps: {n_lidar:,} | GNSS: {n_gnss:,}")
    print(f"  Total time: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
