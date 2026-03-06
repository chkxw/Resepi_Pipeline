#!/usr/bin/env python3
"""
Parser for RESEPI interleaved .data files → standard intermediate formats.

Extracts IMU, GNSS, LiDAR, and camera streams from raw .data files into
inspectable, tool-compatible outputs.

Usage:
    python parse_data.py <data_file_or_dir> [-o output_dir]

Examples:
    python parse_data.py mocap-RESEPI-.../data/ -o parsed/
    python parse_data.py mocap-RESEPI-.../ -o parsed/          # auto-finds data/
    python parse_data.py some-file-001.data -o parsed/
"""

import argparse
import csv
import hashlib
import json
import shutil
import struct
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DATA_HEADER_SIZE = 1024
RECORD_HEADER_SIZE = 8  # 4 bytes type + 4 bytes payload_size

# Record types
RT_IMU = 1
RT_GNSS = 2
RT_LIDAR = 4
RT_CAM_FILENAME = 5
RT_CAM_JPEG = 6
RT_CAM_META = 8

# Sub-header magics
IMU_MAGIC = b"$IMURAW\x00"
LIDAR_MAGIC = b"$HSAI"

IMU_HEADER_SIZE = 512
LIDAR_HEADER_SIZE = 1536

IMU_HEADER_FMT = "=8sbdiidddiid32si32s12s?iii354s"
IMU_RECORD_SIZE = 32  # float64 time + 6 x int32

# NovAtel sync bytes
NOVATEL_SYNC = b"\xAA\x44\x12"

# Metadata file patterns to copy from project folder
PROJECT_META_GLOBS = ["*.pcmp", "*.pcpp", "log.txt", "service.log", "ppk.cmd"]


# ---------------------------------------------------------------------------
# Data file header
# ---------------------------------------------------------------------------

@dataclass
class DataFileHeader:
    """Parsed 1024-byte .data file header."""
    header_size: int
    device_name: str
    firmware_version: str
    gnss_receiver_id: str
    lidar_model: str
    range_filter_label: str
    range_min: float
    range_max: float


def parse_data_header(data: bytes, offset: int = 0) -> DataFileHeader:
    """Parse the 1024-byte .data file header."""
    h = data[offset:offset + DATA_HEADER_SIZE]
    if len(h) < DATA_HEADER_SIZE:
        raise ValueError(f"Not enough data for header: {len(h)} bytes")

    header_size = struct.unpack_from("<I", h, 0x004)[0]
    device_name = h[0x008:0x018].split(b"\x00")[0].decode("ascii", errors="replace")
    firmware = h[0x018:0x028].split(b"\x00")[0].decode("ascii", errors="replace")
    gnss_id = h[0x028:0x068].split(b"\x00")[0].decode("ascii", errors="replace")
    lidar_model = h[0x068:0x0A8].split(b"\x00")[0].decode("ascii", errors="replace")
    range_label = h[0x208:0x218].split(b"\x00")[0].decode("ascii", errors="replace")
    range_min = struct.unpack_from("<d", h, 0x218)[0]
    range_max = struct.unpack_from("<d", h, 0x220)[0]

    return DataFileHeader(
        header_size=header_size,
        device_name=device_name,
        firmware_version=firmware,
        gnss_receiver_id=gnss_id,
        lidar_model=lidar_model,
        range_filter_label=range_label,
        range_min=range_min,
        range_max=range_max,
    )


# ---------------------------------------------------------------------------
# Record iterator
# ---------------------------------------------------------------------------

def iter_records(data: memoryview, offset: int):
    """
    Yield (record_type, payload_bytes) from the data stream.

    Handles the 8-byte zero preamble after the file header.
    """
    length = len(data)
    while offset + RECORD_HEADER_SIZE <= length:
        rec_type = int.from_bytes(data[offset:offset + 4], "little")
        payload_size = int.from_bytes(data[offset + 4:offset + 8], "little")

        # Skip zero padding / preamble
        if rec_type == 0 and payload_size == 0:
            offset += RECORD_HEADER_SIZE
            continue

        payload_end = offset + RECORD_HEADER_SIZE + payload_size
        if payload_end > length:
            # Record spans into next file — return partial info
            # We yield what we can; the caller handles multi-file stitching
            break

        payload = bytes(data[offset + RECORD_HEADER_SIZE:payload_end])
        yield rec_type, payload
        offset = payload_end


# ---------------------------------------------------------------------------
# Multi-file loader
# ---------------------------------------------------------------------------

def load_data_files(paths: list[Path]) -> tuple[Optional[DataFileHeader], list[tuple[int, bytes]]]:
    """
    Load and concatenate .data files. First file has the 1024B header;
    subsequent files are raw continuation.

    Returns (header, list_of_records).
    """
    header = None
    all_records = []

    # Buffer for split records across file boundaries
    leftover = b""

    for i, path in enumerate(paths):
        raw = path.read_bytes()

        if leftover:
            raw = leftover + raw
            leftover = b""

        mv = memoryview(raw)
        offset = 0

        # First file: parse header
        if i == 0:
            header = parse_data_header(raw, 0)
            offset = DATA_HEADER_SIZE

        # Iterate records
        length = len(mv)
        while offset + RECORD_HEADER_SIZE <= length:
            rec_type = int.from_bytes(mv[offset:offset + 4], "little")
            payload_size = int.from_bytes(mv[offset + 4:offset + 8], "little")

            # Skip zero padding
            if rec_type == 0 and payload_size == 0:
                offset += RECORD_HEADER_SIZE
                continue

            payload_end = offset + RECORD_HEADER_SIZE + payload_size
            if payload_end > length:
                # Record spans file boundary — save leftover
                leftover = bytes(mv[offset:])
                break

            payload = bytes(mv[offset + RECORD_HEADER_SIZE:payload_end])
            all_records.append((rec_type, payload))
            offset = payload_end

    # Handle any trailing leftover from the last file
    if leftover:
        mv = memoryview(leftover)
        offset = 0
        length = len(mv)
        while offset + RECORD_HEADER_SIZE <= length:
            rec_type = int.from_bytes(mv[offset:offset + 4], "little")
            payload_size = int.from_bytes(mv[offset + 4:offset + 8], "little")
            if rec_type == 0 and payload_size == 0:
                offset += RECORD_HEADER_SIZE
                continue
            payload_end = offset + RECORD_HEADER_SIZE + payload_size
            if payload_end > length:
                print(f"  WARNING: {len(leftover)} bytes of trailing data could not be parsed")
                break
            payload = bytes(mv[offset + RECORD_HEADER_SIZE:payload_end])
            all_records.append((rec_type, payload))
            offset = payload_end

    return header, all_records


# ---------------------------------------------------------------------------
# IMU extraction
# ---------------------------------------------------------------------------

@dataclass
class IMRHeader:
    """Parsed 512-byte $IMURAW header."""
    magic: bytes
    byte_order: int
    version: float
    delta_theta: int
    delta_velocity: int
    data_rate_hz: float
    gyro_scale: float
    accel_scale: float
    utc_or_gps: int
    rcv_or_corr: int
    time_tag_bias_ms: float
    imu_name: str
    program_name: str
    lever_arm_valid: bool
    lever_arm_mm: tuple[int, int, int]


def parse_imr_header(payload: bytes) -> IMRHeader:
    """Parse a 512-byte $IMURAW header payload."""
    h = struct.unpack_from(IMU_HEADER_FMT, payload)
    return IMRHeader(
        magic=h[0],
        byte_order=h[1],
        version=h[2],
        delta_theta=h[3],
        delta_velocity=h[4],
        data_rate_hz=h[5],
        gyro_scale=h[6],
        accel_scale=h[7],
        utc_or_gps=h[8],
        rcv_or_corr=h[9],
        time_tag_bias_ms=h[10],
        imu_name=h[11].split(b"\x00")[0].decode("ascii", errors="replace"),
        program_name=h[13].split(b"\x00")[0].decode("ascii", errors="replace"),
        lever_arm_valid=h[15],
        lever_arm_mm=(h[16], h[17], h[18]),
    )


def imr_header_to_dict(hdr: IMRHeader) -> dict:
    """Convert IMRHeader to JSON-serializable dict."""
    return {
        "magic": hdr.magic.rstrip(b"\x00").decode("ascii"),
        "byte_order": hdr.byte_order,
        "version": hdr.version,
        "delta_theta": hdr.delta_theta,
        "delta_velocity": hdr.delta_velocity,
        "data_rate_hz": hdr.data_rate_hz,
        "gyro_scale": hdr.gyro_scale,
        "accel_scale": hdr.accel_scale,
        "utc_or_gps": hdr.utc_or_gps,
        "rcv_or_corr": hdr.rcv_or_corr,
        "time_tag_bias_ms": hdr.time_tag_bias_ms,
        "imu_name": hdr.imu_name,
        "program_name": hdr.program_name,
        "lever_arm_valid": hdr.lever_arm_valid,
        "lever_arm_mm": list(hdr.lever_arm_mm),
        "gyro_unit": "delta-theta (rad/sample)" if hdr.delta_theta else "angular rate (deg/s)",
        "accel_unit": "delta-velocity (m/s/sample)" if hdr.delta_velocity else "acceleration (m/s²)",
    }


def extract_imu(records: list[tuple[int, bytes]], out_dir: Path):
    """Extract IMU data: header.json + imu.csv."""
    imu_dir = out_dir / "imu"
    imu_dir.mkdir(parents=True, exist_ok=True)

    imu_payloads = [p for t, p in records if t == RT_IMU]
    if not imu_payloads:
        print("  No IMU records found")
        return 0

    # First record is the 512B header
    hdr_payload = imu_payloads[0]
    if not hdr_payload[:8] == IMU_MAGIC:
        print(f"  WARNING: First IMU record doesn't start with $IMURAW magic")
        # Try to parse anyway
    imr_hdr = parse_imr_header(hdr_payload)

    # Write header.json
    with open(imu_dir / "header.json", "w") as f:
        json.dump(imr_header_to_dict(imr_hdr), f, indent=2)

    # Parse data records (32 bytes each)
    data_payloads = imu_payloads[1:]  # skip header record
    n_samples = len(data_payloads)

    if n_samples == 0:
        print("  IMU header found but no data samples")
        return 0

    # Use numpy for fast parsing
    raw = b"".join(data_payloads)
    dtype = np.dtype([
        ("t", "<f8"),
        ("gx", "<i4"), ("gy", "<i4"), ("gz", "<i4"),
        ("ax", "<i4"), ("ay", "<i4"), ("az", "<i4"),
    ])
    recs = np.frombuffer(raw, dtype=dtype)

    gs = imr_hdr.gyro_scale
    as_ = imr_hdr.accel_scale

    # Write CSV
    csv_path = imu_dir / "imu.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "timestamp_s",
            "gx_raw", "gy_raw", "gz_raw",
            "ax_raw", "ay_raw", "az_raw",
            "gx_dps", "gy_dps", "gz_dps",
            "ax_mss", "ay_mss", "az_mss",
        ])
        for r in recs:
            t = float(r["t"])
            gx, gy, gz = int(r["gx"]), int(r["gy"]), int(r["gz"])
            ax, ay, az = int(r["ax"]), int(r["ay"]), int(r["az"])
            w.writerow([
                f"{t:.6f}",
                gx, gy, gz,
                ax, ay, az,
                f"{gx * gs:.10f}", f"{gy * gs:.10f}", f"{gz * gs:.10f}",
                f"{ax * as_:.10f}", f"{ay * as_:.10f}", f"{az * as_:.10f}",
            ])

    print(f"  IMU: {n_samples:,} samples, header → imu/header.json, data → imu/imu.csv")
    return n_samples


# ---------------------------------------------------------------------------
# GNSS extraction
# ---------------------------------------------------------------------------

# NovAtel message names (common ones)
NOVATEL_MSG_NAMES = {
    1: "LOGLIST", 8: "ALMANAC", 41: "RAWEPHEM", 42: "BESTPOS",
    43: "RANGE", 44: "PSRPOS", 47: "SATVIS", 99: "BESTVEL",
    140: "RANGECMP", 218: "RAWGPSSUBFRAME", 241: "TRACKSTAT",
    263: "PASSCOM", 287: "RXSTATUS", 422: "GLOEPHEMERIS",
    616: "BDSRAWNAVSUBFRAME", 723: "BESTXYZ", 812: "GLONASS",
    1066: "RANGECMP2", 1127: "RAWSBASFRAME", 1330: "GALEPHEMERIS",
    1347: "GALFNAVRAWPAGE", 1413: "BDSEPHEMERIS", 1696: "RANGECMP4",
}

# BESTPOS solution status
BESTPOS_SOL_STATUS = {
    0: "SOL_COMPUTED", 1: "INSUFFICIENT_OBS", 2: "NO_CONVERGENCE",
    3: "SINGULARITY", 4: "COV_TRACE", 5: "TEST_DIST",
    6: "COLD_START", 7: "V_H_LIMIT", 8: "VARIANCE", 9: "RESIDUALS",
    13: "INTEGRITY_WARNING", 18: "PENDING", 19: "INVALID_FIX",
    20: "UNAUTHORIZED", 22: "INVALID_RATE",
}

# BESTPOS position type
BESTPOS_POS_TYPE = {
    0: "NONE", 1: "FIXEDPOS", 2: "FIXEDHEIGHT", 8: "DOPPLER_VELOCITY",
    16: "SINGLE", 17: "PSRDIFF", 18: "WAAS", 19: "PROPAGATED",
    32: "L1_FLOAT", 33: "IONOFREE_FLOAT", 34: "NARROW_FLOAT",
    48: "L1_INT", 49: "WIDE_INT", 50: "NARROW_INT",
    51: "RTK_DIRECT_INS", 52: "INS_SBAS", 53: "INS_PSRSP",
    54: "INS_PSRDIFF", 55: "INS_RTKFLOAT", 56: "INS_RTKFIXED",
    68: "PPP_CONVERGING", 69: "PPP", 70: "OPERATIONAL",
    71: "WARNING", 72: "OUT_OF_BOUNDS", 73: "INS_PPP_CONVERGING",
    74: "INS_PPP",
}


def decode_novatel_header(payload: bytes, offset: int = 0) -> Optional[dict]:
    """
    Decode a NovAtel OEM7 binary message header.
    Returns dict with header fields or None if not a valid NovAtel message.
    """
    if len(payload) < offset + 28:
        return None
    if payload[offset:offset + 3] != NOVATEL_SYNC:
        return None

    hdr_len = payload[offset + 3]
    msg_id = struct.unpack_from("<H", payload, offset + 4)[0]
    msg_type = payload[offset + 6]
    port_addr = payload[offset + 7]
    msg_len = struct.unpack_from("<H", payload, offset + 8)[0]
    sequence = struct.unpack_from("<H", payload, offset + 10)[0]
    idle_time = payload[offset + 12]
    time_status = payload[offset + 13]
    week = struct.unpack_from("<H", payload, offset + 14)[0]
    ms = struct.unpack_from("<I", payload, offset + 16)[0]
    receiver_status = struct.unpack_from("<I", payload, offset + 20)[0]
    receiver_sw_version = struct.unpack_from("<H", payload, offset + 26)[0]

    timestamp_s = week * 604800.0 + ms / 1000.0

    return {
        "hdr_len": hdr_len,
        "msg_id": msg_id,
        "msg_type": msg_type,
        "msg_len": msg_len,
        "sequence": sequence,
        "time_status": time_status,
        "week": week,
        "ms": ms,
        "timestamp_s": timestamp_s,
        "msg_name": NOVATEL_MSG_NAMES.get(msg_id, f"MSG_{msg_id}"),
    }


def decode_bestpos(payload: bytes, hdr_len: int) -> Optional[dict]:
    """Decode BESTPOS (msg_id=42) body."""
    body_offset = hdr_len
    if len(payload) < body_offset + 72:
        return None

    sol_status = struct.unpack_from("<I", payload, body_offset)[0]
    pos_type = struct.unpack_from("<I", payload, body_offset + 4)[0]
    lat = struct.unpack_from("<d", payload, body_offset + 8)[0]
    lon = struct.unpack_from("<d", payload, body_offset + 16)[0]
    hgt = struct.unpack_from("<d", payload, body_offset + 24)[0]
    undulation = struct.unpack_from("<f", payload, body_offset + 32)[0]
    datum_id = struct.unpack_from("<I", payload, body_offset + 36)[0]
    std_lat = struct.unpack_from("<f", payload, body_offset + 40)[0]
    std_lon = struct.unpack_from("<f", payload, body_offset + 44)[0]
    std_hgt = struct.unpack_from("<f", payload, body_offset + 48)[0]
    # base station ID at +52 (4 bytes)
    diff_age = struct.unpack_from("<f", payload, body_offset + 56)[0]
    sol_age = struct.unpack_from("<f", payload, body_offset + 60)[0]
    num_svs = payload[body_offset + 64]
    num_soln = payload[body_offset + 65]
    num_gg_l1 = payload[body_offset + 66]

    return {
        "sol_status": BESTPOS_SOL_STATUS.get(sol_status, str(sol_status)),
        "pos_type": BESTPOS_POS_TYPE.get(pos_type, str(pos_type)),
        "lat": lat,
        "lon": lon,
        "hgt": hgt,
        "undulation": undulation,
        "std_lat": std_lat,
        "std_lon": std_lon,
        "std_hgt": std_hgt,
        "diff_age": diff_age,
        "sol_age": sol_age,
        "num_svs": num_svs,
        "num_soln": num_soln,
    }


def extract_gnss(records: list[tuple[int, bytes]], out_dir: Path):
    """Extract GNSS data: raw.gps + messages.csv + bestpos.csv."""
    gnss_dir = out_dir / "gnss"
    gnss_dir.mkdir(parents=True, exist_ok=True)

    gnss_payloads = [p for t, p in records if t == RT_GNSS]
    if not gnss_payloads:
        print("  No GNSS records found")
        return 0

    # Write raw.gps — byte-exact concatenation
    raw_gps_path = gnss_dir / "raw.gps"
    with open(raw_gps_path, "wb") as f:
        for p in gnss_payloads:
            f.write(p)

    # Decode headers for messages.csv and bestpos.csv
    msg_rows = []
    bestpos_rows = []

    for p in gnss_payloads:
        hdr = decode_novatel_header(p)
        if hdr is None:
            continue

        msg_rows.append({
            "msg_id": hdr["msg_id"],
            "timestamp_s": hdr["timestamp_s"],
            "msg_name": hdr["msg_name"],
            "body_size": hdr["msg_len"],
        })

        # Decode BESTPOS
        if hdr["msg_id"] == 42:
            bp = decode_bestpos(p, hdr["hdr_len"])
            if bp:
                bestpos_rows.append({"timestamp_s": hdr["timestamp_s"], **bp})

    # Write messages.csv
    with open(gnss_dir / "messages.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["msg_id", "timestamp_s", "msg_name", "body_size"])
        for m in msg_rows:
            w.writerow([m["msg_id"], f"{m['timestamp_s']:.3f}", m["msg_name"], m["body_size"]])

    # Write bestpos.csv
    with open(gnss_dir / "bestpos.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "timestamp_s", "sol_status", "pos_type",
            "lat", "lon", "hgt",
            "std_lat", "std_lon", "std_hgt",
            "num_svs", "num_soln",
        ])
        for bp in bestpos_rows:
            w.writerow([
                f"{bp['timestamp_s']:.3f}",
                bp["sol_status"], bp["pos_type"],
                f"{bp['lat']:.10f}", f"{bp['lon']:.10f}", f"{bp['hgt']:.4f}",
                f"{bp['std_lat']:.4f}", f"{bp['std_lon']:.4f}", f"{bp['std_hgt']:.4f}",
                bp["num_svs"], bp["num_soln"],
            ])

    n_total = len(gnss_payloads)
    n_decoded = len(msg_rows)
    n_bestpos = len(bestpos_rows)
    print(f"  GNSS: {n_total:,} records → gnss/raw.gps ({raw_gps_path.stat().st_size:,} bytes)")
    print(f"         {n_decoded:,} decoded messages → gnss/messages.csv")
    print(f"         {n_bestpos:,} BESTPOS → gnss/bestpos.csv")
    return n_total


# ---------------------------------------------------------------------------
# LiDAR extraction
# ---------------------------------------------------------------------------

def parse_lidar_header_json(hdr_bytes: bytes) -> dict:
    """Decode a 1536-byte $HSAI LiDAR header into a JSON-serializable dict."""
    h = hdr_bytes

    config_field = struct.unpack_from("<H", h, 0x006)[0]
    boresight_quat = struct.unpack_from("<4d", h, 0x008)
    lever_arm = struct.unpack_from("<3d", h, 0x028)
    mount_yaw, mount_pitch, mount_roll = struct.unpack_from("<3f", h, 0x040)
    timing_coeff = struct.unpack_from("<f", h, 0x04C)[0]
    timing_fine = struct.unpack_from("<f", h, 0x050)[0]
    serial_bytes = h[0x054:0x057]
    serial_int = int.from_bytes(serial_bytes, "little")
    serial_hex = serial_bytes.hex().upper()
    n_channels = h[0x059]
    n_firings = h[0x05A]

    az_corr = [struct.unpack_from("<f", h, 0x200 + i * 4)[0] for i in range(32)]
    vert_angles = [struct.unpack_from("<f", h, 0x400 + i * 4)[0] for i in range(32)]
    az_corr2 = [struct.unpack_from("<f", h, 0x480 + i * 4)[0] for i in range(32)]

    return {
        "magic": h[:5].decode("ascii", errors="replace"),
        "config_field": config_field,
        "boresight_quaternion": {"qx": boresight_quat[0], "qy": boresight_quat[1],
                                 "qz": boresight_quat[2], "qw": boresight_quat[3]},
        "lever_arm_m": {"x": lever_arm[0], "y": lever_arm[1], "z": lever_arm[2]},
        "mount_angles_deg": {"yaw": float(mount_yaw), "pitch": float(mount_pitch),
                             "roll": float(mount_roll)},
        "timing_coeff": float(timing_coeff),
        "timing_fine": float(timing_fine),
        "serial_hex": serial_hex,
        "serial_int": serial_int,
        "n_channels": n_channels,
        "n_firings": n_firings,
        "azimuth_corrections_deg": [float(v) for v in az_corr],
        "vertical_angles_deg": [float(v) for v in vert_angles],
        "azimuth_corrections2_deg": [float(v) for v in az_corr2],
    }


def extract_lidar(records: list[tuple[int, bytes]], out_dir: Path):
    """Extract LiDAR data: header.bin, header.json, packets.bin, packets_summary.csv."""
    lidar_dir = out_dir / "lidar"
    lidar_dir.mkdir(parents=True, exist_ok=True)

    lidar_payloads = [p for t, p in records if t == RT_LIDAR]
    if not lidar_payloads:
        print("  No LiDAR records found")
        return 0

    # First record is the 1536B $HSAI header
    hdr_payload = lidar_payloads[0]
    if not hdr_payload[:5] == LIDAR_MAGIC:
        print(f"  WARNING: First LiDAR record doesn't start with $HSAI magic")

    # Write header.bin
    with open(lidar_dir / "header.bin", "wb") as f:
        f.write(hdr_payload)

    # Write header.json
    hdr_dict = parse_lidar_header_json(hdr_payload)
    with open(lidar_dir / "header.json", "w") as f:
        json.dump(hdr_dict, f, indent=2)

    # Write packets.bin and summary
    pkt_payloads = lidar_payloads[1:]
    n_packets = len(pkt_payloads)

    # Concatenate into one buffer for fast I/O and numpy parsing
    pkt_buf = b"".join(pkt_payloads)
    with open(lidar_dir / "packets.bin", "wb") as f:
        f.write(pkt_buf)

    # Decode packet summary using numpy structured array (fast, no Python loops)
    PACKET_DTYPE = np.dtype([
        ("timestamp", "<u4"),          # 4 bytes
        ("_pad1",     "u1", (4,)),     # 4 bytes
        ("azimuths",  "<u2", (8,)),    # 16 bytes
        ("_pad2",     "u1", (16,)),    # 16 bytes (total header: 40)
        ("point_data","u1", (768,)),   # 768 bytes (8 blocks x 32 ch x 3 B)
    ])

    if len(pkt_buf) >= PACKET_DTYPE.itemsize:
        pkts = np.frombuffer(pkt_buf, dtype=PACKET_DTYPE)

        timestamps_s = pkts["timestamp"].astype(np.float64) / 1e6
        az_start = pkts["azimuths"][:, 0].astype(np.float32) / 100.0
        az_end = pkts["azimuths"][:, -1].astype(np.float32) / 100.0

        # Count valid points: reshape point_data to (N, 256, 3), extract uint16 distance
        pd = pkts["point_data"].reshape(len(pkts), 256, 3)
        distances = pd[:, :, 0].astype(np.uint16) | (pd[:, :, 1].astype(np.uint16) << 8)
        valid_counts = np.count_nonzero(distances, axis=1)

        csv_path = lidar_dir / "packets_summary.csv"
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["pkt_index", "timestamp_s", "azimuth_start_deg", "azimuth_end_deg", "valid_points"])
            for i in range(len(pkts)):
                w.writerow([i, f"{timestamps_s[i]:.6f}", f"{az_start[i]:.2f}",
                            f"{az_end[i]:.2f}", int(valid_counts[i])])

    hdr_size = len(hdr_payload)
    pkts_size = sum(len(p) for p in pkt_payloads)
    print(f"  LiDAR: header ({hdr_size:,}B) → lidar/header.bin + header.json")
    print(f"         {n_packets:,} packets ({pkts_size:,}B) → lidar/packets.bin + packets_summary.csv")
    return n_packets


# ---------------------------------------------------------------------------
# Camera extraction
# ---------------------------------------------------------------------------

def parse_camera_metadata(payload: bytes) -> dict:
    """Parse type-8 camera metadata record into a dict."""
    # The metadata record is 880 bytes of mixed text/binary.
    # Extract readable fields.
    result = {}

    # Try to find null-terminated strings within the payload
    try:
        text = payload.decode("ascii", errors="replace")
    except Exception:
        text = ""

    # Extract key fields by scanning for patterns
    # The record structure varies, so we do best-effort text extraction
    # and also preserve the raw hex for inspection
    parts = payload.split(b"\x00")
    strings = [p.decode("ascii", errors="replace").strip() for p in parts if len(p) > 1]
    result["extracted_strings"] = [s for s in strings if s and any(c.isalpha() for c in s)]
    result["payload_size"] = len(payload)
    result["payload_hex_preview"] = payload[:64].hex()

    return result


def extract_camera(records: list[tuple[int, bytes]], out_dir: Path):
    """Extract camera data: metadata.json, index.csv, images/."""
    cam_dir = out_dir / "camera"
    img_dir = cam_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    # Type 8: camera metadata
    meta_payloads = [p for t, p in records if t == RT_CAM_META]
    if meta_payloads:
        meta = parse_camera_metadata(meta_payloads[0])
        with open(cam_dir / "metadata.json", "w") as f:
            json.dump(meta, f, indent=2)

    # Build image list from type-5 (filename) and type-6 (JPEG chunks)
    images = []  # list of (filename, [jpeg_chunks])
    current_filename = None
    current_chunks = []

    for rec_type, payload in records:
        if rec_type == RT_CAM_FILENAME:
            # Save previous image if any
            if current_filename and current_chunks:
                images.append((current_filename, current_chunks))
            current_filename = payload.rstrip(b"\x00").decode("ascii", errors="replace").strip()
            current_chunks = []
        elif rec_type == RT_CAM_JPEG:
            current_chunks.append(payload)

    # Don't forget the last image
    if current_filename and current_chunks:
        images.append((current_filename, current_chunks))

    if not images and not meta_payloads:
        print("  No camera records found")
        return 0

    # Write images and build index
    index_rows = []
    for orig_filename, chunks in images:
        jpeg_data = b"".join(chunks)

        # Parse timestamps from filename: {camera_id}_{shutter_start_us}_{shutter_end_us}.jpg
        parts = orig_filename.replace(".jpg", "").split("_")
        shutter_start_us = 0
        shutter_end_us = 0
        timestamp_s = 0.0

        if len(parts) >= 3:
            try:
                shutter_start_us = int(parts[-2])
                shutter_end_us = int(parts[-1])
                timestamp_s = shutter_start_us / 1e6
            except ValueError:
                pass

        # Write with timestamp-based filename
        if timestamp_s > 0:
            out_name = f"{timestamp_s:.6f}.jpg"
        else:
            out_name = orig_filename

        out_path = img_dir / out_name
        with open(out_path, "wb") as f:
            f.write(jpeg_data)

        index_rows.append({
            "filename": out_name,
            "original_filename": orig_filename,
            "shutter_start_us": shutter_start_us,
            "shutter_end_us": shutter_end_us,
            "timestamp_s": timestamp_s,
            "size_bytes": len(jpeg_data),
        })

    # Write index.csv
    with open(cam_dir / "index.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "original_filename", "shutter_start_us", "shutter_end_us", "timestamp_s", "size_bytes"])
        for row in index_rows:
            w.writerow([
                row["filename"], row["original_filename"],
                row["shutter_start_us"], row["shutter_end_us"],
                f"{row['timestamp_s']:.6f}", row["size_bytes"],
            ])

    n_meta = len(meta_payloads)
    n_images = len(images)
    n_chunks = sum(1 for t, _ in records if t == RT_CAM_JPEG)
    print(f"  Camera: {n_meta} metadata record(s) → camera/metadata.json")
    print(f"          {n_images} images ({n_chunks} JPEG chunks) → camera/images/")
    return n_images


# ---------------------------------------------------------------------------
# Info summary
# ---------------------------------------------------------------------------

def write_info(
    header: Optional[DataFileHeader],
    records: list[tuple[int, bytes]],
    data_files: list[Path],
    out_dir: Path,
    counts: dict,
):
    """Write info.json with device info, record counts, and checksums."""
    # Count records by type
    type_counts = {}
    for t, _ in records:
        type_counts[t] = type_counts.get(t, 0) + 1

    type_names = {
        RT_IMU: "imu", RT_GNSS: "gnss", RT_LIDAR: "lidar",
        RT_CAM_FILENAME: "camera_filename", RT_CAM_JPEG: "camera_jpeg",
        RT_CAM_META: "camera_metadata",
    }

    info = {
        "data_files": [str(p.name) for p in data_files],
        "total_records": len(records),
        "record_counts": {type_names.get(k, f"type_{k}"): v for k, v in sorted(type_counts.items())},
        "extraction_counts": counts,
    }

    if header:
        info["device"] = {
            "name": header.device_name,
            "firmware": header.firmware_version,
            "gnss_receiver": header.gnss_receiver_id,
            "lidar_model": header.lidar_model,
            "range_filter": {
                "label": header.range_filter_label,
                "min": header.range_min,
                "max": header.range_max,
            },
        }

    # Output file checksums
    checksums = {}
    key_files = [
        "imu/imu.csv", "gnss/raw.gps",
        "lidar/header.bin", "lidar/packets.bin",
    ]
    for rel in key_files:
        p = out_dir / rel
        if p.exists():
            md5 = hashlib.md5(p.read_bytes()).hexdigest()
            checksums[rel] = {"md5": md5, "size": p.stat().st_size}
    info["output_checksums"] = checksums

    with open(out_dir / "info.json", "w") as f:
        json.dump(info, f, indent=2)


# ---------------------------------------------------------------------------
# Project metadata copying
# ---------------------------------------------------------------------------

def copy_project_metadata(project_dir: Path, out_dir: Path):
    """Copy .pcmp, .pcpp, log.txt, service.log, ppk.cmd to output/project/."""
    meta_dir = out_dir / "project"
    copied = []

    for pattern in PROJECT_META_GLOBS:
        for src in sorted(project_dir.glob(pattern)):
            if src.is_file():
                meta_dir.mkdir(parents=True, exist_ok=True)
                dst = meta_dir / src.name
                shutil.copy2(src, dst)
                copied.append(src.name)

    if copied:
        print(f"  Project metadata: {len(copied)} files → project/ ({', '.join(copied)})")


# ---------------------------------------------------------------------------
# File discovery
# ---------------------------------------------------------------------------

def discover_data_files(input_path: Path) -> tuple[list[Path], Optional[Path]]:
    """
    Given a file or directory, return (sorted .data files, project_dir_or_None).

    Handles:
    - Single .data file → [file], None
    - data/ directory → sorted .data files, parent as project dir
    - mocap folder → data/ subfolder's .data files, mocap folder as project dir
    """
    if input_path.is_file():
        # Single .data file — look for siblings
        parent = input_path.parent
        data_files = sorted(parent.glob("*.data"))
        if not data_files:
            data_files = [input_path]
        # Check if parent is a data/ dir inside a project
        project_dir = parent.parent if parent.name == "data" else None
        return data_files, project_dir

    if input_path.is_dir():
        # Check if this IS the data/ directory
        data_files = sorted(input_path.glob("*.data"))
        if data_files:
            project_dir = input_path.parent if input_path.name == "data" else None
            return data_files, project_dir

        # Check for data/ subdirectory (mocap folder)
        data_subdir = input_path / "data"
        if data_subdir.is_dir():
            data_files = sorted(data_subdir.glob("*.data"))
            if data_files:
                return data_files, input_path

        raise FileNotFoundError(f"No .data files found in {input_path}")

    raise FileNotFoundError(f"Path does not exist: {input_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Parse RESEPI .data files → standard intermediate formats",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python parse_data.py mocap-RESEPI-.../data/ -o parsed/
  python parse_data.py mocap-RESEPI-.../ -o parsed/
  python parse_data.py RESEPI-...-001.data -o parsed/
        """,
    )
    parser.add_argument("input", help="Path to .data file, data/ directory, or mocap project folder")
    parser.add_argument("-o", "--output", default=None,
                        help="Output directory (default: <input>_parsed/)")
    args = parser.parse_args()

    input_path = Path(args.input).resolve()

    # Discover files
    print(f"Input: {input_path}")
    data_files, project_dir = discover_data_files(input_path)
    print(f"Found {len(data_files)} .data file(s):")
    for f in data_files:
        print(f"  {f.name} ({f.stat().st_size:,} bytes)")
    print()

    # Output directory
    if args.output:
        out_dir = Path(args.output).resolve()
    else:
        out_dir = input_path.parent / (input_path.stem + "_parsed")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output: {out_dir}")
    print()

    # Load all data files
    t0 = time.perf_counter()
    print("Loading .data files...")
    header, records = load_data_files(data_files)
    elapsed_load = time.perf_counter() - t0
    print(f"  Loaded {len(records):,} records in {elapsed_load:.2f}s")

    if header:
        print(f"  Device: {header.device_name}")
        print(f"  Firmware: {header.firmware_version}")
        print(f"  GNSS: {header.gnss_receiver_id}")
        print(f"  LiDAR: {header.lidar_model}")
        print(f"  Range: {header.range_min:.1f} - {header.range_max:.1f} m")
    print()

    # Extract each stream
    counts = {}

    print("--- IMU ---")
    t1 = time.perf_counter()
    counts["imu_samples"] = extract_imu(records, out_dir)
    print(f"  ({time.perf_counter() - t1:.2f}s)")
    print()

    print("--- GNSS ---")
    t1 = time.perf_counter()
    counts["gnss_records"] = extract_gnss(records, out_dir)
    print(f"  ({time.perf_counter() - t1:.2f}s)")
    print()

    print("--- LiDAR ---")
    t1 = time.perf_counter()
    counts["lidar_packets"] = extract_lidar(records, out_dir)
    print(f"  ({time.perf_counter() - t1:.2f}s)")
    print()

    print("--- Camera ---")
    t1 = time.perf_counter()
    counts["camera_images"] = extract_camera(records, out_dir)
    print(f"  ({time.perf_counter() - t1:.2f}s)")
    print()

    # Copy project metadata if available
    if project_dir:
        print("--- Project Metadata ---")
        copy_project_metadata(project_dir, out_dir)
        print()

    # Write info.json
    print("--- Info ---")
    write_info(header, records, data_files, out_dir, counts)
    print(f"  Written → info.json")

    total_elapsed = time.perf_counter() - t0
    print(f"\nDone in {total_elapsed:.2f}s. Output: {out_dir}")


if __name__ == "__main__":
    main()
