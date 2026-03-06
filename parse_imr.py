#!/usr/bin/env python3
"""
Parser for NovAtel Waypoint IMR ($IMURAW) files.

Single np.fromfile call for all records — no loops.

Usage:
    python parse_imr.py <path_to_imu.imr> [-o output.npy]

As library:
    from parse_imr import parse_imr
    imu = parse_imr("imu.imr")
    imu.time        # (N,) float64 — seconds
    imu.gyro        # (N,3) float64 — deg/s
    imu.accel       # (N,3) float64 — m/s²
    imu.gyro_raw    # (N,3) int32   — raw counts
    imu.accel_raw   # (N,3) int32   — raw counts
"""

import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAGIC = b"$IMURAW\x00"
HEADER_SIZE = 512
HEADER_FMT = "=8sbdiidddiid32si32s12s?iii354s"
RECORD_DTYPE = np.dtype([
    ("t",  "<f8"),
    ("gx", "<i4"), ("gy", "<i4"), ("gz", "<i4"),
    ("ax", "<i4"), ("ay", "<i4"), ("az", "<i4"),
])
assert RECORD_DTYPE.itemsize == 32


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class IMRHeader:
    """Parsed 512-byte IMR header."""
    magic: bytes
    byte_order: int             # 0=LE, 1=BE
    version: float
    delta_theta: int            # 0=angular rates, 1=delta-theta increments
    delta_velocity: int         # 0=accelerations, 1=delta-velocity increments
    data_rate_hz: float
    gyro_scale: float           # raw int32 → physical units
    accel_scale: float
    utc_or_gps: int             # 0=unknown, 1=UTC, 2=GPS
    rcv_or_corr: int            # 0=unknown, 1=receiver, 2=corrected
    time_tag_bias_ms: float     # milliseconds
    imu_name: str
    program_name: str
    lever_arm_valid: bool
    lever_arm_mm: tuple[int, int, int]  # x, y, z in mm


@dataclass
class IMRData:
    """Parsed IMR with scaled numpy arrays."""
    header: IMRHeader
    time: np.ndarray            # (N,) float64 — seconds (bias-corrected)
    gyro: np.ndarray            # (N,3) float64 — deg/s (or rad/sample if delta_theta)
    accel: np.ndarray           # (N,3) float64 — m/s² (or m/s/sample if delta_vel)
    gyro_raw: np.ndarray        # (N,3) int32
    accel_raw: np.ndarray       # (N,3) int32

    @property
    def n_records(self) -> int:
        return self.time.shape[0]

    @property
    def duration(self) -> float:
        return self.time[-1] - self.time[0]


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

def parse_header(path: str) -> IMRHeader:
    with open(path, "rb") as f:
        raw = f.read(HEADER_SIZE)

    if raw[:8] != MAGIC:
        raise ValueError(f"Bad magic: {raw[:8]!r}, expected {MAGIC!r}")

    h = struct.unpack_from(HEADER_FMT, raw)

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
        imu_name=h[11].split(b"\x00")[0].decode(),
        program_name=h[13].split(b"\x00")[0].decode(),
        lever_arm_valid=h[15],
        lever_arm_mm=(h[16], h[17], h[18]),
    )


def parse_imr(path: str) -> IMRData:
    """Parse an IMR file. Returns IMRData with scaled arrays."""
    header = parse_header(path)

    with open(path, "rb") as f:
        f.seek(HEADER_SIZE)
        records = np.fromfile(f, dtype=RECORD_DTYPE)

    # Time: correct for bias
    t = records["t"] - header.time_tag_bias_ms / 1000.0

    # Raw integer arrays
    gyro_raw = np.stack([records["gx"], records["gy"], records["gz"]], axis=-1)
    accel_raw = np.stack([records["ax"], records["ay"], records["az"]], axis=-1)

    # Scale to physical units
    gyro = gyro_raw.astype(np.float64) * header.gyro_scale
    accel = accel_raw.astype(np.float64) * header.accel_scale

    return IMRData(
        header=header,
        time=t,
        gyro=gyro,
        accel=accel,
        gyro_raw=gyro_raw,
        accel_raw=accel_raw,
    )


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def export_npy(imu: IMRData, output: str):
    """Save as .npy: single (N,7) float64 array [time, gx, gy, gz, ax, ay, az]."""
    stem = output.removesuffix(".npy")
    arr = np.column_stack([imu.time[:, np.newaxis], imu.gyro, imu.accel])
    np.save(f"{stem}.npy", arr)
    print(f"  Saved: {stem}.npy — shape {arr.shape}, dtype {arr.dtype}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    import argparse

    parser = argparse.ArgumentParser(description="Parse NovAtel IMR ($IMURAW) files")
    parser.add_argument("imr_file", help="Path to .imr file")
    parser.add_argument("-o", "--output", help="Output .npy file path")
    args = parser.parse_args()

    path = args.imr_file
    fsize = Path(path).stat().st_size
    expected = (fsize - HEADER_SIZE) // 32

    print(f"File:    {path}")
    print(f"Size:    {fsize:,} bytes")
    print(f"Records: {expected:,} (expected)")
    print()

    t0 = time.perf_counter()
    imu = parse_imr(path)
    elapsed = time.perf_counter() - t0

    h = imu.header
    print(f"--- Parsed in {elapsed*1000:.1f}ms ---")
    print(f"IMU:          {h.imu_name}")
    print(f"Source:       {h.program_name}")
    print(f"Data rate:    {h.data_rate_hz:.0f} Hz")
    print(f"Mode:         gyro={'delta-theta' if h.delta_theta else 'rates'}, "
          f"accel={'delta-vel' if h.delta_velocity else 'accel'}")
    print(f"Gyro scale:   {h.gyro_scale:.2e}")
    print(f"Accel scale:  {h.accel_scale:.2e}")
    if h.lever_arm_valid:
        x, y, z = h.lever_arm_mm
        print(f"Lever arm:    x={x}mm, y={y}mm, z={z}mm")
    print()

    print(f"Records:      {imu.n_records:,}")
    print(f"First time:   {imu.time[0]:.6f}s")
    print(f"Last time:    {imu.time[-1]:.6f}s")
    print(f"Duration:     {imu.duration:.3f}s")
    print()

    # Stats
    print("Gyro (deg/s):")
    for i, axis in enumerate("XYZ"):
        g = imu.gyro[:, i]
        print(f"  {axis}: mean={g.mean():+.4f}  std={g.std():.4f}  range=[{g.min():.2f}, {g.max():.2f}]")

    print("Accel (m/s²):")
    for i, axis in enumerate("XYZ"):
        a = imu.accel[:, i]
        print(f"  {axis}: mean={a.mean():+.4f}  std={a.std():.4f}  range=[{a.min():.2f}, {a.max():.2f}]")

    accel_mag = np.linalg.norm(imu.accel, axis=1)
    print(f"  |a| mean={accel_mag.mean():.4f}  (gravity={9.80665})")

    if args.output:
        print()
        export_npy(imu, args.output)


if __name__ == "__main__":
    main()
