#!/usr/bin/env python3
"""
High-performance parser for RESEPI $HSAI (Hesai XT-32) lidar.scan files.

Uses numpy structured dtype + memmap for zero-copy raw parsing,
vectorized XYZ conversion, and optional multiprocessing via SharedMemory.

Usage:
    python parse_scan.py <path_to_lidar.scan> [--workers N] [--no-xyz]
"""

import struct
import sys
import time
from dataclasses import dataclass, field
from multiprocessing import Process, cpu_count
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAGIC = b"$HSAI"
HEADER_SIZE = 1536          # 0x600
PACKET_SIZE = 808
DISTANCE_UNIT_M = 0.004     # 4 mm per count

# Structured dtype — one element per packet, total itemsize 808
PACKET_DTYPE = np.dtype([
    ("timestamp",  "<u4"),          # 4   bytes
    ("_pad1",      "u1", (4,)),     # 4   bytes
    ("azimuths",   "<u2", (8,)),    # 16  bytes
    ("_pad2",      "u1", (16,)),    # 16  bytes  (total header: 40)
    ("point_data", "u1", (768,)),   # 768 bytes  (8 blocks x 32 ch x 3 B)
])
assert PACKET_DTYPE.itemsize == PACKET_SIZE


# ---------------------------------------------------------------------------
# Header dataclass
# ---------------------------------------------------------------------------

@dataclass
class HeaderInfo:
    """Parsed 1536-byte file header."""
    magic: bytes
    config_field: int               # 0x006 — uint16 (dual-return mode + flag)
    boresight_quat: np.ndarray      # (4,) float64: qx, qy, qz, qw
    lever_arm: np.ndarray           # (3,) float64: x, y, z metres
    mount_yaw: float
    mount_pitch: float
    mount_roll: float
    timing_coeff: float             # 0x04C
    timing_fine: float              # 0x050
    serial_bytes: bytes             # 3 bytes LE → serial A84717
    unknown_0x57: int
    protocol_meta: bytes            # 0x058–0x05B (4 bytes)
    n_channels: int
    n_firings: int
    azimuth_corrections: np.ndarray   # (32,) float32 degrees
    vertical_angles: np.ndarray       # (32,) float32 degrees
    azimuth_corrections2: np.ndarray  # (32,) float32 (typically zeros)


def parse_header(path: str) -> HeaderInfo:
    """Read the 1536-byte header from a .scan file."""
    with open(path, "rb") as f:
        hdr = f.read(HEADER_SIZE)

    if hdr[:5] != MAGIC:
        raise ValueError(f"Bad magic: {hdr[:5]!r}, expected {MAGIC!r}")

    config_field = struct.unpack_from("<H", hdr, 0x006)[0]

    boresight_quat = np.frombuffer(hdr, dtype="<f8", count=4, offset=0x008)
    lever_arm = np.frombuffer(hdr, dtype="<f8", count=3, offset=0x028)

    mount_yaw, mount_pitch, mount_roll = struct.unpack_from("<3f", hdr, 0x040)
    timing_coeff = struct.unpack_from("<f", hdr, 0x04C)[0]
    timing_fine = struct.unpack_from("<f", hdr, 0x050)[0]
    serial_bytes = hdr[0x054:0x057]
    unknown_0x57 = hdr[0x057]
    protocol_meta = hdr[0x058:0x05C]
    n_channels = hdr[0x059]
    n_firings = hdr[0x05A]

    azimuth_corrections = np.frombuffer(hdr, dtype="<f4", count=32, offset=0x200).copy()
    vertical_angles = np.frombuffer(hdr, dtype="<f4", count=32, offset=0x400).copy()
    azimuth_corrections2 = np.frombuffer(hdr, dtype="<f4", count=32, offset=0x480).copy()

    return HeaderInfo(
        magic=hdr[:5],
        config_field=config_field,
        boresight_quat=boresight_quat.copy(),
        lever_arm=lever_arm.copy(),
        mount_yaw=mount_yaw,
        mount_pitch=mount_pitch,
        mount_roll=mount_roll,
        timing_coeff=timing_coeff,
        timing_fine=timing_fine,
        serial_bytes=serial_bytes,
        unknown_0x57=unknown_0x57,
        protocol_meta=protocol_meta,
        n_channels=n_channels,
        n_firings=n_firings,
        azimuth_corrections=azimuth_corrections,
        vertical_angles=vertical_angles,
        azimuth_corrections2=azimuth_corrections2,
    )


# ---------------------------------------------------------------------------
# ScanData
# ---------------------------------------------------------------------------

@dataclass
class ScanData:
    """Parsed scan with raw arrays and optional XYZ point cloud."""
    timestamps: np.ndarray        # (N,)       uint32   µs
    azimuths: np.ndarray          # (N, 8)     uint16   hundredths of degree
    distances: np.ndarray         # (N, 8, 32) uint16   raw counts (x 4 mm)
    reflectivity: np.ndarray      # (N, 8, 32) uint8
    x: Optional[np.ndarray] = None  # (N, 8, 32) float32
    y: Optional[np.ndarray] = None
    z: Optional[np.ndarray] = None
    header: Optional[HeaderInfo] = None

    @property
    def n_packets(self) -> int:
        return self.timestamps.shape[0]

    @property
    def n_points(self) -> int:
        """Total point count (dual-return)."""
        return self.n_packets * 8 * 32

    @property
    def xyz(self) -> Optional[np.ndarray]:
        """Flat (M, 3) float32 point cloud (all points including zero-distance)."""
        if self.x is None:
            return None
        return np.stack(
            [self.x.ravel(), self.y.ravel(), self.z.ravel()], axis=-1
        )

    @property
    def xyz_filtered(self) -> Optional[np.ndarray]:
        """Flat (M, 3) float32 with zero-distance points removed."""
        if self.x is None:
            return None
        mask = self.distances.ravel() > 0
        return np.stack(
            [self.x.ravel()[mask], self.y.ravel()[mask], self.z.ravel()[mask]],
            axis=-1,
        )


# ---------------------------------------------------------------------------
# Raw parse — memmap + structured array
# ---------------------------------------------------------------------------

def _parse_raw(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Memory-map the file and extract raw arrays.
    Returns (timestamps, azimuths, distances, reflectivity).
    """
    mm = np.memmap(path, dtype=PACKET_DTYPE, mode="r", offset=HEADER_SIZE)
    n = mm.shape[0]

    timestamps = np.array(mm["timestamp"])            # (N,)  uint32
    azimuths = np.array(mm["azimuths"])               # (N,8) uint16

    # Point data: (N, 768) → (N, 8, 32, 3)
    pd = mm["point_data"].reshape(n, 8, 32, 3)

    # 3-byte record → uint16 distance + uint8 reflectivity
    distances = (pd[:, :, :, 0].astype(np.uint16)
                 | (pd[:, :, :, 1].astype(np.uint16) << 8))
    reflectivity = np.array(pd[:, :, :, 2])           # (N,8,32) uint8

    del mm  # release memmap
    return timestamps, azimuths, distances, reflectivity


# ---------------------------------------------------------------------------
# XYZ conversion — single-threaded vectorised
# ---------------------------------------------------------------------------

def _convert_xyz_single(
    distances: np.ndarray,
    azimuths: np.ndarray,
    vertical_angles: np.ndarray,
    azimuth_corrections: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Vectorised spherical → cartesian.

    distances:      (N, 8, 32) uint16
    azimuths:       (N, 8)     uint16 (hundredths deg)
    vertical_angles:  (32,)    float32 degrees
    azimuth_corrections: (32,) float32 degrees
    """
    dist_m = distances.astype(np.float32) * DISTANCE_UNIT_M  # (N,8,32)

    # Azimuth: (N,8) → (N,8,1) broadcast over 32 channels, add per-channel correction
    az_deg = (azimuths.astype(np.float32) / 100.0)[:, :, np.newaxis] \
             + azimuth_corrections[np.newaxis, np.newaxis, :]           # (N,8,32)
    az_rad = np.deg2rad(az_deg)

    el_rad = np.deg2rad(vertical_angles).astype(np.float32)  # (32,)
    cos_el = np.cos(el_rad)  # (32,)
    sin_el = np.sin(el_rad)  # (32,)

    xy = dist_m * cos_el                       # (N,8,32) broadcast
    x = (xy * np.sin(az_rad)).astype(np.float32)
    y = (xy * np.cos(az_rad)).astype(np.float32)
    z = (dist_m * sin_el).astype(np.float32)

    return x, y, z


# ---------------------------------------------------------------------------
# XYZ conversion — parallel with SharedMemory
# ---------------------------------------------------------------------------

def _xyz_worker(
    path: str,
    shm_x_name: str,
    shm_y_name: str,
    shm_z_name: str,
    shape: tuple[int, int, int],
    start: int,
    end: int,
    vertical_angles: np.ndarray,
    azimuth_corrections: np.ndarray,
):
    """Worker: re-opens memmap, computes XYZ for packet slice [start, end)."""
    n_total = shape[0]
    n_slice = end - start

    # Attach shared memory
    shm_x = SharedMemory(name=shm_x_name, create=False)
    shm_y = SharedMemory(name=shm_y_name, create=False)
    shm_z = SharedMemory(name=shm_z_name, create=False)

    x_all = np.ndarray(shape, dtype=np.float32, buffer=shm_x.buf)
    y_all = np.ndarray(shape, dtype=np.float32, buffer=shm_y.buf)
    z_all = np.ndarray(shape, dtype=np.float32, buffer=shm_z.buf)

    # Re-open memmap for this slice
    mm = np.memmap(path, dtype=PACKET_DTYPE, mode="r", offset=HEADER_SIZE)
    sl = mm[start:end]

    azimuths = np.array(sl["azimuths"])
    pd = sl["point_data"].reshape(n_slice, 8, 32, 3)
    distances = (pd[:, :, :, 0].astype(np.uint16)
                 | (pd[:, :, :, 1].astype(np.uint16) << 8))

    xs, ys, zs = _convert_xyz_single(
        distances, azimuths, vertical_angles, azimuth_corrections
    )

    x_all[start:end] = xs
    y_all[start:end] = ys
    z_all[start:end] = zs

    shm_x.close()
    shm_y.close()
    shm_z.close()
    del mm


def _convert_xyz_parallel(
    path: str,
    distances: np.ndarray,
    azimuths: np.ndarray,
    vertical_angles: np.ndarray,
    azimuth_corrections: np.ndarray,
    n_workers: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Parallel XYZ conversion using SharedMemory buffers.
    Each worker re-opens the memmap (OS shares pages) and writes into shared arrays.
    """
    shape = distances.shape  # (N, 8, 32)
    nbytes = int(np.prod(shape)) * 4  # float32

    shm_x = SharedMemory(create=True, size=nbytes)
    shm_y = SharedMemory(create=True, size=nbytes)
    shm_z = SharedMemory(create=True, size=nbytes)

    try:
        n = shape[0]
        chunk = (n + n_workers - 1) // n_workers
        procs = []

        for i in range(n_workers):
            s = i * chunk
            e = min(s + chunk, n)
            if s >= e:
                break
            p = Process(
                target=_xyz_worker,
                args=(
                    path, shm_x.name, shm_y.name, shm_z.name,
                    shape, s, e,
                    vertical_angles, azimuth_corrections,
                ),
            )
            p.start()
            procs.append(p)

        for p in procs:
            p.join()

        # Copy out of shared memory into regular arrays
        x = np.ndarray(shape, dtype=np.float32, buffer=shm_x.buf).copy()
        y = np.ndarray(shape, dtype=np.float32, buffer=shm_y.buf).copy()
        z = np.ndarray(shape, dtype=np.float32, buffer=shm_z.buf).copy()

    finally:
        shm_x.close(); shm_x.unlink()
        shm_y.close(); shm_y.unlink()
        shm_z.close(); shm_z.unlink()

    return x, y, z


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def parse_scan(
    path: str,
    n_workers: int = 1,
    compute_xyz: bool = True,
) -> ScanData:
    """
    Parse a RESEPI $HSAI .scan file.

    Args:
        path: Path to lidar.scan file.
        n_workers: Number of workers for XYZ conversion. 1 = single-threaded.
        compute_xyz: If False, skip XYZ conversion (raw arrays only).

    Returns:
        ScanData with raw arrays and optional XYZ.
    """
    header = parse_header(path)
    timestamps, azimuths, distances, reflectivity = _parse_raw(path)

    x = y = z = None
    if compute_xyz:
        if n_workers > 1:
            x, y, z = _convert_xyz_parallel(
                path, distances, azimuths,
                header.vertical_angles, header.azimuth_corrections,
                n_workers,
            )
        else:
            x, y, z = _convert_xyz_single(
                distances, azimuths,
                header.vertical_angles, header.azimuth_corrections,
            )

    return ScanData(
        timestamps=timestamps,
        azimuths=azimuths,
        distances=distances,
        reflectivity=reflectivity,
        x=x, y=y, z=z,
        header=header,
    )


# ---------------------------------------------------------------------------
# Export: .npy
# ---------------------------------------------------------------------------

def export_npy(scan: ScanData, output: str, filtered: bool = True):
    """
    Save to .npy files. Creates:
      <output>_xyz.npy     — (M, 3) float32 point cloud
      <output>_dist.npy    — (N, 8, 32) uint16 raw distances
      <output>_refl.npy    — (N, 8, 32) uint8 reflectivity
      <output>_ts.npy      — (N,) uint32 timestamps
      <output>_az.npy      — (N, 8) uint16 azimuths
    """
    stem = output.removesuffix(".npy")
    saved = []

    if scan.x is not None:
        xyz = scan.xyz_filtered if filtered else scan.xyz
        np.save(f"{stem}_xyz.npy", xyz)
        saved.append(f"{stem}_xyz.npy ({xyz.shape[0]:,} pts)")

    np.save(f"{stem}_dist.npy", scan.distances)
    np.save(f"{stem}_refl.npy", scan.reflectivity)
    np.save(f"{stem}_ts.npy", scan.timestamps)
    np.save(f"{stem}_az.npy", scan.azimuths)
    saved.extend([
        f"{stem}_dist.npy", f"{stem}_refl.npy",
        f"{stem}_ts.npy", f"{stem}_az.npy",
    ])

    for s in saved:
        print(f"  Saved: {s}")


# ---------------------------------------------------------------------------
# Export: .las / .laz
# ---------------------------------------------------------------------------

def export_las(scan: ScanData, output: str, filtered: bool = True):
    """
    Save to LAS/LAZ (auto-detected from extension).
    Writes XYZ + intensity (reflectivity). Requires laspy.
    """
    try:
        import laspy
    except ImportError:
        print("ERROR: laspy not installed. Install with: pip install laspy[lazrs]")
        sys.exit(1)

    if scan.x is None:
        print("ERROR: XYZ not computed — cannot export LAS. Remove --no-xyz.")
        sys.exit(1)

    mask = scan.distances.ravel() > 0 if filtered else slice(None)
    x = scan.x.ravel()[mask].astype(np.float64)
    y = scan.y.ravel()[mask].astype(np.float64)
    z = scan.z.ravel()[mask].astype(np.float64)
    intensity = scan.reflectivity.ravel()[mask].astype(np.uint16) * 256  # scale 0-255 → 0-65280

    # LAS 1.4, point format 6 (has GPS time field)
    hdr = laspy.LasHeader(point_format=6, version="1.4")
    hdr.offsets = np.array([
        np.floor(x.min()), np.floor(y.min()), np.floor(z.min())
    ])
    hdr.scales = np.array([0.001, 0.001, 0.001])

    las = laspy.LasData(hdr)
    las.x = x
    las.y = y
    las.z = z
    las.intensity = intensity

    las.write(output)
    n = x.shape[0]
    fsize = Path(output).stat().st_size
    print(f"  Saved: {output} ({n:,} pts, {fsize/1e6:.1f} MB)")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Parse RESEPI $HSAI lidar.scan files"
    )
    parser.add_argument("scan_file", help="Path to lidar.scan")
    parser.add_argument("--workers", type=int, default=1,
                        help="Number of parallel workers for XYZ (default: 1)")
    parser.add_argument("--no-xyz", action="store_true",
                        help="Skip XYZ conversion (raw arrays only)")
    parser.add_argument("-o", "--output", type=str, default=None,
                        help="Output file path. Extension selects format: "
                             ".npy (numpy arrays), .las (LAS 1.4), .laz (compressed LAZ)")
    parser.add_argument("--keep-zeros", action="store_true",
                        help="Include zero-distance points in export (default: filter them)")
    args = parser.parse_args()

    path = args.scan_file
    fsize = Path(path).stat().st_size
    expected_packets = (fsize - HEADER_SIZE) // PACKET_SIZE

    print(f"File:    {path}")
    print(f"Size:    {fsize:,} bytes")
    print(f"Packets: {expected_packets:,} (expected)")
    print()

    # Force XYZ on if exporting to LAS/LAZ
    need_xyz = not args.no_xyz
    if args.output:
        ext = Path(args.output).suffix.lower()
        if ext in (".las", ".laz"):
            need_xyz = True

    t0 = time.perf_counter()
    scan = parse_scan(path, n_workers=args.workers, compute_xyz=need_xyz)
    elapsed = time.perf_counter() - t0

    print(f"--- Parsed in {elapsed:.3f}s (workers={args.workers}, xyz={'off' if not need_xyz else 'on'}) ---")
    print(f"Packets:      {scan.n_packets:,}")
    print(f"Total points: {scan.n_points:,} (dual-return)")
    print(f"First ts:     {scan.timestamps[0]} µs ({scan.timestamps[0]/1e6:.3f}s)")
    print(f"Last ts:      {scan.timestamps[-1]} µs ({scan.timestamps[-1]/1e6:.3f}s)")
    print(f"Duration:     {(scan.timestamps[-1] - scan.timestamps[0])/1e6:.3f}s")
    print()

    nonzero = scan.distances > 0
    n_nonzero = np.count_nonzero(nonzero)
    print(f"Non-zero distances: {n_nonzero:,} / {scan.n_points:,} ({100*n_nonzero/scan.n_points:.1f}%)")

    if n_nonzero > 0:
        dists_m = scan.distances[nonzero].astype(np.float32) * DISTANCE_UNIT_M
        print(f"Distance range: {dists_m.min():.3f} - {dists_m.max():.3f} m")
        print(f"Distance mean:  {dists_m.mean():.3f} m")

    if scan.x is not None:
        print()
        xyz = scan.xyz_filtered
        print(f"XYZ points (non-zero dist): {xyz.shape[0]:,}")
        print(f"X range: [{xyz[:,0].min():.2f}, {xyz[:,0].max():.2f}] m")
        print(f"Y range: [{xyz[:,1].min():.2f}, {xyz[:,1].max():.2f}] m")
        print(f"Z range: [{xyz[:,2].min():.2f}, {xyz[:,2].max():.2f}] m")

    # Memory estimate
    mem_mb = (
        scan.distances.nbytes + scan.reflectivity.nbytes
        + scan.timestamps.nbytes + scan.azimuths.nbytes
    ) / 1e6
    if scan.x is not None:
        mem_mb += (scan.x.nbytes + scan.y.nbytes + scan.z.nbytes) / 1e6
    print(f"\nArray memory: {mem_mb:.0f} MB")

    # --- Export ---
    if args.output:
        filtered = not args.keep_zeros
        ext = Path(args.output).suffix.lower()
        print()
        t1 = time.perf_counter()

        if ext == ".npy":
            export_npy(scan, args.output, filtered=filtered)
        elif ext in (".las", ".laz"):
            export_las(scan, args.output, filtered=filtered)
        else:
            print(f"ERROR: Unknown output format '{ext}'. Use .npy, .las, or .laz")
            sys.exit(1)

        print(f"Export took {time.perf_counter() - t1:.3f}s")


if __name__ == "__main__":
    main()
