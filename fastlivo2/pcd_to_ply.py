#!/usr/bin/env python3
"""
Convert FAST-LIVO2 PCD output (binary) to PLY for use in CloudCompare, MeshLab, etc.

Usage:
    python pcd_to_ply.py /path/to/final_map.pcd
    python pcd_to_ply.py /path/to/final_map.pcd -o /path/to/output.ply
"""

import argparse
import os
import struct
import sys
from pathlib import Path


def parse_pcd_header(f):
    """Parse PCD header lines, return dict of header fields."""
    header = {}
    while True:
        line = f.readline().decode("ascii", errors="replace").strip()
        if not line:
            continue
        key = line.split()[0]
        val = line[len(key):].strip()
        header[key] = val
        if key == "DATA":
            break
    return header


def pcd_to_ply(pcd_path, ply_path):
    with open(pcd_path, "rb") as f:
        header = parse_pcd_header(f)

        fields = header.get("FIELDS", "").split()
        n_points = int(header.get("POINTS", header.get("WIDTH", "0")))
        data_type = header.get("DATA", "binary")
        sizes = [int(s) for s in header.get("SIZE", "").split()]

        if data_type != "binary":
            print(f"ERROR: Only binary PCD supported, got '{data_type}'")
            sys.exit(1)

        bytes_per_point = sum(sizes)
        data = f.read(n_points * bytes_per_point)

    if len(data) < n_points * bytes_per_point:
        print(f"WARNING: Expected {n_points * bytes_per_point} bytes, got {len(data)}")
        n_points = len(data) // bytes_per_point

    # Build struct format from SIZE and TYPE
    types = header.get("TYPE", "").split()
    type_map = {("F", 4): "f", ("F", 8): "d", ("U", 1): "B",
                ("U", 2): "H", ("U", 4): "I", ("I", 4): "i"}
    fmt = "<" + "".join(type_map.get((t, s), "f") for t, s in zip(types, sizes))

    # Find field indices
    def idx(name):
        return fields.index(name) if name in fields else -1

    ix, iy, iz = idx("x"), idx("y"), idx("z")
    ii = idx("intensity")
    inx, iny, inz = idx("normal_x"), idx("normal_y"), idx("normal_z")

    if ix < 0 or iy < 0 or iz < 0:
        print(f"ERROR: PCD missing x/y/z fields. Found: {fields}")
        sys.exit(1)

    # Build PLY header
    ply_fields = ["property float x", "property float y", "property float z"]
    out_indices = [ix, iy, iz]
    if ii >= 0:
        ply_fields.append("property float intensity")
        out_indices.append(ii)
    if inx >= 0 and iny >= 0 and inz >= 0:
        ply_fields.extend(["property float nx", "property float ny", "property float nz"])
        out_indices.extend([inx, iny, inz])

    ply_header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n_points}\n"
        + "\n".join(ply_fields) + "\n"
        "end_header\n"
    )

    out_fmt = "<" + "f" * len(out_indices)

    with open(ply_path, "wb") as f:
        f.write(ply_header.encode("ascii"))
        for i in range(n_points):
            vals = struct.unpack_from(fmt, data, i * bytes_per_point)
            f.write(struct.pack(out_fmt, *(float(vals[j]) for j in out_indices)))

    size_mb = os.path.getsize(ply_path) / 1e6
    print(f"Converted {n_points:,} points -> {ply_path} ({size_mb:.1f} MB)")


def main():
    parser = argparse.ArgumentParser(description="Convert PCD to PLY")
    parser.add_argument("pcd", help="Input PCD file")
    parser.add_argument("-o", "--output", help="Output PLY file (default: same name .ply)")
    args = parser.parse_args()

    pcd_path = Path(args.pcd)
    if not pcd_path.exists():
        print(f"ERROR: {pcd_path} not found")
        sys.exit(1)

    ply_path = Path(args.output) if args.output else pcd_path.with_suffix(".ply")
    pcd_to_ply(str(pcd_path), str(ply_path))


if __name__ == "__main__":
    main()
