#!/usr/bin/env python3
"""Convert a LAS point cloud to PLY format."""

import sys
import numpy as np

try:
    import laspy
except ImportError:
    sys.exit("Missing dependency: pip install laspy")


def las_to_ply(las_path, ply_path):
    print(f"Reading {las_path}...")
    las = laspy.read(las_path)
    n = len(las.points)
    print(f"  {n:,} points")

    x = np.array(las.x, dtype=np.float64)
    y = np.array(las.y, dtype=np.float64)
    z = np.array(las.z, dtype=np.float64)

    # Check for RGB color
    has_color = all(hasattr(las, c) for c in ("red", "green", "blue"))

    print(f"Writing {ply_path}...")
    with open(ply_path, "wb") as f:
        # Header
        header = "ply\nformat binary_little_endian 1.0\n"
        header += f"element vertex {n}\n"
        header += "property float x\nproperty float y\nproperty float z\n"
        if has_color:
            header += "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        header += "end_header\n"
        f.write(header.encode("ascii"))

        # Write in chunks to manage memory
        chunk = 1_000_000
        for i in range(0, n, chunk):
            s = slice(i, min(i + chunk, n))
            xyz = np.column_stack((x[s], y[s], z[s])).astype(np.float32)
            if has_color:
                r = (las.red[s] / 256).astype(np.uint8) if las.red.max() > 255 else las.red[s].astype(np.uint8)
                g = (las.green[s] / 256).astype(np.uint8) if las.green.max() > 255 else las.green[s].astype(np.uint8)
                b = (las.blue[s] / 256).astype(np.uint8) if las.blue.max() > 255 else las.blue[s].astype(np.uint8)
                rgb = np.column_stack((r, g, b))
                # Pack each row: 3 floats + 3 bytes
                for j in range(len(xyz)):
                    f.write(xyz[j].tobytes() + rgb[j].tobytes())
            else:
                f.write(xyz.tobytes())
            print(f"  {min(i + chunk, n):,} / {n:,}", end="\r")

    print(f"\nDone: {ply_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} input.las [output.ply]")
        sys.exit(1)
    inp = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else inp.rsplit(".", 1)[0] + ".ply"
    las_to_ply(inp, out)
