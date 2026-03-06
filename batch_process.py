#!/usr/bin/env python3
"""
Batch process all RESEPI datasets: parse → PPK → rosbag → LIO-SAM → comparison plots.

Usage:
    python batch_process.py
"""

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).parent.resolve()
PARSE_SCRIPT = SCRIPT_DIR / "parse_data.py"
PPK_SCRIPT = SCRIPT_DIR / "ppk_process.py"
ROSBAG_SCRIPT = SCRIPT_DIR / "liosam" / "resepi_to_rosbag.py"

OUTPUT_BASE = Path("/tmp/batch_results")

# All datasets with raw .data files
DATASETS = {
    "23-21-46": {
        "data_dir": str(SCRIPT_DIR / "LidarDataset/data/RESEPI-A84717-2026-03-04-23-21-46/data"),
        "has_gps": True,
        "label": "Campus Walk 1 (23:21)",
    },
    "23-26-06": {
        "data_dir": "/tmp/zip002_extract/LidarDataset/data/RESEPI-A84717-2026-03-04-23-26-06/data",
        "has_gps": True,
        "label": "Campus Walk 2 (23:26)",
    },
    "23-35-52": {
        "data_dir": None,  # Already parsed
        "parsed_dir": "/tmp/resepi_parsed",
        "ppk_pos": "/tmp/ppk_output/ppk_solution.pos",
        "has_gps": True,
        "label": "Campus Walk 3 (23:35)",
    },
    "tunnel": {
        "data_dir": "/tmp/tunnel_extract/Tunnel-2-RESEPI-A84717-1980-01-06-00-06-53/data",
        "has_gps": False,
        "label": "Tunnel (no GPS)",
    },
    "indoor-1980": {
        "data_dir": "/tmp/zip002_extract/LidarDataset/data/RESEPI-A84717-1980-01-06-00-00-43/data",
        "has_gps": False,
        "label": "Indoor (1980, no GPS)",
    },
}

GROUND_TRUTH = {
    "23-35-52": "/tmp/resepi_parsed/ground_truth_path.csv",
}


def run(cmd, desc, timeout=600):
    print(f"  [{desc}] {' '.join(str(c) for c in cmd[:4])}...")
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if result.returncode != 0:
        print(f"  [{desc}] FAILED (rc={result.returncode})")
        print(f"  stderr: {result.stderr[-500:]}" if result.stderr else "")
        return False
    return True


def step_parse(dataset_id, cfg):
    """Parse .data files → parsed output."""
    out_dir = OUTPUT_BASE / dataset_id / "parsed"
    if (out_dir / "imu" / "imu.csv").exists():
        print(f"  [parse] Already done, skipping")
        return str(out_dir)

    data_dir = cfg["data_dir"]
    data_files = sorted(Path(data_dir).glob("*.data"))
    if not data_files:
        print(f"  [parse] No .data files found in {data_dir}")
        return None

    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(PARSE_SCRIPT), "-o", str(out_dir)] + [str(f) for f in data_files]
    if run(cmd, "parse", timeout=300):
        return str(out_dir)
    return None


def step_ppk(dataset_id, cfg, parsed_dir):
    """Run PPK processing on GNSS data."""
    ppk_dir = OUTPUT_BASE / dataset_id / "ppk"
    pos_file = ppk_dir / "ppk_solution.pos"
    if pos_file.exists():
        print(f"  [ppk] Already done, skipping")
        return str(pos_file)

    ppk_dir.mkdir(parents=True, exist_ok=True)
    gnss_dir = Path(parsed_dir) / "gnss"
    if not gnss_dir.exists():
        print(f"  [ppk] No gnss/ in parsed data, skipping")
        return None

    # Check if there's actual GNSS binary data
    gnss_bin = gnss_dir / "raw.bin"
    if not gnss_bin.exists():
        print(f"  [ppk] No gnss/raw.bin found, skipping PPK")
        return None

    cmd = [sys.executable, str(PPK_SCRIPT), str(parsed_dir), "-o", str(ppk_dir)]
    if run(cmd, "ppk", timeout=600):
        if pos_file.exists():
            return str(pos_file)
        print(f"  [ppk] No solution file produced")
    return None


def step_rosbag(dataset_id, cfg, parsed_dir, ppk_pos=None):
    """Convert parsed data → ROS 1 bag."""
    bag_path = OUTPUT_BASE / dataset_id / "input.bag"
    if bag_path.exists():
        print(f"  [rosbag] Already done, skipping")
        return str(bag_path)

    cmd = [sys.executable, str(ROSBAG_SCRIPT), parsed_dir, "-o", str(bag_path)]
    if ppk_pos:
        cmd += ["--ppk", ppk_pos]
    if run(cmd, "rosbag", timeout=600):
        if bag_path.exists():
            return str(bag_path)
    return None


def step_liosam(dataset_id, cfg, bag_path):
    """Run LIO-SAM via Docker."""
    out_dir = OUTPUT_BASE / dataset_id / "liosam_output"
    if (out_dir / "optimized_odom_tum.txt").exists():
        print(f"  [liosam] Already done, skipping")
        return str(out_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "docker", "run", "--rm",
        "-v", f"{bag_path}:/data/input.bag:ro",
        "-v", f"{out_dir}:/output",
        "liosam6axis",
    ]
    if run(cmd, "liosam", timeout=1200):
        if (out_dir / "optimized_odom_tum.txt").exists():
            return str(out_dir)
        print(f"  [liosam] No trajectory output")
    return None


def read_tum_trajectory(tum_file):
    """Read TUM format: t x y z qx qy qz qw → returns (t, x, y, z) arrays."""
    ts, xs, ys, zs = [], [], [], []
    with open(tum_file) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 4:
                continue
            ts.append(float(parts[0]))
            xs.append(float(parts[1]))
            ys.append(float(parts[2]))
            zs.append(float(parts[3]))
    return np.array(ts), np.array(xs), np.array(ys), np.array(zs)


def read_ppk_trajectory(pos_file):
    """Read RTKLIB .pos → (t_total, lat, lon, hgt, quality) arrays."""
    weeks, tows, lats, lons, hgts, qs = [], [], [], [], [], []
    with open(pos_file) as f:
        for line in f:
            if line.startswith("%"):
                continue
            parts = line.split()
            if len(parts) < 6:
                continue
            weeks.append(int(parts[0]))
            tows.append(float(parts[1]))
            lats.append(float(parts[2]))
            lons.append(float(parts[3]))
            hgts.append(float(parts[4]))
            qs.append(int(parts[5]))
    return (np.array(weeks), np.array(tows), np.array(lats),
            np.array(lons), np.array(hgts), np.array(qs))


def read_ground_truth(csv_file):
    """Read ground truth CSV (lat, lon)."""
    lats, lons = [], []
    with open(csv_file) as f:
        reader = csv.DictReader(f)
        for row in reader:
            lats.append(float(row["lat"]))
            lons.append(float(row["lon"]))
    return np.array(lats), np.array(lons)


def lla_to_enu(lats, lons, hgts, ref_lat, ref_lon, ref_hgt):
    """Simple LLA → ENU conversion using equirectangular approximation."""
    lat_rad = np.radians(ref_lat)
    dlat = np.radians(lats - ref_lat)
    dlon = np.radians(lons - ref_lon)
    R = 6378137.0
    e = dlat * R
    n = dlon * R * np.cos(lat_rad)
    u = hgts - ref_hgt if hgts is not None else np.zeros_like(lats)
    return e, n, u


def step_plot(dataset_id, cfg, liosam_dir, ppk_pos=None, ground_truth_csv=None):
    """Generate comparison plot: LIO-SAM + PPK + ground truth."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = OUTPUT_BASE / dataset_id
    plot_path = plot_dir / "trajectory_comparison.png"

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    ax_xy = axes[0]
    ax_z = axes[1]

    title = cfg.get("label", dataset_id)

    # --- LIO-SAM trajectory ---
    tum_file = Path(liosam_dir) / "optimized_odom_tum.txt"
    if tum_file.exists():
        t_lio, x_lio, y_lio, z_lio = read_tum_trajectory(tum_file)
        t_lio_rel = t_lio - t_lio[0]
        ax_xy.plot(x_lio, y_lio, "b-", linewidth=1.5, alpha=0.8, label=f"LIO-SAM ({len(t_lio)} poses)")
        ax_xy.plot(x_lio[0], y_lio[0], "bs", markersize=8)
        ax_z.plot(t_lio_rel, z_lio, "b-", linewidth=1.5, alpha=0.8, label="LIO-SAM Z")

    # --- PPK trajectory ---
    ref_lat = ref_lon = ref_hgt = None
    if ppk_pos and Path(ppk_pos).exists():
        weeks, tows, lats, lons, hgts, qs = read_ppk_trajectory(ppk_pos)
        ref_lat, ref_lon, ref_hgt = lats[0], lons[0], hgts[0]

        # Convert PPK to ENU
        e_ppk, n_ppk, u_ppk = lla_to_enu(lats, lons, hgts, ref_lat, ref_lon, ref_hgt)

        t_ppk_total = weeks * 604800.0 + tows
        t_ppk_rel = t_ppk_total - t_ppk_total[0]

        # Color by quality
        fixed = qs == 1
        flt = qs == 2
        other = ~(fixed | flt)

        if np.any(fixed):
            ax_xy.scatter(e_ppk[fixed], n_ppk[fixed], c="green", s=3, alpha=0.6, label=f"PPK Fixed ({np.sum(fixed)})", zorder=5)
        if np.any(flt):
            ax_xy.scatter(e_ppk[flt], n_ppk[flt], c="orange", s=3, alpha=0.4, label=f"PPK Float ({np.sum(flt)})", zorder=4)
        if np.any(other):
            ax_xy.scatter(e_ppk[other], n_ppk[other], c="red", s=2, alpha=0.3, label=f"PPK Other ({np.sum(other)})", zorder=3)

        ax_z.plot(t_ppk_rel, u_ppk, "g-", linewidth=1, alpha=0.6, label="PPK height")

    # --- Ground truth ---
    if ground_truth_csv and Path(ground_truth_csv).exists():
        gt_lats, gt_lons = read_ground_truth(ground_truth_csv)
        if ref_lat is not None:
            e_gt, n_gt, _ = lla_to_enu(gt_lats, gt_lons, None, ref_lat, ref_lon, 0)
        else:
            # Use first GT point as reference
            e_gt, n_gt, _ = lla_to_enu(gt_lats, gt_lons, None, gt_lats[0], gt_lons[0], 0)
        ax_xy.plot(e_gt, n_gt, "r-o", linewidth=2, markersize=5, alpha=0.9, label="Ground Truth", zorder=10)
        ax_xy.plot(e_gt[0], n_gt[0], "r*", markersize=12)

    ax_xy.set_xlabel("East (m)")
    ax_xy.set_ylabel("North (m)")
    ax_xy.set_title(f"{title} — XY Trajectory")
    ax_xy.legend(fontsize=8)
    ax_xy.set_aspect("equal")
    ax_xy.grid(True, alpha=0.3)

    ax_z.set_xlabel("Time (s)")
    ax_z.set_ylabel("Height (m)")
    ax_z.set_title(f"{title} — Height Profile")
    ax_z.legend(fontsize=8)
    ax_z.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"  [plot] Saved: {plot_path}")
    return str(plot_path)


def process_dataset(dataset_id, cfg):
    """Full pipeline for one dataset."""
    print(f"\n{'='*60}")
    print(f"Processing: {cfg.get('label', dataset_id)}")
    print(f"{'='*60}")

    # Step 1: Parse
    if cfg.get("parsed_dir"):
        parsed_dir = cfg["parsed_dir"]
        print(f"  [parse] Using existing: {parsed_dir}")
    else:
        parsed_dir = step_parse(dataset_id, cfg)
        if not parsed_dir:
            print(f"  SKIPPING {dataset_id}: parse failed")
            return

    # Step 2: PPK (GPS datasets only)
    ppk_pos = cfg.get("ppk_pos")
    if cfg["has_gps"] and not ppk_pos:
        ppk_pos = step_ppk(dataset_id, cfg, parsed_dir)

    # Step 3: Rosbag
    bag_path = step_rosbag(dataset_id, cfg, parsed_dir, ppk_pos)
    if not bag_path:
        print(f"  SKIPPING {dataset_id}: rosbag conversion failed")
        # Still try to plot PPK if available
        if ppk_pos:
            fake_liosam = OUTPUT_BASE / dataset_id / "liosam_output"
            fake_liosam.mkdir(parents=True, exist_ok=True)
            step_plot(dataset_id, cfg, str(fake_liosam), ppk_pos,
                      GROUND_TRUTH.get(dataset_id))
        return

    # Step 4: LIO-SAM
    liosam_dir = step_liosam(dataset_id, cfg, bag_path)
    if not liosam_dir:
        print(f"  WARNING: LIO-SAM failed for {dataset_id}, plotting what we have")
        liosam_dir = str(OUTPUT_BASE / dataset_id / "liosam_output")

    # Step 5: Plot
    step_plot(dataset_id, cfg, liosam_dir, ppk_pos,
              GROUND_TRUTH.get(dataset_id))


def main():
    OUTPUT_BASE.mkdir(parents=True, exist_ok=True)

    # Check data file counts first
    print("Dataset inventory:")
    for did, cfg in DATASETS.items():
        data_dir = cfg.get("data_dir")
        if data_dir and Path(data_dir).exists():
            n_files = len(list(Path(data_dir).glob("*.data")))
            size_mb = sum(f.stat().st_size for f in Path(data_dir).glob("*.data")) / 1e6
            print(f"  {did}: {n_files} .data files ({size_mb:.0f} MB)")
        elif cfg.get("parsed_dir"):
            print(f"  {did}: already parsed at {cfg['parsed_dir']}")
        else:
            print(f"  {did}: NO DATA DIR")
    print()

    for dataset_id, cfg in DATASETS.items():
        try:
            process_dataset(dataset_id, cfg)
        except Exception as e:
            print(f"  ERROR processing {dataset_id}: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
