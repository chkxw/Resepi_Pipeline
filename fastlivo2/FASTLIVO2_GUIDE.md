# FAST-LIVO2 Pipeline for RESEPI

End-to-end guide: raw RESEPI `.data` files → SLAM point cloud (PLY).

## Prerequisites

- **Python 3.8+** with packages: `numpy`, `rosbags`
- **Docker** (image is ~4.2 GB, builds FAST-LIVO2 + ROS Noetic from source)

```bash
pip install numpy rosbags
```

## Pipeline Overview

```
RESEPI .data files
      │
      ▼
 ┌──────────┐
 │ parse_data.py │  Extract IMU / LiDAR / Camera from binary .data
 └──────────┘
      │
      ▼
 ┌──────────────────┐
 │ resepi_to_rosbag.py │  Convert parsed data → ROS1 bag
 └──────────────────┘
      │
      ▼
 ┌──────────────────────┐
 │ Docker: FAST-LIVO2    │  LiDAR-inertial SLAM → trajectory + PCD map
 └──────────────────────┘
      │
      ▼
 ┌──────────┐
 │ pcd_to_ply.py │  Convert PCD → PLY (for CloudCompare, etc.)
 └──────────┘
```

## Step 0: Build the Docker Image (once)

```bash
cd fastlivo2/docker
docker build -t fastlivo2-resepi .
```

This takes ~10-15 minutes. It builds Sophus, Livox-SDK, and FAST-LIVO2 from source inside the container.

## Step 1: Parse Raw Data

```bash
python parse_data.py /path/to/RESEPI-A84717-2026-03-04-23-26-06/ -o /tmp/parsed_ds2
```

Input can be:
- A RESEPI session directory (auto-finds `data/` subfolder)
- A directory containing `.data` files
- A single `.data` file

Output structure:
```
/tmp/parsed_ds2/
├── imu/imu.csv              # 200 Hz IMU (accel + gyro)
├── lidar/packets.bin         # Raw Hesai XT-32 packets
├── lidar/header.json         # LiDAR header info
├── camera/images/            # JPEG images
├── camera/metadata.json      # Camera timestamps
├── gnss/bestpos.csv          # GNSS positions
├── gnss/raw.gps              # Raw GNSS observations
└── info.json                 # Session summary
```

## Step 2: Convert to ROS Bag

```bash
cd fastlivo2/
python resepi_to_rosbag.py /tmp/parsed_ds2 -o /tmp/ds2.bag --no-camera
```

Options:
| Flag | Description |
|------|-------------|
| `--no-camera` | LiDAR + IMU only (recommended for initial testing) |
| `--img-scale 0.25` | Include camera at 1/4 resolution |
| `--max-seconds 30` | Only convert first 30 seconds (for quick tests) |

Output bag contains:
- `/imu/data` — `sensor_msgs/Imu` at 200 Hz
- `/hesai/pandar` — `sensor_msgs/PointCloud2` at 10 Hz (XT-32, 48 bytes/point)
- `/camera/image/compressed` — `sensor_msgs/CompressedImage` (if camera enabled)

## Step 3: Run FAST-LIVO2

```bash
mkdir -p /tmp/fastlivo2_output

docker run --rm \
  -v /tmp/ds2.bag:/data/input.bag:ro \
  -v /tmp/fastlivo2_output:/output \
  -e BAG_RATE=0.5 \
  -e DRAIN_WAIT=60 \
  fastlivo2-resepi
```

Environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `BAG_RATE` | `0.5` | Bag playback speed. FAST-LIVO2 processes at ~0.09s/frame; 0.5x keeps it from falling behind. Lower for slower machines. |
| `DRAIN_WAIT` | `30` | Seconds to wait after playback for FAST-LIVO2 to finish processing buffered frames. Increase for longer datasets. |

Output:
```
/tmp/fastlivo2_output/
├── final_map.pcd       # Accumulated point cloud map (PCL binary)
├── resepi.txt          # Trajectory in TUM format (timestamp tx ty tz qx qy qz qw)
├── lidar_poses.txt     # Per-frame LiDAR poses
├── fastlivo2.log       # Full console log
├── imu.txt             # IMU integration log
├── mat_out.txt         # State estimation output
└── mat_pre.txt         # State prediction log
```

### Timing Estimates

| Dataset duration | Bag size | Processing time (at 0.5x) |
|-----------------|----------|--------------------------|
| 30 seconds | ~1.6 GB | ~2 minutes |
| 3 minutes | ~10 GB | ~10 minutes |
| 5 minutes | ~15 GB | ~15 minutes |

## Step 4: Convert PCD to PLY

CloudCompare cannot open PCL binary PCD files directly. Convert to PLY:

```bash
python fastlivo2/pcd_to_ply.py /tmp/fastlivo2_output/final_map.pcd
```

This creates `final_map.ply` in the same directory. Open with:

```bash
CloudCompare /tmp/fastlivo2_output/final_map.ply
```

## Full Example (copy-paste)

```bash
# Set paths
RESEPI_DIR="/media/user/sdcard/RESEPI-A84717-2026-03-04-23-26-06"
WORK_DIR="/tmp/resepi_run"
PIPELINE_DIR="/path/to/resepi_pipeline"

# Parse
python "$PIPELINE_DIR/parse_data.py" "$RESEPI_DIR" -o "$WORK_DIR/parsed"

# Convert to bag (no camera, full dataset)
python "$PIPELINE_DIR/fastlivo2/resepi_to_rosbag.py" "$WORK_DIR/parsed" \
  -o "$WORK_DIR/input.bag" --no-camera

# Run FAST-LIVO2
docker run --rm \
  -v "$WORK_DIR/input.bag":/data/input.bag:ro \
  -v "$WORK_DIR/output":/output \
  -e BAG_RATE=0.5 -e DRAIN_WAIT=60 \
  fastlivo2-resepi

# Convert to PLY
python "$PIPELINE_DIR/fastlivo2/pcd_to_ply.py" "$WORK_DIR/output/final_map.pcd"

# View
CloudCompare "$WORK_DIR/output/final_map.ply" &
```

## Troubleshooting

### No PCD output

FAST-LIVO2 saves PCD files at every `interval` frames (default: 5). If your dataset is very short and the node crashes before saving, you may get no PCD. Check `fastlivo2.log` for errors.

### `Leaf size is too small for the input dataset`

The VoxelGrid filter overflows with small leaf sizes on the XT-32 (200m range). `filter_size_surf` and `filter_size_pcd` must be >= 0.3 in `fastlivo2_resepi.yaml`. This is already set correctly in the shipped config.

### Processing falls behind / huge memory usage

Lower `BAG_RATE`. At 0.5x, FAST-LIVO2 can keep up on a modern laptop. For slower machines, try 0.3 or 0.2.

### Segfault on startup

Usually means the bag has no data on the expected topics. Verify your bag:
```bash
pip install rosbags
python -c "
from rosbags.rosbag1 import Reader
with Reader('/tmp/ds2.bag') as r:
    for c in r.connections:
        print(f'{c.topic}: {c.msgtype} ({c.msgcount} msgs)')
"
```

Expected topics: `/imu/data`, `/hesai/pandar`, optionally `/camera/image/compressed`.

## Config Reference

The RESEPI-specific config is at `docker/fastlivo2_resepi.yaml`. Key parameters:

| Parameter | Value | Notes |
|-----------|-------|-------|
| `lidar_type` | 5 | Hesai XT-32 handler |
| `scan_line` | 32 | XT-32 channel count |
| `filter_size_surf` | 0.3 | Min 0.3 for XT-32 (VoxelGrid overflow otherwise) |
| `blind` | 0.8 | Ignore points < 0.8m |
| `img_en` | 0 | Set to 1 to enable camera (visual-inertial mode) |
| `acc_cov` | 0.5 | IMU accelerometer noise. Higher = trust LiDAR more |
| `gyr_cov` | 0.01 | IMU gyroscope noise |
| `voxel_size` | 0.4 | Map voxel resolution |
| `pcd_save interval` | 5 | Save map every N frames. Only the last PCD is kept. |

### Extrinsics

The LiDAR-to-IMU extrinsic rotation accounts for the RESEPI's pitch=-90 deg mount plus boresight calibration. The translation `[0.0, 0.065, 0.0]` is the lever arm from LiDAR origin to IMU in the IMU frame.
