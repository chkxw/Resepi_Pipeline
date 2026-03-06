# RESEPI Pipeline

End-to-end processing toolkit for RESEPI mobile mapping data (Hesai XT-32 LiDAR + NovAtel GNSS/IMU + camera). Takes raw `.data` binary captures through parsing, PPK positioning, SLAM, and georeferencing to produce 3D point clouds.

## Folder Structure

```
resepi_pipeline/
├── parse_data.py             # Parse raw .data → IMU, GNSS, LiDAR, camera
├── parse_scan.py             # Hesai XT-32 .scan binary parser
├── parse_imr.py              # NovAtel .imr IMU binary parser
├── ppk_process.py            # PPK GNSS processing (RTKLIB)
├── georef_pcmp.py            # Georeferencing via .pcmp calibration
├── view_cloud.py             # Point cloud viewer (Open3D)
├── las_to_ply.py             # LAS/LAZ to PLY converter
├── batch_process.py          # Multi-dataset batch orchestrator
├── plot_ppk_trajectories.py  # PPK trajectory plotter
│
├── liosam/                   # LIO-SAM 6-axis pipeline
│   ├── resepi_to_rosbag.py   #   Parsed data → ROS 1 bag
│   └── docker/               #   Dockerfile + ROS config
│
├── fastlivo2/                # Fast-LIVO2 pipeline
│   ├── resepi_to_rosbag.py   #   Parsed data → ROS 1 bag (with images)
│   └── docker/               #   Dockerfile + ROS config
│
├── r3live/                   # R3LIVE++ pipeline
│   ├── resepi_to_rosbag.py   #   Parsed data → ROS 1 bag
│   ├── run.sh                #   One-shot runner script
│   └── docker/               #   Dockerfile + ROS config
│
└── hdmapping/                # HDMapping pipeline
    └── convert_for_hdmapping.py  # Export per-revolution LAZ + IMU CSV
```

## Dependencies

```bash
# Core (all pipelines)
pip install numpy scipy laspy[lazrs]

# PPK processing
pip install novatel_edie
sudo apt install rtklib          # or build RTKLIB demo5 from source

# ROS bag conversion (LIO-SAM / Fast-LIVO2 / R3LIVE)
pip install rosbags

# Visualization
pip install open3d

# SLAM runners
docker                           # LIO-SAM, Fast-LIVO2, and R3LIVE run in Docker
```

## Pipelines

All pipelines share the same first two stages (parse + PPK), then diverge for SLAM.

### Common stages

```
Raw .data files
      │
      ▼
┌─────────────┐
│ parse_data.py│  Extract IMU CSV, GNSS raw.gps, LiDAR packets.bin, camera JPEGs
└──────┬──────┘
       ▼
┌──────────────┐
│ ppk_process.py│  Decompress RANGECMP4 → RINEX → download CORS base → RTKLIB PPK
└──────┬───────┘
       ▼
  Parsed data + PPK solution
```

### 1. LIO-SAM

LiDAR-Inertial Odometry via Smoothing and Mapping (6-axis, with GPS factor).

```bash
# Step 1: Parse raw data
python parse_data.py /path/to/RESEPI-dataset/ -o /tmp/parsed

# Step 2: PPK (if outdoor with GNSS)
python ppk_process.py /tmp/parsed -o /tmp/ppk

# Step 3: Convert to ROS bag
python liosam/resepi_to_rosbag.py /tmp/parsed -o /tmp/resepi.bag --ppk /tmp/ppk/ppk_solution.pos

# Step 4: Run LIO-SAM in Docker
cd liosam/docker && docker build -t liosam6axis .
docker run --rm -v /tmp/resepi.bag:/data/input.bag:ro -v /tmp/liosam_out:/output liosam6axis
```

**ROS topics produced:** `/imu/data` (200 Hz), `/hesai/pandar` (PointCloud2, ~10 Hz), `/fix` (NavSatFix)

### 2. Fast-LIVO2

Fast LiDAR-Inertial-Visual Odometry.

```bash
# Steps 1-2: same as above

# Step 3: Convert to ROS bag (includes camera images)
python fastlivo2/resepi_to_rosbag.py /tmp/parsed -o /tmp/resepi_livo.bag

# Step 4: Run Fast-LIVO2 in Docker
cd fastlivo2/docker && docker build -t fastlivo2 .
docker run --rm -v /tmp/resepi_livo.bag:/data/input.bag:ro -v /tmp/livo_out:/output fastlivo2
```

**ROS topics produced:** `/imu/data` (200 Hz), `/hesai/pandar` (PointCloud2), `/camera/image_color/compressed`

### 3. R3LIVE++

Real-time RGB-coloured LiDAR-Inertial-Visual SLAM.

```bash
# Steps 1-2: same as above

# One-shot: parse → rosbag → Docker
cd r3live && ./run.sh /tmp/parsed /tmp/r3live_out
```

### 4. HDMapping

Offline mapping using per-revolution point clouds.

```bash
# Step 1: Parse raw data
python parse_data.py /path/to/RESEPI-dataset/ -o /tmp/parsed

# Step 2: Convert to per-revolution LAZ + IMU CSV
python hdmapping/convert_for_hdmapping.py /path/to/RESEPI-dataset/ -o /tmp/hdmap_input

# Step 3: Run HDMapping (external tool) on /tmp/hdmap_input/
```

**Output format:** `laz_NNNN.laz` (per-revolution clouds) + `imu_NNNN.csv` (matching IMU segments)

## Shared Tools

### parse_data.py -- Raw Data Parser

Parses RESEPI interleaved `.data` binary files into structured outputs. Handles multi-file continuation (split recordings).

```bash
python parse_data.py /path/to/data/ -o parsed/

# Auto-discovers data/ subdirectory
python parse_data.py mocap-RESEPI-A84717-.../ -o parsed/
```

**Output:**
```
parsed/
├── imu/        header.json, imu.csv
├── gnss/       raw.gps, messages.csv, bestpos.csv
├── lidar/      header.bin, header.json, packets.bin, packets_summary.csv
├── camera/     metadata.json, index.csv, images/
├── project/    *.pcmp, *.pcpp, service.log, ppk.cmd  (copied metadata)
└── info.json   Device info, record counts, checksums
```

### ppk_process.py -- PPK GNSS Processing

Post-Processed Kinematic positioning using RTKLIB. Downloads CORS base station data automatically.

```bash
python ppk_process.py /tmp/parsed -o /tmp/ppk
python ppk_process.py /tmp/parsed --base-rinex /path/to/base.obs    # manual base
python ppk_process.py /tmp/parsed --rinex-only                      # just convert, no PPK
```

### georef_pcmp.py -- Georeferencing

Full transform chain driven by `.pcmp` XML calibration: per-laser angle corrections, boresight, lever arm, trajectory interpolation.

```bash
python georef_pcmp.py project.pcmp -o output.las
python georef_pcmp.py project.pcmp -o output.las --imu              # 200Hz IMU-dense orientation
python georef_pcmp.py project.pcmp -o output.las --compare ref.las  # NN distance comparison
```

**Transform chain:**
```
Sensor point → R_boresight + lever_arm → R_trajectory(t) + t_trajectory(t) → World point
```

### parse_scan.py -- LiDAR Parser

Parses Hesai XT-32 `$HSAI` `.scan` binary files. Memmap-based, supports parallel XYZ computation.

```bash
python parse_scan.py lidar.scan                      # inspect
python parse_scan.py lidar.scan -o cloud.las         # export LAS
python parse_scan.py lidar.scan --workers 4 -o cloud.las
```

### parse_imr.py -- IMU Parser

Parses NovAtel Waypoint `$IMURAW` `.imr` files.

```bash
python parse_imr.py imu.imr
python parse_imr.py imu.imr -o imu_data.npy
```

### view_cloud.py -- Viewer

```bash
python view_cloud.py cloud.las                       # view LAS/LAZ
python view_cloud.py RESEPI-dataset-dir/             # auto-detect scan + trajectory
python view_cloud.py lidar.scan --traj trajectory.txt
```

### batch_process.py -- Batch Orchestrator

Runs the full parse -> PPK -> rosbag -> LIO-SAM -> plot pipeline across multiple datasets. Edit the `DATASETS` dict at the top to configure your datasets.

```bash
python batch_process.py
```

## Hardware

| Component | Model |
|---|---|
| INS/IMU | Inertial Labs (ISA-100C), 200 Hz |
| LiDAR | Hesai XT-32M2X, dual-return, 10 Hz |
| GNSS | NovAtel OEM7 |
| Camera | Integrated (JPEG, ~0.5 Hz) |

## File Formats

| Extension | Description |
|---|---|
| `.data` | RESEPI raw interleaved binary (IMU + GNSS + LiDAR + camera) |
| `.scan` | Hesai `$HSAI` LiDAR binary (1536B header + 808B packets) |
| `.imr` | NovAtel `$IMURAW` binary (512B header + 32B records) |
| `.gps` | NovAtel OEM7 binary GNSS observations |
| `.pcmp` | RESEPI project calibration XML |
| `.pcpp` | RESEPI processing parameters XML |
| `.pos` | RTKLIB PPK solution (week, tow, lat, lon, hgt, quality) |
