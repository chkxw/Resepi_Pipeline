# LAS → Colored Mesh Pipeline (NKSR + FAISS)

## Overview

Converts large LiDAR point clouds (.las) into colored triangle meshes (.ply) using:
- **NKSR** (Neural Kernel Surface Reconstruction) — GPU mesh reconstruction
- **FAISS** — fast k-NN for normal estimation
- **Open3D** — mesh I/O
- **laspy** — streaming LAS reader

## Pipeline

```
blue_wall.las (443M points)
    │  step1_downsample.py
    ▼
blue_wall_downsampled.npz (38M points, 226MB)
    │  step2_normals.py
    ▼
blue_wall_with_normals.npz (38M points + normals)
    │  step3_reconstruct.py
    ▼
blue_wall_mesh.ply (colored triangle mesh)
```

Each step saves a checkpoint so you can re-run later steps without redoing earlier ones.

## Environment Setup

### 1. Create conda env with Python 3.12

```bash
conda create -n nksr python=3.12 -y
conda activate nksr
```

### 2. Install PyTorch with CUDA 12.8

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

### 3. Install torch-scatter and torch-cluster (needed by NKSR)

```bash
pip install torch-scatter torch-cluster -f https://data.pyg.org/whl/torch-2.7.0+cu128.html
```

### 4. Build NKSR from source

Pre-built wheels don't exist for recent CUDA/PyTorch combos, so build from source:

```bash
git clone https://github.com/nv-tlabs/NKSR.git nksr_repo
cd nksr_repo

# Set CUDA to conda's nvcc (12.8), not system nvcc
export CUDA_HOME=$CONDA_PREFIX
export PATH=$CONDA_PREFIX/bin:$PATH

# Build — adjust MAX_JOBS based on your RAM (each nvcc job uses ~3-4GB)
MAX_JOBS=6 pip install -e .
cd ..
```

Verify: `python -c "import nksr; print(nksr.__version__)"`

### 5. Install remaining packages

```bash
pip install open3d laspy[lazrs] faiss-cpu
```

**Note on FAISS-GPU:** The pip package `faiss-gpu-cu12` does NOT support RTX 5090 / Blackwell (sm_120) as of March 2026. Use `faiss-cpu` instead — with IVF spatial indexing it's fast enough for 3D k-NN.

### 6. Verify everything

```bash
python -c "
import torch, nksr, faiss, open3d, laspy
print(f'PyTorch {torch.__version__}, CUDA {torch.version.cuda}')
print(f'NKSR {nksr.__version__}')
print(f'FAISS {faiss.__version__}')
print(f'Open3D {open3d.__version__}')
print(f'GPU: {torch.cuda.get_device_name(0)}')
"
```

## Running the Pipeline

```bash
conda activate nksr

# Step 1: Downsample LAS (run once)
python step1_downsample.py

# Step 2: Compute normals via FAISS k-NN + GPU PCA (run once, or re-run if changing k)
python step2_normals.py

# Step 3: NKSR reconstruction (re-run freely to tweak detail_level, chunk_size)
python step3_reconstruct.py
```

### Key Parameters

| Parameter | File | Default | Description |
|-----------|------|---------|-------------|
| `VOXEL_SIZE` | step1 | 0.02 (2cm) | Downsample resolution. Smaller = more points |
| `K_NORMALS` | step2 | 30 | k-NN neighbors for normal estimation |
| `DETAIL_LEVEL` | step3 | 0.8 | 0.0 (smooth) to 1.0 (max detail) |
| `CHUNK_SIZE` | step3 | 50.0 | Meters per NKSR chunk. Smaller = less VRAM |

### Hardware Notes

- **GPU VRAM**: 38M points needs ~20GB for normals, ~20-30GB for NKSR. RTX 5090 (32GB) handles it.
- **RAM**: 32GB is tight for 443M raw points. Step 1 streams in 10M-point chunks to avoid OOM.
- **CPU**: FAISS k-NN uses all available cores. ~15-20 min for 38M points with nprobe=16.
- **Intel 13th/14th gen CPUs**: May have defective cores. Use `dmesg | grep segfault` to check. If crashes are on same CPU, disable it with `isolcpus=N` in GRUB.

## Versions Tested

- Python 3.12.13
- PyTorch 2.7.0+cu128
- NKSR 1.0.3 (built from source)
- FAISS 1.13.2 (CPU)
- Open3D 0.19.0
- laspy 2.7.0
- NVIDIA RTX 5090, Driver 570.x, CUDA 12.8
