"""Step 2: Load downsampled NPZ → FAISS-CPU k-NN → GPU PCA normals → save checkpoint."""
import sys, time, logging
import numpy as np
import faiss
import torch

BASE_DIR = "/home/chkxwlyh/Downloads/Hotel_model"
NPZ_PATH = f"{BASE_DIR}/blue_wall_downsampled.npz"
OUT_PATH = f"{BASE_DIR}/blue_wall_with_normals.npz"
K_NORMALS = 30
DEVICE = torch.device("cuda:0")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
    handlers=[logging.FileHandler(f"{BASE_DIR}/step2.log", mode='w'),
              logging.StreamHandler(sys.stdout)])
log = logging.getLogger(__name__).info

# ── 1. Load checkpoint ──
log("Loading downsampled point cloud...")
data = np.load(NPZ_PATH)
points = data['points']  # float32, centered
colors = data['colors']
centroid = data['centroid']
N = len(points)
log(f"  {N:,} points loaded")

# ── 2. FAISS-CPU k-NN (IVF spatial index) ──
log(f"Building FAISS-CPU IVF index for k-NN (k={K_NORMALS})...")
t0 = time.time()

nlist = min(4096, N // 100)
quantizer = faiss.IndexFlatL2(3)
index = faiss.IndexIVFFlat(quantizer, 3, nlist, faiss.METRIC_L2)
faiss.omp_set_num_threads(20)  # use available cores

log(f"  Training index (nlist={nlist})...")
index.train(points)
log(f"  Adding {N:,} points...")
index.add(points)
index.nprobe = 16  # search 16 nearest clusters

log("  Searching k-NN...")
SEARCH_BATCH = 2_000_000
all_indices = np.empty((N, K_NORMALS), dtype=np.int64)
for i in range(0, N, SEARCH_BATCH):
    end = min(i + SEARCH_BATCH, N)
    _, indices = index.search(points[i:end], K_NORMALS)
    all_indices[i:end] = indices
    log(f"    k-NN search: {end:,}/{N:,}")

elapsed = time.time() - t0
log(f"  FAISS k-NN done in {elapsed:.1f}s")

del index, quantizer
# neighbors_idx is [N, K] int64 on CPU

# ── 3. PCA normals on GPU ──
log("Computing PCA normals on GPU...")
xyz = torch.from_numpy(points).float().to(DEVICE)
neighbors_idx = torch.from_numpy(all_indices).long().to(DEVICE)
del all_indices

normals = torch.zeros_like(xyz)
BATCH = 1_000_000
for i in range(0, N, BATCH):
    end = min(i + BATCH, N)
    idx = neighbors_idx[i:end]       # [B, K]
    nb = xyz[idx]                     # [B, K, 3]
    centered = nb - nb.mean(dim=1, keepdim=True)
    cov = torch.bmm(centered.transpose(1, 2), centered)  # [B, 3, 3]
    _, eigvecs = torch.linalg.eigh(cov)  # ascending eigenvalues
    normals[i:end] = eigvecs[:, :, 0]    # smallest eigenvalue = normal
    log(f"  PCA normals: {end:,}/{N:,}")

# ── 4. Orient normals ──
log("Orienting normals...")
# Phase 1: flip to prefer upward (positive Z)
normals[normals[:, 2] < 0] *= -1

# Phase 2: local consistency propagation
for pass_num in range(3):
    nb_normals = normals[neighbors_idx]  # [N, K, 3]
    dots = (normals.unsqueeze(1) * nb_normals).sum(dim=2)  # [N, K]
    agree = (dots > 0).float().mean(dim=1)
    flip_mask = agree < 0.5
    normals[flip_mask] *= -1
    n_flipped = flip_mask.sum().item()
    log(f"  Pass {pass_num+1}: flipped {n_flipped:,} normals")
    if n_flipped == 0:
        break

normals_np = normals.cpu().numpy()
del normals, neighbors_idx, xyz
torch.cuda.empty_cache()

# ── 5. Save checkpoint ──
log(f"Saving checkpoint with normals → {OUT_PATH}")
np.savez_compressed(OUT_PATH, points=points, colors=colors, normals=normals_np, centroid=centroid)
log(f"Done! {N:,} points with normals saved.")
