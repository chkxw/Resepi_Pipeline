"""Step 2: Load checkpoint → GPU normal estimation → NKSR → colored mesh."""
import sys, logging
import numpy as np
import open3d as o3d
import torch
import nksr
from nksr import fields
from torch_cluster import knn

BASE_DIR = "/home/chkxwlyh/Downloads/Hotel_model"
NPZ_PATH = f"{BASE_DIR}/blue_wall_downsampled.npz"
OUT_PATH = f"{BASE_DIR}/blue_wall_mesh.ply"
CHUNK_SIZE = 50.0
DETAIL_LEVEL = 0.8
DEVICE = torch.device("cuda:0")
K_NORMALS = 30  # neighbors for normal estimation

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
    handlers=[logging.FileHandler(f"{BASE_DIR}/step2.log", mode='w'),
              logging.StreamHandler(sys.stdout)])
log = logging.getLogger(__name__).info

# ── 1. Load checkpoint ──
log("Loading downsampled point cloud...")
data = np.load(NPZ_PATH)
points = data['points']
colors = data['colors']
centroid = data['centroid']
log(f"  {len(points):,} points loaded")

# ── 2. GPU normal estimation via PCA on k-NN neighborhoods ──
log(f"Estimating normals on GPU (k={K_NORMALS})...")
xyz = torch.from_numpy(points).float().to(DEVICE)
col = torch.from_numpy(colors).float().to(DEVICE)

# k-NN on GPU
log("  Computing k-NN...")
# knn returns (batch_x, batch_y) indices — for single batch, assign all to batch 0
batch = torch.zeros(xyz.shape[0], dtype=torch.long, device=DEVICE)
assign = knn(xyz, xyz, k=K_NORMALS, batch_x=batch, batch_y=batch)
# assign[1] = query indices, assign[0] = neighbor indices (flattened, K per query)
neighbors_idx = assign[1].reshape(-1, K_NORMALS)  # [N, K]

# Local PCA: for each point, compute covariance of its neighborhood
log("  Computing local PCA for normals...")
N = xyz.shape[0]
normals = torch.zeros_like(xyz)

# Process in batches to avoid VRAM overflow
BATCH = 1_000_000
for i in range(0, N, BATCH):
    end = min(i + BATCH, N)
    idx = neighbors_idx[i:end]  # [B, K]
    nb = xyz[idx]  # [B, K, 3]
    centered = nb - nb.mean(dim=1, keepdim=True)  # [B, K, 3]
    cov = torch.bmm(centered.transpose(1, 2), centered)  # [B, 3, 3]
    # Smallest eigenvector = normal
    eigenvalues, eigenvectors = torch.linalg.eigh(cov)  # ascending order
    normals[i:end] = eigenvectors[:, :, 0]  # smallest eigenvalue's eigenvector
    if i % (BATCH * 5) == 0:
        log(f"    Normals: {end:,}/{N:,}")

log("  Orienting normals (consistent propagation)...")
# Simple orientation: use MST-like propagation on a subset, then propagate.
# For large-area scans, use a heuristic: orient normals to point "upward"
# (positive Z component), then fix horizontal surfaces by local consistency.
# This works well for terrestrial/aerial scans.
#
# Flip normals so Z component is positive (majority of surfaces face up or outward)
# Then do local consistency: for each point, if its normal disagrees with majority
# of its neighbors, flip it.

# Phase 1: initial flip — prefer normals pointing upward/outward
dot_up = normals[:, 2]  # z component
normals[dot_up < 0] *= -1

# Phase 2: local consistency propagation (3 passes)
for pass_num in range(3):
    # For each point, check if its normal agrees with majority of neighbors
    nb_normals = normals[neighbors_idx]  # [N, K, 3]
    # dot product of each point's normal with its neighbors' normals
    dots = (normals.unsqueeze(1) * nb_normals).sum(dim=2)  # [N, K]
    # count how many neighbors agree (dot > 0)
    agree = (dots > 0).float().mean(dim=1)  # [N]
    # flip normals where minority agrees
    flip_mask = agree < 0.5
    normals[flip_mask] *= -1
    n_flipped = flip_mask.sum().item()
    log(f"    Pass {pass_num+1}: flipped {n_flipped:,} normals")
    if n_flipped == 0:
        break

del neighbors_idx, batch, assign
torch.cuda.empty_cache()
log(f"  Normals done. GPU mem: {torch.cuda.memory_allocated()/1e9:.1f} GB")

# ── 3. NKSR reconstruction ──
log("Running NKSR reconstruction...")
reconstructor = nksr.Reconstructor(DEVICE)
reconstructor.chunk_tmp_device = torch.device("cpu")

field = reconstructor.reconstruct(
    xyz, normals,
    detail_level=DETAIL_LEVEL,
    chunk_size=CHUNK_SIZE,
)
field.set_texture_field(fields.PCNNField(xyz, col))

log("Extracting mesh...")
mesh = field.extract_dual_mesh(max_points=2 ** 22, mise_iter=1)

# ── 4. Save as PLY ──
log("Saving mesh...")
o3d_mesh = o3d.geometry.TriangleMesh()
o3d_mesh.vertices = o3d.utility.Vector3dVector(mesh.v.cpu().numpy() + centroid)
o3d_mesh.triangles = o3d.utility.Vector3iVector(mesh.f.cpu().numpy())
if mesh.c is not None:
    o3d_mesh.vertex_colors = o3d.utility.Vector3dVector(mesh.c.cpu().numpy())

o3d.io.write_triangle_mesh(OUT_PATH, o3d_mesh)
log(f"Done! {OUT_PATH}")
log(f"  Vertices:  {len(o3d_mesh.vertices):,}")
log(f"  Triangles: {len(o3d_mesh.triangles):,}")
