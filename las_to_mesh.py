import gc
import sys
import logging
import numpy as np
import open3d as o3d
import torch
import laspy
import nksr
from nksr import fields

LOG_PATH = "/home/chkxwlyh/Downloads/Hotel_model/las_to_mesh.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH, mode='w'),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)

def log(msg):
    logger.info(msg)

# ── Config ──
BASE_DIR = "/home/chkxwlyh/Downloads/Hotel_model"
LAS_PATH = f"{BASE_DIR}/blue_wall.las"
OUTPUT_PATH = f"{BASE_DIR}/blue_wall_mesh.ply"
VOXEL_SIZE = 0.02           # 2cm voxel — good detail for architecture
CHUNK_SIZE = 50.0            # meters per chunk for NKSR
DETAIL_LEVEL = 0.8           # 0.0 (smooth) to 1.0 (max detail)
DEVICE = torch.device("cuda:0")
LAS_CHUNK_POINTS = 10_000_000  # read 10M points at a time from LAS

# ── 1. Stream LAS and voxel-downsample incrementally ──
log("Streaming LAS file and voxel-downsampling...")

with laspy.open(LAS_PATH) as f:
    header = f.header
    centroid = np.array([
        (header.x_min + header.x_max) / 2,
        (header.y_min + header.y_max) / 2,
        (header.z_min + header.z_max) / 2,
    ])
    total_points = header.point_count

log(f"  Total points: {total_points:,}")
log(f"  Centroid offset: {centroid}")

inv_voxel = 1.0 / VOXEL_SIZE
points_read = 0
chunk_results = []

with laspy.open(LAS_PATH) as f:
    for chunk in f.chunk_iterator(LAS_CHUNK_POINTS):
        pts = np.vstack((chunk.x, chunk.y, chunk.z)).T.astype(np.float32) - centroid.astype(np.float32)
        cols = np.vstack((chunk.red, chunk.green, chunk.blue)).T.astype(np.float32) / 65535.0

        voxel_idx = np.floor(pts * inv_voxel).astype(np.int32)
        keys = np.ascontiguousarray(voxel_idx).view(dtype='i4,i4,i4').ravel()
        unique_keys, inverse = np.unique(keys, return_inverse=True)

        n_unique = len(unique_keys)
        xyz_sums = np.zeros((n_unique, 3), dtype=np.float64)
        col_sums = np.zeros((n_unique, 3), dtype=np.float64)
        counts = np.zeros(n_unique, dtype=np.int32)
        np.add.at(xyz_sums, inverse, pts)
        np.add.at(col_sums, inverse, cols)
        np.add.at(counts, inverse, 1)

        chunk_results.append((unique_keys, xyz_sums, col_sums, counts))

        points_read += len(pts)
        log(f"  Processed {points_read:,} / {total_points:,} points, chunk voxels: {n_unique:,}")
        del pts, cols, voxel_idx, keys, inverse
        gc.collect()

# Merge all chunk results
log("  Merging chunks...")
all_keys = np.concatenate([r[0] for r in chunk_results])
all_xyz = np.concatenate([r[1] for r in chunk_results])
all_col = np.concatenate([r[2] for r in chunk_results])
all_cnt = np.concatenate([r[3] for r in chunk_results])
del chunk_results
gc.collect()

unique_keys, inverse = np.unique(all_keys, return_inverse=True)
n_voxels = len(unique_keys)
xyz_final = np.zeros((n_voxels, 3), dtype=np.float64)
col_final = np.zeros((n_voxels, 3), dtype=np.float64)
cnt_final = np.zeros(n_voxels, dtype=np.int64)
np.add.at(xyz_final, inverse, all_xyz)
np.add.at(col_final, inverse, all_col)
np.add.at(cnt_final, inverse, all_cnt)
del all_keys, all_xyz, all_col, all_cnt, inverse, unique_keys
gc.collect()

points = (xyz_final / cnt_final[:, None]).astype(np.float32)
colors = (col_final / cnt_final[:, None]).astype(np.float32)
np.clip(colors, 0.0, 1.0, out=colors)
del xyz_final, col_final, cnt_final
gc.collect()
log(f"  Downsampled point cloud: {n_voxels:,} points")

# ── 2. Estimate normals with Open3D ──
log("Estimating normals...")
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(points)
pcd.colors = o3d.utility.Vector3dVector(colors)
del points, colors
gc.collect()

pcd.estimate_normals(
    search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=VOXEL_SIZE * 5, max_nn=30)
)
log("  Normals estimated. Orienting normals (tangent plane k=6)...")
pcd.orient_normals_consistent_tangent_plane(k=6)
log("  Normals oriented.")

# ── 3. Prepare tensors ──
log("Moving data to GPU...")
input_xyz = torch.from_numpy(np.asarray(pcd.points)).float().to(DEVICE)
input_normal = torch.from_numpy(np.asarray(pcd.normals)).float().to(DEVICE)
input_color = torch.from_numpy(np.asarray(pcd.colors)).float().to(DEVICE)
del pcd
gc.collect()
log(f"  Tensors on GPU: {input_xyz.shape}")

# ── 4. NKSR reconstruction ──
log("Running NKSR reconstruction...")
reconstructor = nksr.Reconstructor(DEVICE)
reconstructor.chunk_tmp_device = torch.device("cpu")

field = reconstructor.reconstruct(
    input_xyz, input_normal,
    detail_level=DETAIL_LEVEL,
    chunk_size=CHUNK_SIZE,
)
field.set_texture_field(fields.PCNNField(input_xyz, input_color))

log("Extracting mesh...")
mesh = field.extract_dual_mesh(max_points=2 ** 22, mise_iter=1)

# ── 5. Save as PLY ──
log("Saving mesh...")
o3d_mesh = o3d.geometry.TriangleMesh()
o3d_mesh.vertices = o3d.utility.Vector3dVector(mesh.v.cpu().numpy() + centroid)
o3d_mesh.triangles = o3d.utility.Vector3iVector(mesh.f.cpu().numpy())
if mesh.c is not None:
    o3d_mesh.vertex_colors = o3d.utility.Vector3dVector(mesh.c.cpu().numpy())

o3d.io.write_triangle_mesh(OUTPUT_PATH, o3d_mesh)
log(f"\nDone! Saved to {OUTPUT_PATH}")
log(f"  Vertices:  {len(o3d_mesh.vertices):,}")
log(f"  Triangles: {len(o3d_mesh.triangles):,}")
