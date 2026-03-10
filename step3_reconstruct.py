"""Step 3: Load checkpoint with normals → NKSR → colored mesh PLY."""
import sys, logging
import numpy as np
import open3d as o3d
import torch
import nksr
from nksr import fields

BASE_DIR = "/home/chkxwlyh/Downloads/Hotel_model"
NPZ_PATH = f"{BASE_DIR}/blue_wall_with_normals.npz"
OUT_PATH = f"{BASE_DIR}/blue_wall_mesh.ply"
CHUNK_SIZE = 50.0
DETAIL_LEVEL = 0.8
DEVICE = torch.device("cuda:0")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
    handlers=[logging.FileHandler(f"{BASE_DIR}/step3.log", mode='w'),
              logging.StreamHandler(sys.stdout)])
log = logging.getLogger(__name__).info

# ── 1. Load checkpoint ──
log("Loading checkpoint with normals...")
data = np.load(NPZ_PATH)
points = data['points']
colors = data['colors']
normals = data['normals']
centroid = data['centroid']
log(f"  {len(points):,} points loaded")

# ── 2. Move to GPU ──
log("Moving data to GPU...")
xyz = torch.from_numpy(points).float().to(DEVICE)
nrm = torch.from_numpy(normals).float().to(DEVICE)
col = torch.from_numpy(colors).float().to(DEVICE)
del points, colors, normals
log(f"  GPU mem: {torch.cuda.memory_allocated()/1e9:.1f} GB")

# ── 3. NKSR reconstruction ──
log("Running NKSR reconstruction...")
reconstructor = nksr.Reconstructor(DEVICE)
reconstructor.chunk_tmp_device = torch.device("cpu")

field = reconstructor.reconstruct(
    xyz, nrm,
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
