"""Step 1: Stream LAS → voxel downsample → save as NPZ checkpoint."""
import gc, sys, logging
import numpy as np
import laspy

BASE_DIR = "/home/chkxwlyh/Downloads/Hotel_model"
LAS_PATH = f"{BASE_DIR}/blue_wall.las"
OUT_PATH = f"{BASE_DIR}/blue_wall_downsampled.npz"
VOXEL_SIZE = 0.02
LAS_CHUNK = 10_000_000

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
    handlers=[logging.FileHandler(f"{BASE_DIR}/step1.log", mode='w'),
              logging.StreamHandler(sys.stdout)])
log = logging.getLogger(__name__).info

with laspy.open(LAS_PATH) as f:
    h = f.header
    centroid = np.array([(h.x_min+h.x_max)/2, (h.y_min+h.y_max)/2, (h.z_min+h.z_max)/2])
    total = h.point_count
log(f"Total: {total:,}, centroid: {centroid}")

inv_v = 1.0 / VOXEL_SIZE
read = 0
chunks = []
with laspy.open(LAS_PATH) as f:
    for c in f.chunk_iterator(LAS_CHUNK):
        pts = np.vstack((c.x, c.y, c.z)).T.astype(np.float32) - centroid.astype(np.float32)
        cols = np.vstack((c.red, c.green, c.blue)).T.astype(np.float32) / 65535.0
        vi = np.floor(pts * inv_v).astype(np.int32)
        keys = np.ascontiguousarray(vi).view(dtype='i4,i4,i4').ravel()
        uk, inv = np.unique(keys, return_inverse=True)
        n = len(uk)
        xs = np.zeros((n,3), dtype=np.float64); cs = np.zeros((n,3), dtype=np.float64)
        cnt = np.zeros(n, dtype=np.int32)
        np.add.at(xs, inv, pts); np.add.at(cs, inv, cols); np.add.at(cnt, inv, 1)
        chunks.append((uk, xs, cs, cnt))
        read += len(pts)
        log(f"  {read:,}/{total:,} chunk_voxels: {n:,}")
        del pts, cols, vi, keys, inv; gc.collect()

log("Merging...")
ak = np.concatenate([r[0] for r in chunks])
ax = np.concatenate([r[1] for r in chunks])
ac = np.concatenate([r[2] for r in chunks])
an = np.concatenate([r[3] for r in chunks])
del chunks; gc.collect()

uk, inv = np.unique(ak, return_inverse=True)
nv = len(uk)
xf = np.zeros((nv,3), np.float64); cf = np.zeros((nv,3), np.float64); nf = np.zeros(nv, np.int64)
np.add.at(xf, inv, ax); np.add.at(cf, inv, ac); np.add.at(nf, inv, an)
del ak, ax, ac, an, inv, uk; gc.collect()

points = (xf / nf[:,None]).astype(np.float32)
colors = (cf / nf[:,None]).astype(np.float32)
np.clip(colors, 0, 1, out=colors)

np.savez_compressed(OUT_PATH, points=points, colors=colors, centroid=centroid)
log(f"Saved {nv:,} points → {OUT_PATH}")
