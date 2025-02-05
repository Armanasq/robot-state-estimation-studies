"""LAPS + ablations + internals dumps, wrapper only (third_party/LAPS is not modified).
usage: python run_laps_probe.py cfg.yaml OUTDIR MODE SNAP
MODE: laps | random_retention | no_unc_sampling | random_both
  random_retention : pool weights := randn (the repo's own commented-out 'Random weights for ablation' in data_sampler.py) -> per-voxel top-256 by weight becomes a random 256
  no_unc_sampling  : config.active_sampling=False (repo key) -> get_batch draws uniformly from the pool
Per-frame csv, per-snapshot mesh + npz dump (pool subset, weights, insertion frame, uncertainty, SDF slices)."""
import sys, os, time, csv, json, copy
sys.path.insert(0, "/home/arman/project/slam_paper/tartanground/third_party/LAPS"); os.chdir("/home/arman/project/slam_paper/tartanground/third_party/LAPS")
import numpy as np, torch
from tqdm import tqdm
from utils.tools import setup_experiment, get_time
from utils.config import Config
from utils.mapper import Mapper
from utils.data_manager import DataManager
cfg_path, OUT, MODE, SNAP = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
NSUB, HALF, RES = 300_000, 15.0, 0.1
os.makedirs(OUT + "/snapshots", exist_ok=True); os.makedirs(OUT + "/dumps", exist_ok=True)
config = Config(); config.load_from_file(cfg_path); config.output_path = OUT; config.random_seed = int(os.environ.get("SEED", 42)); setup_experiment(config)
config.experiment_path = OUT; config.save_log_pool = False  # pool size goes to the csv instead
if MODE in ("no_unc_sampling", "random_both"): config.active_sampling = False
UNC_T = float(os.environ.get("UNC_T", 980.0))  # repo hard-codes 980 in get_batch, but uncertainty = 1/(sum grad^2 + 1e-2) <= 100, so 980 is unreachable (see NOTES); UNC_T rescales the score so that the repo's 980 test fires at UNC_T
RAND_RET = MODE in ("random_retention", "random_both")

class ProbeManager(DataManager):
    """DataManager.update_pool copied verbatim, plus (a) a frame_pool tensor (insertion frame) and (b) optional random-weight retention."""
    def init_pool(self):
        super().init_pool(); self.frame_pool = torch.empty((0,), dtype=torch.int32, device=self.device)
    @torch.no_grad()
    def update_pool(self, frame_id, frame_position, samples, labels, normals, weights):
        if frame_id > 0:
            k = self._sliding_window(self.sample_pool, frame_position)
            self.sample_pool, self.label_pool, self.normal_pool, self.key_pool, self.weight_pool, self.frame_pool = [t[k] for t in (self.sample_pool, self.label_pool, self.normal_pool, self.key_pool, self.weight_pool, self.frame_pool)]
        v = self.hash_grid.query_mask(samples); samples, labels, normals = samples[v], labels[v], normals[v]
        new_keys = self._compute_keys(samples); new_w = weights[v]
        if RAND_RET: new_w = torch.randn_like(new_w)
        new_f = torch.full((samples.shape[0],), frame_id, dtype=torch.int32, device=self.device)
        cat = lambda a, b: torch.cat((a, b), dim=0)
        S, L, N, K, W, F = cat(self.sample_pool, samples), cat(self.label_pool, labels), cat(self.normal_pool, normals), cat(self.key_pool, new_keys), cat(self.weight_pool, new_w), cat(self.frame_pool, new_f)
        if frame_id > 0 and self.active_pooling:
            idx = torch.argsort(K.to(self.idx_dtype) * (10**10) + W, descending=True)
            S, L, N, K, W, F = S[idx], L[idx], N[idx], K[idx], W[idx], F[idx]
            _, counts = torch.unique_consecutive(K, return_counts=True); cum = torch.cumsum(counts, dim=0)
            rel = torch.arange(K.shape[0], device=self.device) - torch.repeat_interleave(cum - counts, counts)
            keep = rel < self.max_sample_per_voxel
            S, L, N, K, W, F = S[keep], L[keep], N[keep], K[keep], W[keep], F[keep]
        self.sample_pool, self.label_pool, self.normal_pool, self.key_pool, self.weight_pool, self.frame_pool = S, L, N, K, W, F

    def get_uncertainty(self, points):
        return super().get_uncertainty(points) * (980.0 / UNC_T)  # scaled score; get_batch compares it with 980
    @torch.no_grad()
    def pool_uncertainty(self):
        """per-sample uncertainty of its (min_resolution) voxel, exactly the voxel-centre score get_batch uses (1/(sum grad^2 + 1e-2)); computed even when sampling is off."""
        vo = torch.floor(self.sample_pool / self.hash_grid.min_resolution); sh = vo - vo.min(dim=0).values
        nx, ny, _ = sh.max(dim=0).values + 1; flat = sh[:, 0] + sh[:, 1] * nx + sh[:, 2] * nx * ny
        u, inv, cnt = torch.unique(flat, return_inverse=True, return_counts=True)
        sums = torch.zeros((u.shape[0], 3), dtype=self.dtype, device=self.device); sums.scatter_add_(0, inv[:, None].expand(-1, 3), vo)
        centres = (sums / cnt[:, None] + 0.5) * self.hash_grid.min_resolution
        with torch.enable_grad(): unc = self.get_uncertainty(centres)
        return unc[inv]

m = Mapper(config); m.manager = ProbeManager(config, m.hash_grid, m.decoder)
dev = config.device; rng = np.random.default_rng(0)

@torch.no_grad()
def sdf_at(P):  # same query path as Mesher._query_grid_coords; NaN where fewer than 8 corners are mapped
    out = np.full(len(P), np.nan, np.float32); P = torch.as_tensor(P, dtype=torch.float32, device=dev)
    for h in range(0, len(P), 65536):
        b = P[h:h + 65536]; f, mk = m.hash_grid.query_feature(b, min_corners=1); s = torch.full((len(b),), float("nan"), device=dev); s[mk] = m.decoder(f[mk]).reshape(-1).float()
        ok = m.hash_grid.query_mask(b, min_corners=8); s[~ok] = float("nan"); out[h:h + 65536] = s.cpu().numpy()
    return out

def dump(i, pose):
    mg = m.manager; n = mg.sample_pool.shape[0]; unc = mg.pool_uncertainty() * (UNC_T / 980.0)  # back to the raw 1/(sum grad^2+1e-2) score
    sel = np.sort(rng.choice(n, size=min(NSUB, n), replace=False)); si = torch.as_tensor(sel, device=dev)
    c = pose[:3, 3].astype(np.float32); R = pose[:3, :3]; head = R[:, 1].copy(); head[2] = 0; head /= np.linalg.norm(head) + 1e-9; head = head.astype(np.float32)  # LiDAR y = forward
    g = (np.arange(-HALF, HALF + 1e-6, RES)).astype(np.float32)
    gx, gy = np.meshgrid(g, g, indexing="ij"); Ph = np.stack([c[0] + gx, c[1] + gy, np.full_like(gx, c[2])], -1).reshape(-1, 3)
    gz = (np.arange(-HALF / 2, HALF / 2 + 1e-6, RES)).astype(np.float32); ga, gzz = np.meshgrid(g, gz, indexing="ij")
    Pv = (c[None, None] + ga[..., None] * head + gzz[..., None] * np.array([0, 0, 1], np.float32)).reshape(-1, 3)
    np.savez(f"{OUT}/dumps/snap_{i:04d}.npz", frame=i, robot_pos=c, heading=head, pool_total=n,
        pool_pos=mg.sample_pool[si].cpu().numpy().astype(np.float32), pool_weight=mg.weight_pool[si].cpu().numpy().astype(np.float32), pool_label=mg.label_pool[si].cpu().numpy().astype(np.float32),
        pool_frame=mg.frame_pool[si].cpu().numpy(), pool_unc=unc[si].cpu().numpy().astype(np.float32), unc_thresh=UNC_T, unc_max_possible=100.0, frac_uncertain_all=float((unc > UNC_T).float().mean()),
        pool_frame_hist=np.bincount(mg.frame_pool.cpu().numpy(), minlength=i + 1).astype(np.int64),  # FULL pool: samples per insertion frame
        slice_h_sdf=sdf_at(Ph).reshape(len(g), len(g)), slice_h_origin=np.array([c[0] - HALF, c[1] - HALF, c[2]], np.float32), slice_h_spacing=np.float32(RES),
        slice_v_sdf=sdf_at(Pv).reshape(len(g), len(gz)), slice_v_origin=(c - HALF * head - np.array([0, 0, HALF / 2], np.float32)), slice_v_axes=np.stack([head, [0, 0, 1]]).astype(np.float32), slice_v_spacing=np.float32(RES))

n = m.dataset.seq_len; rows = []; tmap = 0.0
for i in tqdm(range(n), mininterval=10):
    torch.cuda.reset_peak_memory_stats(); t0 = get_time()
    pts, nrm, pos = m.dataset.get_frame(i); m.process_frame(i, pts, nrm, pos); m.train_frame(i); dt = get_time() - t0; tmap += dt
    rows.append(dict(frame=i, wall_s=dt, mem_alloc_MB=torch.cuda.memory_allocated() / 2**20, max_mem_alloc_MB=torch.cuda.max_memory_allocated() / 2**20, pool_size=m.manager.sample_pool.shape[0], snap_s="", snap_mesh_s="", snap_peak_MB=""))
    if (i + 1) % SNAP == 0 and i + 1 < n:
        ts = get_time(); torch.cuda.reset_peak_memory_stats(); bs = config.batch_size; config.batch_size = 1 << 19  # same maths, 32x fewer kernel launches in the mesher grid query (repo: 16384)
        config.experiment_path = OUT + "/snapshots"; m.mesher.recon_mesh_simple(); config.experiment_path = OUT; config.batch_size = bs; sp = torch.cuda.max_memory_allocated() / 2**20
        tm = get_time() - ts; os.replace(OUT + "/snapshots/mesh.ply", f"{OUT}/snapshots/mesh_{i:04d}.ply"); dump(i, np.asarray(m.dataset.poses[i], np.float64)); rows[-1]["snap_s"] = get_time() - ts; rows[-1]["snap_mesh_s"] = tm; rows[-1]["snap_peak_MB"] = sp
with open(OUT + "/frames.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
summ = dict(mode=MODE, frames=n, mapping_wall_s=tmap, mean_frame_s=tmap / n, peak_mem_alloc_MB=max(r["max_mem_alloc_MB"] for r in rows), final_pool=rows[-1]["pool_size"])
m.manager.free_pool(); config.batch_size = 1 << 19; m.mesher.reconstruct_mesh(); json.dump(summ, open(OUT + "/run_summary.json", "w"), indent=1); print(summ, flush=True)
