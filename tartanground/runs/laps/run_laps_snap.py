"""Wrapper around LAPS Mapper (repo unmodified): same loop as Mapper.mapping(), plus intermediate meshes every SNAP frames (per-frame progression for the video).
usage: python run_laps_snap.py cfg.yaml SNAP"""
import sys, os, shutil, time
sys.path.insert(0, "/home/arman/project/slam_paper/tartanground/third_party/LAPS"); os.chdir("/home/arman/project/slam_paper/tartanground/third_party/LAPS")
from tqdm import tqdm
from utils.tools import setup_experiment, get_time
from utils.config import Config
from utils.mapper import Mapper
cfg_path, SNAP = sys.argv[1], int(sys.argv[2])
config = Config(); config.load_from_file(cfg_path); config.mesh_resolution = float(os.environ.get("MESH_RES", config.mesh_resolution)); setup_experiment(config); shutil.copy(cfg_path, config.experiment_path)
final = config.experiment_path; snapdir = os.path.join(final, "snapshots"); os.makedirs(snapdir, exist_ok=True)
m = Mapper(config); n = m.dataset.seq_len; t0 = get_time(); tsnap = 0.0
for i in tqdm(range(n), mininterval=10):
    pts, nrm, pos = m.dataset.get_frame(i); m.process_frame(i, pts, nrm, pos); m.train_frame(i)
    if SNAP > 0 and (i + 1) % SNAP == 0 and i + 1 < n:
        ts = get_time(); config.experiment_path = snapdir; m.mesher.recon_mesh_simple(); config.experiment_path = final
        os.replace(os.path.join(snapdir, "mesh.ply"), os.path.join(snapdir, f"mesh_{i:04d}.ply")); tsnap += get_time() - ts
total = get_time() - t0
print(f"mapping done frames={n} total_s={total:.1f} snapshot_s={tsnap:.1f}", flush=True)
import torch; print("peak_gpu_GB", torch.cuda.max_memory_allocated() / 2**30)
m.manager.free_pool(); m.mesher.reconstruct_mesh(); print("EXPERIMENT_DIR", final, flush=True)
