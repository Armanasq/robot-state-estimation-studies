"""TartanGround -> LAPS input (V from the repo reader: utils/data_loader.py, config/ncd/ncd.yaml): per-frame scans in the SENSOR frame + KITTI-style poses
(12 floats/line, row-major 3x4), pose count == scan count, dataset_name 'ncd' with empty calib (identity).
  <dst>/scans/<k:06d>.bin   float32 (N,4): x y z intensity(=0; the PLYs have none), LiDAR frame (x right, y forward, z up)
  <dst>/poses.txt           T_world_lidar relative to scan 0 (so the world frame is scan 0's LiDAR frame)
  <dst>/laps_tartanground.yaml   config (key names as read in utils/config.py; validated at T1)
Usage: python3 adapter.py <dst> [max_frames]"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import tg_data as T, tg_geom as G

def export(dst, max_frames=None):
    dst = Path(dst); (dst / "scans").mkdir(parents=True, exist_ok=True); seq = T.TartanGroundSeq(); ids = seq.frame_ids[:max_frames]
    Tl = G.rel0(G.T_world_lidar(G.T_world_body(seq.pose7())))[ids]
    for k in ids:
        P = seq.lidar(k); np.c_[P, np.zeros(len(P), np.float32)].astype("<f4").tofile(dst / "scans" / f"{k:06d}.bin")
    np.savetxt(dst / "poses.txt", Tl[:, :3, :].reshape(len(ids), 12), fmt="%.9e")
    (dst / "laps_tartanground.yaml").write_text(f"""dataset_name: "ncd"
scan_path: "{dst / 'scans'}"
pose_path: "{dst / 'poses.txt'}"
calib_path: ""
output_path: "{dst / 'out'}"
begin_frame: 0
end_frame: {len(ids)}
skip_frame: 1
min_range: 1.0
max_range: 50.0
voxel_downsample_size: 0.1
viz_mesh: false
viz_pcd: false
""")
    return dst

if __name__ == "__main__": export(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
