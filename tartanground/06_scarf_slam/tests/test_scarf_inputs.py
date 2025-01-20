"""ScaRF-SLAM (Depth-Anything-3 dense mapping on top of externally supplied SLAM poses). T0 = file-mode contract + pose-convention algebra."""
import re, sys
from pathlib import Path
import numpy as np, pytest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot
import tg_data as T, tg_geom as G
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); import adapter_scarf as adapter
NF = 20

@pytest.fixture(scope="module")
def exp(tmp_path_factory): return adapter.export(tmp_path_factory.mktemp("scarf"), max_frames=NF)

@pytest.mark.contract
def test_image_names_and_pose_timestamps_agree_within_5ms(exp):
    names = sorted((exp / "images").iterdir()); assert len(names) == NF and all(re.fullmatch(r"image_\d+_\d{9}\.png", n.name) for n in names)
    ti = np.array([int(a) + int(b) * 1e-9 for a, b in (re.fullmatch(r"image_(\d+)_(\d{9})\.png", n.name).groups() for n in names)])
    P = np.loadtxt(exp / "poses_tum.txt"); assert P.shape == (NF, 8) and np.abs(ti - P[:, 0]).max() < 5e-3 and np.abs(np.linalg.norm(P[:, 4:], axis=1) - 1).max() < 1e-6

@pytest.mark.geometry
def test_exported_T_world_cam0_is_the_optical_frame_pose(exp, seq, Twb):
    """depth back-projected through the EXPORTED pose must land on the LiDAR cloud placed with the independent LiDAR pose (consistency of the optical-frame convention)"""
    P = np.loadtxt(exp / "poses_tum.txt"); k = 10; Twc = np.eye(4); Twc[:3, :3] = Rot.from_quat(P[k, 4:8]).as_matrix(); Twc[:3, 3] = P[k, 1:4]
    c = G.backproject_depth(seq.depth(k)); wc = c @ Twc[:3, :3].T + Twc[:3, 3]
    Tl = G.T_world_lidar(Twb)[k]; L = seq.lidar(k); wl = L @ Tl[:3, :3].T + Tl[:3, 3]
    Lc = G.lidar_to_cam(L); m = (Lc[:, 2] > 1) & (Lc[:, 2] < 25) & (np.abs(Lc[:, 0]) < Lc[:, 2] * 0.95) & (np.abs(Lc[:, 1]) < Lc[:, 2] * 0.95)   # only LiDAR points inside the camera FOV
    assert m.sum() > 300; d = cKDTree(wc[::5]).query(wl[m])[0]; assert np.median(d) < 0.06

@pytest.mark.baseline
def test_orb_slam3_poses_are_not_a_continuous_pose_source_for_this_trajectory():
    """consequence for experiment E2 (ScaRF-SLAM with SLAM poses): ORB-SLAM3 stereo tracks 66.7% of P0000 with 5 re-initialisations, so use another pose source"""
    f = Path(__file__).resolve().parents[2] / "08_baselines/runs/orb/orb_frames.txt"
    if not f.exists(): pytest.skip("run 08_baselines/run_orbslam3.py")
    st = np.array([int(l.split()[2]) for l in open(f) if l[0] == "F"]); assert (st == 2).mean() < 0.8

def test_official_ground_truth_point_cloud_available_for_compare_pts():
    """scripts/eval_utils/compare_pts.py needs a GT global cloud: the official global RGB cloud of HQWesternSaloon is in the pose world (identity), so it can be used with the NED-world camera poses directly"""
    import tg_gt; X = tg_gt.reference(12.0, "world"); assert len(X) > 500_000
