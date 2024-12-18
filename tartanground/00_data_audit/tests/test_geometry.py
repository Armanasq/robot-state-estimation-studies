"""Calibration / frame conventions, MEASURED from the data (see ../conventions.md)."""
import numpy as np, pytest
from scipy.spatial import cKDTree
import tg_data as T, tg_geom as G, tg_metrics as M
from pathlib import Path
pytestmark = pytest.mark.geometry

def _nn_median(seq, k):
    c = G.backproject_depth(seq.depth(k)); L = G.lidar_to_cam(seq.lidar(k))
    m = (L[:, 2] > 1) & (L[:, 2] < 30) & (np.abs(L[:, 0]) < L[:, 2] * 0.95) & (np.abs(L[:, 1]) < L[:, 2] * 0.95)
    assert m.sum() > 300, "too few LiDAR points in the camera FOV"
    return np.median(cKDTree(c[::5]).query(L[m])[0])

@pytest.mark.parametrize("k", list(range(0, 589, 58)))
def test_depth_and_lidar_agree_under_the_measured_axis_map(seq, k):
    assert _nn_median(seq, k) < 0.06          # measured 0.006 .. 0.048 m over 21 frames; the pinhole model fx=fy=320, c=319.5 and R_CAM_LIDAR are both validated by this

def test_wrong_axis_map_is_rejected(seq):
    """the test above must be able to fail: an axis-permuted LiDAR frame is far worse"""
    good = _nn_median(seq, 100); c = G.backproject_depth(seq.depth(100)); L = (np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0.]]) @ seq.lidar(100).T).T
    m = (L[:, 2] > 1) & (L[:, 2] < 30) & (np.abs(L[:, 0]) < L[:, 2] * 0.95) & (np.abs(L[:, 1]) < L[:, 2] * 0.95)
    bad = np.median(cKDTree(c[::5]).query(L[m])[0]) if m.sum() > 300 else np.inf
    assert bad > 10 * good

@pytest.mark.baseline
def test_pose_frame_convention_via_kiss_icp_rotation(gt_lidar):
    """R_world_lidar = R_pose C0^T: an independent LiDAR odometry must agree in ROTATION (it does to 2.6 deg median); a wrong convention gives tens of degrees"""
    f = Path(__file__).resolve().parents[2] / "08_baselines/runs/kiss_r100.npy"
    if not f.exists(): pytest.skip("run 08_baselines/run_kiss_icp.py first")
    e = M.rot_error_deg(np.load(f), gt_lidar); assert np.median(e) < 5.0
