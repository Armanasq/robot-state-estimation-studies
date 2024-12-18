"""The depth-derived PROXY dense GT (common/build_proxy_gt.py): front-FOV only, exact simulator depth. Valid for accuracy, not for absolute completeness."""
from pathlib import Path
import numpy as np, pytest
from scipy.spatial import cKDTree
import tg_geom as G
pytestmark = pytest.mark.geometry
F = Path(__file__).resolve().parents[2] / "data/proxy_gt/front_depth_gt.npy"

@pytest.fixture(scope="module")
def proxy():
    if not F.exists(): pytest.skip("run common/build_proxy_gt.py")
    return np.load(F)

@pytest.mark.parametrize("k", [20, 150, 300, 450, 560])
def test_lidar_points_in_the_front_fov_land_on_the_proxy_surface(proxy, seq, Twb, k):
    """a LiDAR scan placed with the GT pose (frame-0 LiDAR frame) must lie on the surfaces rebuilt from DEPTH at other times: validates poses, depth and LiDAR together over 589 frames"""
    Lc = G.lidar_to_cam(seq.lidar(k)); m = (Lc[:, 2] > 1) & (Lc[:, 2] < 25) & (np.abs(Lc[:, 0]) < Lc[:, 2] * 0.9) & (np.abs(Lc[:, 1]) < Lc[:, 2] * 0.9)
    Tl = G.rel0(G.T_world_lidar(Twb))[k]; W = seq.lidar(k)[m] @ Tl[:3, :3].T + Tl[:3, 3]
    assert m.sum() > 300 and np.median(cKDTree(proxy).query(W)[0]) < 0.08

def test_proxy_covers_only_what_the_front_camera_has_seen(proxy, seq, Twb):
    """CHARACTERISATION: coverage (LiDAR points within 10 cm of the proxy) is 0.86-1.00 in front of the robot but only 0.24-0.39 BEHIND it early in the run
    (it rises to 0.9+ later because the robot turns and re-views those areas). So the proxy is valid for accuracy, and for completeness only inside the viewed region."""
    TL = G.rel0(G.T_world_lidar(Twb)); tree = cKDTree(proxy)
    def cov(k, front):
        L = seq.lidar(k); Lc = G.lidar_to_cam(L); W = L @ TL[k, :3, :3].T + TL[k, :3, 3]
        m = ((Lc[:, 2] > 1) & (Lc[:, 2] < 25) & (np.abs(Lc[:, 0]) < Lc[:, 2] * 0.9) & (np.abs(Lc[:, 1]) < Lc[:, 2] * 0.9)) if front else ((Lc[:, 2] < -3) & (np.linalg.norm(Lc, axis=1) < 15))
        return (tree.query(W[m])[0] < 0.1).mean()
    assert all(cov(k, True) > 0.85 for k in (20, 150, 300)) and all(cov(k, False) < 0.5 for k in (20, 100, 150))
