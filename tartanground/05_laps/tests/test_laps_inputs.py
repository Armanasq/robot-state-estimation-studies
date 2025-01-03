"""LAPS (incremental neural LiDAR mapping). T0 = adapter contract + pose-convention check (the only thing that silently ruins a map)."""
import sys
from pathlib import Path
import numpy as np, pytest
from scipy.spatial import cKDTree
import tg_data as T
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); import adapter_laps as adapter
NF = 8

@pytest.fixture(scope="module")
def exp(tmp_path_factory): return adapter.export(tmp_path_factory.mktemp("laps"), max_frames=NF)

@pytest.mark.contract
def test_scans_and_poses_match_the_loaders_expectations(exp):
    bins = sorted((exp / "scans").glob("*.bin")); poses = np.loadtxt(exp / "poses.txt")
    assert len(bins) == NF == len(poses) and poses.shape[1] == 12                     # LAPS asserts pose count == scan count
    p = np.fromfile(bins[0], "<f4").reshape(-1, 4); assert len(p) > 20_000 and np.all(p[:, 3] == 0)
    for row in poses: R = row.reshape(3, 4)[:, :3]; assert np.abs(R @ R.T - np.eye(3)).max() < 1e-6 and np.linalg.det(R) > 0
    assert np.allclose(poses[0], np.eye(4)[:3].reshape(-1))                           # world frame = scan 0

@pytest.mark.geometry
def test_exported_poses_register_consecutive_scans_and_the_inverse_does_not(exp):
    poses = np.loadtxt(exp / "poses.txt").reshape(-1, 3, 4); load = lambda k: np.fromfile(exp / "scans" / f"{k:06d}.bin", "<f4").reshape(-1, 4)[:, :3].astype(float)
    w = lambda k, Tm: load(k) @ Tm[:, :3].T + Tm[:, 3]
    def inv(Tm): R = Tm[:, :3].T; return np.c_[R, -R @ Tm[:, 3]]
    def err(f): a, b = f(5), f(6); m = np.linalg.norm(b, axis=1) < 15; return np.median(cKDTree(a).query(b[m][::7])[0])
    good = err(lambda k: w(k, poses[k])); bad = err(lambda k: w(k, inv(poses[k])))
    assert good < 0.15 and bad > 2 * good                                           # poses are applied as T p (sensor -> world), the loader's convention

def test_official_dense_ground_truth_is_available_in_the_exported_pose_frame():
    """LAPS evaluation needs a dense GT cloud in the pose frame: the OFFICIAL TartanGround global cloud (HQWesternSaloon), observable region within 12 m of the path, in the frame-0 LiDAR world"""
    import tg_gt; X = tg_gt.reference(12.0, "lidar0"); assert len(X) > 500_000 and np.abs(X.mean(0)).max() < 30

@pytest.mark.blocked
@pytest.mark.xfail(reason="LAPS does not export its uncertainty (internal Hessian-style score only): uncertainty-calibration tests need a code change", strict=False)
def test_uncertainty_is_exported():
    assert any((Path(__file__).resolve().parents[2] / "third_party/LAPS").rglob("*uncertainty*.npy"))

@pytest.mark.geometry
def test_proxy_ground_truth_is_in_the_exported_pose_frame_so_reconstruction_can_be_scored(exp):
    """the depth-derived proxy GT (00_data_audit) and the exported LAPS poses share the frame-0 LiDAR world: a scan placed with the exported pose must lie on the proxy"""
    f = Path(__file__).resolve().parents[2] / "data/proxy_gt/front_depth_gt.npy"
    if not f.exists(): pytest.skip("run common/build_proxy_gt.py")
    poses = np.loadtxt(exp / "poses.txt").reshape(-1, 3, 4); k = 5; L = np.fromfile(exp / "scans" / f"{k:06d}.bin", "<f4").reshape(-1, 4)[:, :3].astype(float)
    c = (T.R_CAM_LIDAR @ L.T).T; m = (c[:, 2] > 1) & (c[:, 2] < 25) & (np.abs(c[:, 0]) < c[:, 2] * 0.9) & (np.abs(c[:, 1]) < c[:, 2] * 0.9)
    W = L[m] @ poses[k][:, :3].T + poses[k][:, 3]; assert m.sum() > 300 and np.median(cKDTree(np.load(f)).query(W)[0]) < 0.08
