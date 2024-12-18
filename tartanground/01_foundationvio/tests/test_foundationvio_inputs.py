"""FoundationVIO (monocular + IMU). T0 = adapter output contract and frame algebra; T1/T2 need the project's own environment (marked gpu)."""
import ast, re, sys
from pathlib import Path
import numpy as np, pytest
from scipy.spatial.transform import Rotation as Rot
import tg_data as T, tg_geom as G, tg_imu_noise as N
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); import adapter_foundationvio as adapter
HERE = Path(__file__).resolve().parents[1]; NF = 60

@pytest.fixture(scope="module")
def exp(tmp_path_factory): return adapter.export(tmp_path_factory.mktemp("fvio"), stride=1, max_frames=NF)

@pytest.mark.contract
def test_images_are_named_sec_nsec_and_monocular(exp):
    names = sorted(p.name for p in (exp / "images").iterdir()); assert len(names) == NF and all(re.fullmatch(r"\d+_\d{9}\.png", n) for n in names)
    ts = [int(a) * 1e9 + int(b) for a, b in (n[:-4].split("_") for n in names)]; assert np.all(np.diff(ts) > 0) and np.allclose(np.diff(ts), 1e8, atol=2e5)
    assert not any("rcam" in str(p.resolve()) for p in (exp / "images").iterdir())      # FoundationVIO has no stereo path: left camera only

@pytest.mark.contract
def test_imu_csv_is_100hz_body_frame_specific_force_covering_the_image_span(exp):
    d = np.loadtxt(exp / "imu.csv", delimiter=",", skiprows=1); assert d.shape == (10 * (NF - 1) + 1, 7)
    assert np.all(np.diff(d[:, 0]) == 1e7) and abs(d[0, 0]) == 0 and d[-1, 0] == (NF - 1) * 1e8
    assert abs(np.median(d[:, 6]) + 9.8) < 3.0           # gravity shows up on body z (z down => about -9.8 specific force): the IMU is NOT gravity-free

@pytest.mark.contract
def test_gyro_in_csv_integrates_to_exported_ground_truth_rotation(exp):
    d = np.loadtxt(exp / "imu.csv", delimiter=",", skiprows=1); gt = np.loadtxt(exp / "gt_tum_imu.txt"); R = Rot.from_quat(gt[0, 4:8]).as_matrix()
    for j in range(len(d) - 1): R = R @ Rot.from_rotvec(d[j, 1:4] * 0.01).as_matrix()
    assert np.degrees(Rot.from_matrix(Rot.from_quat(gt[-1, 4:8]).as_matrix().T @ R).magnitude()) < 0.5

@pytest.mark.geometry
def test_T_cam_imu_is_consistent_with_the_two_exported_ground_truths(exp):
    Tci = np.array(ast.literal_eval(re.search(r"T_cam_imu: (\[\[.*\]\])", (exp / "kalibr_imucam_chain.yaml").read_text()).group(1)))
    gi, gc = np.loadtxt(exp / "gt_tum_imu.txt"), np.loadtxt(exp / "gt_tum_cam.txt")
    for k in (0, 30, NF - 1):
        Rwi, Rwc = Rot.from_quat(gi[k, 4:8]).as_matrix(), Rot.from_quat(gc[k, 4:8]).as_matrix()
        assert np.abs(Rwc - Rwi @ Tci[:3, :3].T).max() < 1e-6 and np.abs(gi[k, 1:4] - gc[k, 1:4]).max() < 1e-9   # R_wc = R_wi R_ci^T, no lever arm

@pytest.mark.imu
def test_noise_injection_is_deterministic_and_has_the_requested_density(imu):
    g, a = imu["gyro"], imu["acc"]; g1, a1 = N.corrupt(g, a, **N.PRESETS["consumer"], seed=1); g2, _ = N.corrupt(g, a, **N.PRESETS["consumer"], seed=1)
    assert np.array_equal(g1, g2)
    white = np.diff(g1[:, 0] - g[:, 0]) / np.sqrt(2)      # differencing removes most of the slow random walk
    assert abs(white.std() / (N.PRESETS["consumer"]["gyro_density"] * np.sqrt(100)) - 1) < 0.1
    assert np.array_equal(N.corrupt(g, a, seed=3)[0], g)  # 'none' is the identity

@pytest.mark.gpu
def test_repo_submodules_are_populated():
    if not (HERE.parent / "third_party/FoundationVIO").exists(): pytest.skip("third_party/FoundationVIO not cloned (see THIRD_PARTY.md)")
    d = HERE.parent / "third_party/FoundationVIO/models/depth-anything-3"; assert d.exists() and any(d.iterdir())

@pytest.mark.geometry
def test_exported_T_cam_imu_maps_body_frame_lidar_points_onto_the_depth_image(exp, seq):
    """binds the exported calibration to MEASUREMENT (the test above only checks internal consistency): LiDAR -> IMU/body frame -> exported T_cam_imu -> must hit the depth cloud"""
    from scipy.spatial import cKDTree
    Tci = np.array(ast.literal_eval(re.search(r"T_cam_imu: (\[\[.*\]\])", (exp / "kalibr_imucam_chain.yaml").read_text()).group(1)))
    k = 20; L = seq.lidar(k); body = L @ G.C0                       # B = C0^T L  ->  row form  L @ C0
    cam = body @ Tci[:3, :3].T + Tci[:3, 3]; m = (cam[:, 2] > 1) & (cam[:, 2] < 25) & (np.abs(cam[:, 0]) < cam[:, 2] * 0.95) & (np.abs(cam[:, 1]) < cam[:, 2] * 0.95)
    assert m.sum() > 300 and np.median(cKDTree(G.backproject_depth(seq.depth(k))[::5]).query(cam[m])[0]) < 0.06
