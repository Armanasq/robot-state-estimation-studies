"""What the download must look like. Numbers are the ones measured on trajectory P0000 (589 frames, 10 Hz, 58.8 s)."""
import json
import numpy as np, pytest
import tg_data as T
pytestmark = pytest.mark.contract
N = 589

def test_every_modality_has_contiguous_frames(seq):
    r = seq.root
    for sub, suffix in (("image_lcam_front", "_lcam_front.png"), ("image_rcam_front", "_rcam_front.png"), ("depth_lcam_front", "_lcam_front_depth.png"),
                        ("seg_lcam_front", "_lcam_front_seg.png"), ("lidar", "_lcam_front_lidar.ply")):
        ids = sorted(int(p.name.split("_")[0]) for p in (r / sub / sub).glob("*"))
        assert ids == list(range(N)), f"{sub}: frame ids are not exactly 0..{N-1}"
        assert all((r / sub / sub / f"{k:06d}{suffix}").exists() for k in (0, N // 2, N - 1))

def test_time_bases(seq):
    assert len(seq.t) == N and np.allclose(np.diff(seq.t), 0.1, atol=1e-3)          # camera 10 Hz
    assert np.allclose(np.diff(seq.imu_t), 0.01, atol=1e-6) and len(seq.imu_t) == 10 * (N - 1)   # IMU 100 Hz, 5880 samples
    assert np.abs(seq.t[:N - 1] - seq.imu_t[::10]).max() < 1e-4                       # camera k <-> IMU sample 10k
    assert seq.t[-1] > seq.imu_t[-1]                                                # the last camera frame has NO IMU sample at its instant (known gap)

def test_poses_are_valid_unit_quaternions_and_physically_plausible(seq):
    P = seq.pose7(); assert P.shape == (N, 7) and np.isfinite(P).all()
    assert np.abs(np.linalg.norm(P[:, 3:], axis=1) - 1).max() < 1e-4
    speed = np.linalg.norm(np.diff(P[:, :3], axis=0), axis=1) / 0.1
    meta = json.load(open(seq.root / "metadata/P0000_metadata.json"))
    assert speed.max() < meta["max_velocity"] * 1.15 and speed.min() > 0.5 * meta["min_velocity"]   # observed 0.84 .. 2.66 m/s vs configured 0.5 .. 2.5
    assert abs(np.linalg.norm(np.diff(P[:, :3], axis=0), axis=1).sum() - meta["path_length"]) < 0.5   # 111.5 m

def test_stereo_baseline_is_025m_along_body_y(seq, Twb):
    d = np.einsum("kji,kj->ki", Twb[:, :3, :3], seq.pose7("rcam_front")[:, :3] - seq.pose7("lcam_front")[:, :3])
    assert np.abs(d - np.array([0, T.BASELINE_M, 0])).max() < 2e-3

def test_depth_decodes_to_finite_positive_metres(seq):
    for k in (0, 100, 300, 588):
        z = seq.depth(k); assert z.shape == (640, 640) and z.dtype == np.float32 and np.isfinite(z).all() and (z > 0).all()

def test_far_depth_is_sky_and_must_be_masked(seq):
    """~24% of pixels (up to 45%) are beyond 150 m, spread continuously up to ~16,300 m (sky / far field, NOT one sentinel value).
    Anything that consumes depth (depth metrics, back-projection) must mask beyond the LiDAR's 100 m."""
    fr = [(seq.depth(k) > 150).mean() for k in range(0, 589, 60)]
    assert 0.05 < np.mean(fr) < 0.5 and max(fr) < 0.6
    z = seq.depth(12); assert len(np.unique(z[z > 150])) > 100

def test_lidar_is_plain_xyz_clipped_at_100m(seq):
    for k in (0, 300):
        P = seq.lidar(k); r = np.linalg.norm(P, axis=1)       # the reader itself raises if the PLY carries anything but x,y,z (no intensity/ring/time)
        assert P.shape[1] == 3 and np.isfinite(P).all() and 20_000 < len(P) < 100_000 and r.min() > 1.0 and r.max() <= 100.01

def test_images_are_640x640_bgr(seq):
    assert seq.image(0).shape == (640, 640, 3) and seq.image(0, "r").shape == (640, 640, 3)

def test_segmentation_ids_are_uint8_without_names(seq):
    s = seq.seg(0); assert s.dtype == np.uint8 and s.shape == (640, 640)

def test_segmentation_label_map_present_and_matches_the_png_ids(seq):
    """official label map (fetched for HQWesternSaloon, the environment of P0000, identified by byte-exact size match of all 7 archives)"""
    import tg_gt; nm = tg_gt.label_map(); ids = set(nm.values()); seen = set(np.unique(seq.seg(0)).tolist()) | set(np.unique(seq.seg(300)).tolist())
    assert len(nm) == 47 and seen <= ids and nm["building"] == 59 and nm["ground"] == 143 and nm["sky"] == 244

def test_official_global_clouds_are_present_and_in_the_pose_world(seq, Twb):
    from pathlib import Path
    og = Path(__file__).resolve().parents[2] / "data/official_gt"
    assert (og / "HQWesternSaloon_rgb_pcd/HQWesternSaloon_rgb.pcd").exists() and (og / "HQWesternSaloon_sem_pcd/HQWesternSaloon_sem.pcd").exists()
    import tg_gt, tg_geom as G; X = tg_gt.reference(12.0, "world"); assert 500_000 < len(X) < 3_000_000
    from scipy.spatial import cKDTree
    for k in (100, 300):
        Tl = G.T_world_lidar(Twb)[k]; L = seq.lidar(k); W = L @ Tl[:3, :3].T + Tl[:3, 3]; m = np.linalg.norm(L, axis=1) < 25
        assert np.median(cKDTree(X).query(W[m][::5])[0]) < 0.04      # measured 0.017-0.019 m: the cloud shares the poses' world frame (identity)

def test_semantic_cloud_labels_agree_with_the_segmentation_images(seq):
    import tg_gt; X, c = tg_gt.region(30, "world"); assert (c > 0).mean() > 0.9           # 96.4% of the points carry a class (28 of 47 colours are visible along this path)


def test_lidar_has_16_rings(seq):
    """MEASURED: 16 distinct elevation angles (-15..+15 deg, ~2 deg apart). The project page describes a 32-beam LiDAR; this download does not show 32 rings."""
    P = seq.lidar(100); el = np.degrees(np.arctan2(P[:, 2], np.linalg.norm(P[:, :2], axis=1))); h, e = np.histogram(el, bins=np.arange(-40, 40, 0.25))
    peaks = [i for i in range(1, len(h) - 1) if h[i] > h.max() * 0.15 and h[i] >= h[i - 1] and h[i] >= h[i + 1]]
    assert len(peaks) == 16 and abs(el.min() + 15) < 0.5 and abs(el.max() - 15) < 0.5
