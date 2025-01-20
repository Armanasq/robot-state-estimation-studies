"""Reference baselines on P0000 (589 frames, 111.5 m). Thresholds are regression bounds around MEASURED values, not quality targets."""
from pathlib import Path
import numpy as np, pytest
import tg_geom as G, tg_metrics as M
pytestmark = pytest.mark.baseline
RUNS = Path(__file__).resolve().parents[1] / "runs"

def _need(f):
    if not f.exists(): pytest.skip(f"missing {f.relative_to(RUNS.parent)}: run the baseline script first")
    return f

# ---------------- KISS-ICP (pip kiss-icp 1.3.0, LiDAR only, no deskew: the PLYs carry no per-point time)
def test_kiss_icp_default_range_tracks_in_rotation_and_scale(gt_lidar):
    K = np.load(_need(RUNS / "kiss_r100.npy")); a = M.ate(K, gt_lidar)
    assert np.median(M.rot_error_deg(K, gt_lidar)) < 5.0            # measured 2.6 deg
    assert 1.05 < a["sim3_scale"] < 1.25 and a["path_ratio"] < 1.5  # measured 1.127 and 1.286: over-estimates translation, jitter on 0.19 m steps
    assert a["anchored"] < 6.0                                      # measured 4.19 m over 111.5 m (3.8%)

def test_known_failure_kiss_icp_small_range_setting(gt_lidar):
    """CHARACTERISATION: max_range=30 (voxel 0.3 m, the 'indoor' tuning one would try first) breaks tracking: 45 deg median rotation error."""
    K = np.load(_need(RUNS / "kiss_r30.npy")); assert np.median(M.rot_error_deg(K, gt_lidar)) > 20.0

# ---------------- ORB-SLAM3 stereo (front pair, 640x640, 90 deg, b=0.25 m)
def _orb_segments(Twb):
    f = _need(RUNS / "orb/orb_frames.txt"); fr = []
    for l in open(f):
        t = l.split()
        if l[0] == "F": fr.append((int(t[2]), np.linalg.inv(np.vstack([np.array(t[5:17], float).reshape(3, 4), [0, 0, 0, 1]]))[:3, 3]))
    st = np.array([s for s, _ in fr]); ok = st == 2; idx = np.arange(len(fr))
    return ok.mean(), [r for r in np.split(idx[ok], np.where(np.diff(idx[ok]) > 1)[0] + 1) if len(r) >= 30], np.array([p for _, p in fr])

def test_orb_slam3_loses_tracking_on_this_trajectory(Twb):
    """CHARACTERISATION (measured: 66.7% of frames tracked, 5 re-initialisations, longest unbroken run 91 frames): not a continuous pose source here."""
    frac, segs, _ = _orb_segments(Twb); assert 0.5 < frac < 0.8 and max(len(s) for s in segs) < 150

def test_orb_slam3_good_segments_are_accurate_and_metric(Twb):
    _, segs, P = _orb_segments(Twb); g = Twb[:, :3, 3]; good = 0; bad = 0
    for r in segs:
        s, R, t = M.umeyama(P[r], g[r]); sc, _, _ = M.umeyama(P[r], g[r], True); e = np.sqrt(((P[r] @ R.T + t - g[r]) ** 2).sum(1).mean())
        good += (e < 0.3 and abs(sc - 1) < 0.07); bad += (sc < 0.85)
    assert good >= 3          # measured: 4 segments with ATE 0.05-0.26 m and scale 0.94-1.01
    assert bad >= 1           # measured: segments with scale 0.54 and 0.80 although tracking reported OK
