"""SG-ODOM v2 visualisation: shared data layer (reads only what sg_analysis / sg_videos already load; nothing is re-run).
Provides: palette, colour maps, Sim (time-interpolated state sampler at any display time), event lists, text constants (provenance, claims).
All quantitative values come from deliverables/evaluation.md / metrics.csv; this module only reshapes them."""
import sys, functools
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial.transform import Rotation as Rot, Slerp
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "common")); sys.path.insert(0, str(HERE))
import sg_videos as SV, sg_analysis as A
V2 = HERE / "deliverables/v2"; V2.mkdir(parents=True, exist_ok=True); (V2 / "figures").mkdir(exist_ok=True)
LOGS = ROOT / "runs/logs"; LOGS.mkdir(parents=True, exist_ok=True)
FEET = A.FEET
# ---- colour-blind-safe system (Okabe-Ito inspired). identity colours: GT white, gated blue, ungated orange. event colours: accept lime, reject magenta, waiting amber, swing slate.
HEX = dict(gt="#f1f5f9", on="#38bdf8", off="#fb923c", accept="#a3e635", reject="#e879f9", wait="#fbbf24", swing="#64748b", ink="#e5e9f0", dim="#94a3b8", bgtop="#10172b", bgbot="#2a3556")
rgb = lambda h: tuple(int(h[i:i + 2], 16) for i in (1, 3, 5)); frgb = lambda h: tuple(c / 255 for c in rgb(h))
PROV = [("PROVIDED", "simulator pose, twist, contact flag / wrench / foot position, joint q-qd-effort, IMU stream (synthetic, no noise)"),
        ("DERIVED", "FK link geometry (/tf_static offsets + joint q), reference foot velocity, error metrics, SE(3) alignment"),
        ("ESTIMATED", "SG-ODOM trajectory and velocity, GRF from J^T tau, gate decision"),
        ("UNAVAILABLE", "annotated contact labels, URDF / mesh, real IMU, 2nd trajectory, seeds")]
CLAIM = "Stability-gated contact updates (SG-ODOM, arXiv 2611.20710): accept a foot as contact only when its reconstructed ground-reaction force is above threshold and steady (|dF| <= 40 N for 20 samples = 50 ms)."
DISPLAY_NOTE = "30 fps display: 400 Hz robot state lerp/slerp-interpolated, estimate poses (log of the node) lerp-interpolated"
LEGS_NAME = {"LF": "left-front", "RF": "right-front", "LH": "left-hind", "RH": "right-hind"}

class Sim:
    """time-interpolated sampler. Times are the bag clock of the evaluation (seconds). One instance per process (cheap)."""
    def __init__(s):
        X = SV.ctx(); s.X = X; s.t = X.t; s.N = X.N; s.t0 = float(s.t[0]); s.t1 = float(s.t[-1]); s.dt = 0.0025
        s.slerp = Slerp(s.t[::4], X.Rb[::4])                                                   # base orientation (100 Hz knots are enough: lerp/slerp for display)
        s.Pm = {"Q": A.run(A.PAIRS["Q"][1])}; s.cls_q = s.Pm["Q"]["cls"]; s.grf_q = np.abs(s.Pm["Q"]["grf"]); s.onc_q = np.stack([A.gate_internals(s.grf_q[:, k], 110, 100)[1] for k in range(4)], 1)
        s.fk = X.fk; s.pos = X.pos; s.fl = X.fl; s.cls = X.cls; s.F = X.F; s.grf = X.grf; s.sp = X.sp; s.onc = X.onc; s.delta = X.delta; s.fw = X.c["foot_w"]; s.gz = X.gz
        s.err = {k: X.runs[k]["err400"] for k in ("on", "off")}; s.est = X.est; s.anch = X.anch
        s.efs = {k: X.runs[k]["efs"] for k in ("on", "off")}
        s.td = X.td.copy(); s.td["t_acc"] = s.td.t + s.td.delay_s
        # 10 Hz GT is only used for metrics; the 400 Hz provided simulator pose is what is drawn.
        # path distance, cumulative
        s.gt_cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(s.pos[::20], axis=0), axis=1))]
        s.err_anch = {k: np.linalg.norm(s.anch[k][0] - s.pos, axis=1) for k in ("on", "off")}
        for k in s.err_anch: s.err_anch[k][s.t < X.runs[k]["te"][0]] = np.nan
    def fi(s, T):
        x = (np.clip(T, s.t0, s.t1) - s.t0) / s.dt; i = int(min(np.floor(x), s.N - 2)); return i, float(x - i)
    def at(s, T):
        i, a = s.fi(T); L = lambda arr: arr[i] * (1 - a) + arr[i + 1] * a; j = i + (a > .5)
        return dict(T=T, i=j, pos=L(s.pos), R=s.slerp(np.clip(T, s.t[0], s.t[-4])).as_matrix(), legs=L(s.fk), foot_w=L(s.fw), F=L(s.F), grf=L(s.grf), sp=L(s.sp), cls=s.cls[j], flag=s.fl[j], onc=s.onc[j], delta=L(s.delta),
                    cls_q=s.cls_q[j], onc_q=s.onc_q[j], grf_q=L(s.grf_q), gz=float(L(s.gz)))
    def est_pos(s, key, T, anch=False):
        i, a = s.fi(T); P = (s.anch if anch else s.est)[key][0]; return P[i] * (1 - a) + P[i + 1] * a
    def idx(s, T): return int(np.clip(round((T - s.t0) / s.dt), 0, s.N - 1))
    def err_at(s, key, T, anch=False):
        e = (s.err_anch if anch else s.err)[key]; i, a = s.fi(T); return e[i] * (1 - a) + e[i + 1] * a

@functools.lru_cache(None)
def sim(): return Sim()

def moving_accepted(S):
    """episodes of the gate holding a foot while the reference foot speed > 0.5 m/s: (foot, t_start, n_samples, peak speed, peak force)"""
    out = []
    for k in range(4):
        m = S.cls[:, k] & (S.sp[:, k] > 0.5); d = np.diff(np.r_[0, m.astype(int), 0]); st, en = np.where(d == 1)[0], np.where(d == -1)[0]
        for a, b in zip(st, en): out.append((k, float(S.t[a]), int(b - a), float(S.sp[a:b, k].max()), float(S.F[a:b, k].max())))
    return out

def metrics():
    m = pd.read_csv(A.DEL / "metrics.csv").set_index("run"); return m
def trajectory_polyline(S, key, step=20, anch=False):
    """est/GT polylines on the 20 Hz grid"""
    P = S.pos if key == "gt" else (S.anch if anch else S.est)[key][0]; return S.t[::step], P[::step]
