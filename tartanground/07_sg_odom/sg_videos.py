"""SG-ODOM research videos (bespoke).   python3 sg_videos.py <demo|gt_comparison|ablation|failure_cases> [--frames a:b] [--workers N] -> deliverables/<name>.mp4
demo            the gate in action: ANYmal schematic (from /tf_static link offsets + provided joint angles; NOT a mesh) walks the trajectory; feet coloured by the gate decision, ground-reaction force,
                accepted correction events, footprints; foot-contact timeline (flag + force + gate); the gate's stability measure vs its threshold; foot speed in the contact set; drift of both arms.
gt_comparison   estimate vs the simulator ground truth (SE(3)-aligned): ghosts of both arms next to the GT robot, error vectors, drift over time and distance, orientation error, and the
                estimated foot velocity of each arm against the reference foot velocity (provided twist + kinematics).
ablation        gate ON vs OFF side by side (same data, same code, one parameter), configurations P/Q/R, and what the gate removes (contact-sample decomposition).
failure_cases   (1) true stance rejected by the gate (2) a moving foot accepted (3) both arms drift: stationary start (4) the start-up problems (all-feet condition, native bias estimate).
Frames are rendered in parallel chunks (fork) and encoded to H.264 yuv420p 1920x1080 at 10 fps.
Provenance on every panel: GT = simulator pose/twist/contact flag/force/joints (PROVIDED); foot kinematics DERIVED; SG-ODOM trajectory, GRF and gate decision ESTIMATED."""
import sys, os, subprocess, time, multiprocessing as mp
from pathlib import Path
import numpy as np, pandas as pd, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d
from scipy.spatial.transform import Rotation as Rot, Slerp
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "common")); sys.path.insert(0, str(Path(__file__).resolve().parent))
import tg_video as V, sg_analysis as A
from PIL import Image, ImageDraw
W, H = 1920, 1080; F, FB = V.F, V.FB; DEL = A.DEL; LOGS = A.RUNS.parent / "logs"
# dark video palette
BG = "#0d1017"; GRN = "#4ade80"; RED = "#f87171"; BLU = "#60a5fa"; ORG = "#fb923c"; YEL = "#facc15"; GRY = "#8b93a3"; WHT = "#f1f1f1"; CYA = "#22d3ee"
rgb = lambda h: tuple(int(h[i:i + 2], 16) for i in (1, 3, 5)); frgb = lambda h: tuple(c / 255 for c in rgb(h))
plt.rcParams.update({"axes.facecolor": BG, "figure.facecolor": "#0a0c12", "axes.edgecolor": "#444", "text.color": "#ddd", "axes.labelcolor": "#bbb", "xtick.color": "#aaa", "ytick.color": "#aaa", "font.size": 9, "grid.color": "#2a2e38", "axes.grid": True, "grid.linewidth": 0.5})

# ================================================================= data context
class Ctx:
    def __init__(s):
        c = A.common(); s.c = c; s.t = c["t"]; s.N = len(s.t); s.dt = 0.0025; s.Rb = c["Rb"]; s.pos = c["pos"]; s.sp = c["speed"]; s.fl = np.stack([A.run(A.MAIN["off"])["flag"][:, k] for k in range(4)], 1)
        s.runs = {k: A.run(v) for k, v in A.MAIN.items()}; s.on, s.off = s.runs["on"], s.runs["off"]; s.cls = s.on["cls"]; s.grf = np.abs(s.on["grf"]); s.F = np.abs(c["wrench"][..., 2])
        s.delta = np.vstack([np.zeros((1, 4)), np.abs(np.diff(s.grf, axis=0))])                                   # |dF| between consecutive 400 Hz samples = the gate's stability measure
        s.onc = np.stack([A.gate_internals(s.grf[:, k], 95, 85)[1] for k in range(4)], 1)                          # dwell counter (samples)
        s.thr = (95.0, 85.0, 40.0, 20)                                                                              # on, off, max delta, on samples (P configuration)
        s.fk = A.fk_legs()                                                                                          # leg joint points from tf_static + q
        z = s.c["foot_w"][..., 2].min(1); s.gz = uniform_filter1d(z, 800) - 0.0                                       # local ground height: smoothed lowest FK foot
        yaw = np.unwrap(s.Rb.as_euler("zyx")[:, 0]); s.yaw_s = uniform_filter1d(yaw, 600)                           # camera heading, 1.5 s boxcar (deterministic in the frame index)
        s.est = {}                                                                                                  # aligned estimate poses on the 400 Hz grid, GT world frame
        for k, r in s.runs.items():
            tt = np.clip(s.t, r["te"][0], r["te"][-1]); p = np.stack([np.interp(tt, r["te"], r["pe"][:, q]) for q in range(3)], 1) @ r["Ra"].T + r["ta"]; Rr = Rot.from_matrix(r["Ra"]) * Slerp(r["te"], r["Re"])(tt)
            s.est[k] = (p, Rr); r["err400"] = np.linalg.norm(p - s.pos, axis=1); r["err400"][s.t < r["te"][0]] = np.nan
            r["efs"] = A.est_foot_speed(r)
            tr = r["tr"]; u = tr[tr.kind.isin(["touchdown_contact", "periodic_contact"])]; r["ut"] = u.timestamp_s.values; r["uk"] = u.kind.values; ix = np.clip(np.searchsorted(s.t, r["ut"]), 0, s.N - 1)
            r["ufeet"] = (r["flag"][ix] != 0) if k == "off" else r["cls"][ix]
            r["rot400"] = np.degrees((s.Rb.inv() * Rr).magnitude()); r["rot400"][s.t < r["te"][0]] = np.nan; ve = np.stack([np.interp(tt, r["te"], r["ve"][:, q]) for q in range(3)], 1); r["vbody"] = Slerp(r["te"], r["Re"])(tt).inv().apply(ve); r["vbody"][s.t < r["te"][0]] = np.nan
            ix = np.clip(np.searchsorted(s.t, r["ut"]), 0, s.N - 1); r["cum_mv"] = np.cumsum(((s.sp[ix] > A.MOVING) & r["ufeet"]).sum(1)); r["cum_meas"] = np.cumsum(r["ufeet"].sum(1)); r["path_cum"] = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[::20], axis=0), axis=1))]
        s.gt_cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(s.pos[::20], axis=0), axis=1))]
        s.anch = {}                                                                                                 # start-anchored estimates: GT start pose + (est displacement rotated by the alignment), no whole-run fit
        for k, r in s.runs.items(): p, Rr = s.est[k]; tt = np.clip(s.t, r["te"][0], r["te"][-1]); d = np.stack([np.interp(tt, r["te"], r["pe"][:, q]) for q in range(3)], 1); s.anch[k] = (s.pos[s.idx(r["te"][0])] + (d - r["pe"][0]) @ r["Ra"].T, Rr)
        s.td = A.touchdowns(s.on); s.td["acc_t"] = s.td.t + s.td.delay_s
        # foot speed (max over the arm's own contact set)
        s.smax_off = np.where((s.fl != 0).any(1), np.where(s.fl != 0, s.sp, 0).max(1), np.nan); s.smax_on = np.where(s.cls.any(1), np.where(s.cls, s.sp, 0).max(1), np.nan)
    def idx(s, T): return int(np.clip(round((T - s.t[0]) / s.dt), 0, s.N - 1))
CTX = None
def ctx():
    global CTX
    if CTX is None: CTX = Ctx()
    return CTX

# ================================================================= geometry: robot schematic from tf_static + joints
def tube(p0, p1, r, n=8):
    d = p1 - p0; L = np.linalg.norm(d); z = d / max(L, 1e-9); a = np.array([1., 0, 0]) if abs(z[0]) < .9 else np.array([0, 1., 0]); x = np.cross(z, a); x /= np.linalg.norm(x); y = np.cross(z, x)
    an = np.linspace(0, 2 * np.pi, n, endpoint=False); ring = np.outer(np.cos(an), x) + np.outer(np.sin(an), y); Vv = np.vstack([p0 + r * ring, p1 + r * ring]); Ff = []
    for i in range(n): j = (i + 1) % n; Ff += [[i, n + i, j], [j, n + i, n + j]]
    return Vv, np.array(Ff)
def box(c, Rm, h):
    Vv, Ff = [], []; sg = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float)
    for q in ([0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [0, 4, 7, 3]):
        n = len(Vv); Vv += [c + Rm @ (sg[i] * h) for i in q]; Ff += [[n, n + 1, n + 2], [n, n + 2, n + 3]]
    return np.array(Vv), np.array(Ff)
BODY_H = np.array([0.409, 0.14, 0.085]); BODY_C = np.array([0.0, 0.0, 0.055])      # schematic extents (front/rear face at x = +-0.409 from /tf_static; width/height chosen)
def robot_mesh(Rm, p, legs, tint=1.0):
    """schematic ANYmal: body box + three tubes per leg, from the base pose and the leg joint points (base frame)"""
    Vs, Fs, Cs = [], [], []
    def add(v, f, col): Fs.append(f + sum(len(x) for x in Vs)); Vs.append(v); Cs.append(np.tile(col, (len(v), 1)))
    v, f = box(BODY_C, np.eye(3), BODY_H); add(v, f, np.array([0.30, 0.33, 0.42]) * tint)
    v, f = box(np.array([0.0, 0, 0.17]), np.eye(3), np.array([0.2, 0.1, 0.03])); add(v, f, np.array([0.2, 0.55, 0.9]) * tint)           # top hatch marker (heading: it is at the front half)
    for k in range(4):
        haa, hfe, kfe, ft = legs[k]
        for (a, b, r, col) in ((haa, hfe, 0.055, [.55, .58, .65]), (hfe, kfe, 0.04, [.75, .78, .85]), (kfe, ft, 0.03, [.85, .87, .92])): v, f = tube(a, b, r); add(v, f, np.array(col) * tint)
    Vv = np.vstack(Vs) @ Rm.T + p; return Vv, np.vstack(Fs), np.vstack(Cs)
def ghost_lines(Rm, p, legs):
    s = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float); cr = (s * BODY_H + BODY_C) @ Rm.T + p; ed = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    A_ = [cr[a] for a, b in ed]; B_ = [cr[b] for a, b in ed]
    for k in range(4): hf = legs[k]; A_ += [hf[0] @ Rm.T + p, hf[1] @ Rm.T + p, hf[2] @ Rm.T + p]; B_ += [hf[1] @ Rm.T + p, hf[2] @ Rm.T + p, hf[3] @ Rm.T + p]
    return np.array(A_), np.array(B_)
def ring(p, r, n=20): a = np.linspace(0, 2 * np.pi, n + 1); return p + r * np.stack([np.cos(a), np.sin(a), 0 * a], 1)

_SC = {}
def scene(w, h):
    if (w, h) not in _SC:
        old = V.R3; V.R3 = (0, 0, w, h); S = V.Scene3D(); V.R3 = old; p0, l0, ln0 = S.points, S.path, S.lines      # Filament aborts on geometry with an empty bounding box: pad / skip degenerate inputs
        def points(name, P, color, size=2.0): P = np.asarray(P, float); P = np.vstack([P, P[:1] + [0, 0, 2e-3]]) if len(P) == 1 else P; p0(name, P, color, size)
        def path(name, P, color, width=6.0):
            P = np.asarray(P, float)
            if len(P) > 1 and np.ptp(P, axis=0).max() > 1e-4: l0(name, P, color, width)
        def lines(name, A_, B_, color, width=3.0):
            A_, B_ = np.asarray(A_, float), np.asarray(B_, float)
            if len(A_) and np.abs(B_ - A_).max() > 1e-4: ln0(name, A_, B_, color, width)
        S.points, S.path, S.lines = points, path, lines; _SC[(w, h)] = S
    return _SC[(w, h)]

def draw_robot(S, X, i, legs_color=1.0, name="robot", feet_cols=None, ghosts=(), forces=True, foot_r=0.045, est=None):
    """GT-pose robot at 400 Hz sample i with foot spheres coloured by (feet_cols: list of rgb), GRF lines, ghost wireframes (list of (key, rgb))"""
    Rm = X.Rb[i].as_matrix(); p = X.pos[i]; legs = X.fk[i]; Vv, Ff, Cc = robot_mesh(Rm, p, legs, legs_color); S.mesh(name, Vv, Ff, Cc)
    for k in range(4):
        fp = legs[k][3] @ Rm.T + p; S.sphere(f"{name}_foot{k}", fp, foot_r, feet_cols[k] if feet_cols else (.8, .8, .8))
        if forces and X.F[i, k] > 15: S.lines(f"{name}_f{k}", fp[None], (fp + np.array([0, 0, 0.0014 * X.F[i, k]]))[None], (1, 1, .55), 5.0)
    for gk, col in ghosts:
        pe, Re = (est or X.est)[gk]; a, b = ghost_lines(Re[i].as_matrix(), pe[i], legs); S.lines(f"{name}_ghost_{gk}", a, b, col, 3.0)
def chase(X, i, back=3.0, side=1.9, up=1.15, look=(0.5, 0.0, -0.3)):
    yaw = X.yaw_s[i]; f = np.array([np.cos(yaw), np.sin(yaw), 0]); l = np.array([-np.sin(yaw), np.cos(yaw), 0]); p = X.pos[i]
    return p - back * f + side * l + np.array([0, 0, up]), p + look[0] * f + np.array([0, 0, look[2]])
def ground(S, X, i, half=9, step=1.0):
    p = X.pos[i]; S.grid(np.round(p[0]), np.round(p[1]), X.gz[i] - 0.02, half, step)
def trails(S, X, i, back_s=6.0, keys=("gt", "on", "off"), lift=0.015, est=None):
    j0 = max(0, i - int(back_s / X.dt)); sl = slice(j0, i + 1, 20); z = X.gz[i] + lift
    for k, col in (("gt", [1, 1, 1]), ("on", frgb(GRN)), ("off", frgb(RED))):
        if k not in keys: continue
        P = (X.pos if k == "gt" else (est or X.est)[k][0])[sl].copy(); P[:, 2] = z + (0.012 if k == "on" else 0.006 if k == "off" else 0.0); S.path("tr_" + k, P, col, 6.0 if k == "gt" else 5.0)

# ================================================================= matplotlib panels (pixel-exact figures)
class Fig:
    def __init__(s, w, h, rects):
        s.w, s.h = w, h; s.fig = plt.figure(figsize=(w / 100, h / 100), dpi=100); s.ax = [s.fig.add_axes((x / w, 1 - (y + hh) / h, ww / w, hh / h)) for (x, y, ww, hh) in rects]
    def clear(s):
        for a in s.ax: a.clear(); a.grid(True)
        return s.ax
    def bgr(s): return V.fig_to_bgr(s.fig)
_FIGS = {}
def fig(key, w, h, rects):
    if key not in _FIGS: _FIGS[key] = Fig(w, h, rects)
    return _FIGS[key]

def bands(ax, t, m, y0, y1, color, alpha=0.9):
    d = np.diff(np.r_[0, m.astype(int), 0]); s_, e_ = np.where(d == 1)[0], np.where(d == -1)[0]
    for a, b in zip(s_, e_): ax.add_patch(plt.Rectangle((t[a], y0), t[min(b, len(t) - 1)] - t[a], y1 - y0, fc=color, ec="none", alpha=alpha))

def header(cv, title, sub, legend=()):
    pil = Image.fromarray(cv[:, :, ::-1]); d = ImageDraw.Draw(pil); d.rectangle([0, 0, W, 64], fill=(8, 9, 14)); d.text((18, 8), title, font=FB[24], fill=(240, 240, 240)); d.text((18, 42), sub, font=F[13], fill=(160, 165, 175)); x = W - 14
    for name, c in reversed(legend): x -= int(d.textlength(name, font=F[15])) + 34; d.rectangle([x, 22, x + 20, 30], fill=rgb(c)); d.text((x + 26, 16), name, font=F[15], fill=(225, 225, 225))
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
def labels(cv, items):
    pil = Image.fromarray(cv[:, :, ::-1]); d = ImageDraw.Draw(pil)
    for (x, y, s_, f, c) in items:
        if isinstance(c, str): c = rgb(c)
        d.text((x, y), s_, font=f, fill=c)
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
def dim(cv, x0, y0, x1, y1, f=0.25): cv[y0:y1, x0:x1] = (cv[y0:y1, x0:x1] * f).astype(np.uint8)
def canvas(): return np.full((H, W, 3), (14, 12, 10), np.uint8)
def put(cv, im, x, y): h, w = im.shape[:2]; cv[y:y + h, x:x + w] = im
def foot_cols(X, i, cls_arr, flag_arr):
    out = []
    for k in range(4):
        if cls_arr[i, k]: out.append(frgb(GRN))
        elif flag_arr[i, k] != 0: out.append(frgb(ORG))
        else: out.append((0.45, 0.47, 0.52))
    return out

# ================================================================= shared scene / panels
def scene_frame(X, i, cols, ghosts=(("on", frgb(GRN)), ("off", frgb(RED))), trail_keys=("gt", "on", "off"), est=None, cam=None, whisk=None, T=None, foot_fp=True, rings=True, w=1100, h=600, half=9, name="robot", ring_arm="on", fp_cut=12.0):
    S = scene(w, h); S.clear(); ground(S, X, i, half); trails(S, X, i, 6.0, trail_keys, est=est)
    if foot_fp and T is not None:
        td = X.td[(X.td.t <= T) & (X.td.t > T - fp_cut)]
        for nm, d, col in (("fp_ok", td[td.accepted], frgb(GRN)), ("fp_bad", td[~td.accepted], frgb(RED))):
            if len(d):
                P = np.array([X.c["pos_odom"][int(a) + (int(np.ceil(dl / X.dt)) if np.isfinite(dl) else 0), kk] for a, kk, dl in zip(d.i0, d.k, d.delay_s)]); P[:, 2] = X.gz[i] + 0.02; S.points(nm, P, col, 11.0 if nm == "fp_ok" else 15.0)
    draw_robot(S, X, i, 1.0, feet_cols=cols, ghosts=ghosts, name=name, est=est)
    if whisk:                                                                                          # error whiskers between GT and the aligned estimate (last 6 s, every 0.5 s)
        for key, col in whisk:
            ii = np.arange(max(0, i - 2400), i + 1, 200); A_ = X.pos[ii].copy(); B_ = X.est[key][0][ii].copy(); A_[:, 2] = B_[:, 2] = X.gz[i] + 0.03; S.lines("wh_" + key, A_, B_, col, 3.0)
    if rings and T is not None:
        u = X.runs[ring_arm]["ut"]; j = np.searchsorted(u, T)
        if j > 0 and T - u[j - 1] < 0.2:
            for q in range(4):
                if X.runs[ring_arm]["ufeet"][j - 1][q]: S.path(f"ring{q}", ring(X.fk[i][q][3] @ X.Rb[i].as_matrix().T + X.pos[i] + np.array([0, 0, 0.01]), 0.16), frgb(CYA), 6.0)
    eye, ctr = chase(X, i, **(cam or {})); return S.render(eye, ctr)
def arm_cols(X, i, arm):
    """foot colours for an arm's own contact set: green = used and (reference) stationary, red = used while the reference foot speed > 0.1 m/s, grey = not used"""
    st = (X.fl[i] != 0) if arm == "off" else X.cls[i]; return [(frgb(RED) if X.sp[i, k] > A.MOVING else frgb(GRN)) if st[k] else (0.45, 0.47, 0.52) for k in range(4)]
def foot_axes(axs, X, T, win, feet, cls_arr, grf_arr, thr, lo=0, hi=450):
    ia, ib = X.idx(T - win[0]), min(X.N, X.idx(T + win[1]) + 1); tt = X.t[ia:ib]
    for a, q in zip(axs, feet):
        fq = X.fl[ia:ib, q]; bands(a, tt, fq == 1, 0, hi, BLU, .30); bands(a, tt, fq == 2, 0, hi, ORG, .30); a.plot(tt, X.F[ia:ib, q], color=GRY, lw=.7); a.plot(tt, grf_arr[ia:ib, q], color=WHT, lw=1.0); bands(a, tt, cls_arr[ia:ib, q], hi * .91, hi, GRN, 1.0)
        a.axhline(thr[0], color=YEL, ls="--", lw=1); a.axhline(thr[1], color=YEL, ls=":", lw=1); a.axvline(T, color=YEL, lw=1.2); a.set_xlim(T - win[0], T + win[1]); a.set_ylim(lo, hi); a.set_ylabel(f"{A.FEET[q]}  F (N)", fontsize=8)
def speed_axes(a, X, T, win, feet, cols, ymax=1.2):
    ia, ib = X.idx(T - win[0]), min(X.N, X.idx(T + win[1]) + 1); tt = X.t[ia:ib]
    for q, c in zip(feet, cols): a.plot(tt, X.sp[ia:ib, q], color=c, lw=1.1, label=f"{A.FEET[q]} reference foot speed")
    a.axhline(A.MOVING, color=YEL, ls="--", lw=1); a.axvline(T, color=YEL, lw=1.2); a.set_xlim(T - win[0], T + win[1]); a.set_ylim(0, ymax); a.set_ylabel("m/s", fontsize=8); a.legend(fontsize=7, loc="upper left", framealpha=.3)

# ================================================================= video 1: demo
class Demo:
    name = "demo"; speed = 1.5
    def __init__(s): ctx(); s.T0 = 16.92; s.T1 = 146.1; s.n = int((s.T1 - s.T0) / (s.speed / 10))
    def T(s, k): return s.T0 + k * s.speed / 10
    def frame(s, k):
        X = ctx(); T = s.T(k); i = X.idx(T); cv = canvas()
        cv[64:664, :1100] = scene_frame(X, i, foot_cols(X, i, X.cls, X.fl), T=T, cam=dict(back=2.5, side=1.6, up=0.95))
        ia, ib = max(0, i - 1600), min(X.N, i + 100); tt = X.t[ia:ib]; f1 = fig("tl", 820, 300, [(70, 30 + q * 66, 738, 56) for q in range(4)]); axs = f1.clear()
        for q, a in enumerate(axs):
            fq = X.fl[ia:ib, q]; bands(a, tt, fq == 1, 0, 450, BLU, .35); bands(a, tt, fq == 2, 0, 450, ORG, .35); a.plot(tt, X.F[ia:ib, q], color=WHT, lw=.8); bands(a, tt, X.cls[ia:ib, q], 410, 450, GRN, 1.0)
            a.axvline(T, color=YEL, lw=1.2); a.set_xlim(T - 4, T + .25); a.set_ylim(0, 450); a.set_ylabel(A.FEET[q], rotation=0, labelpad=14, fontsize=10); a.tick_params(labelsize=7)
            if q < 3: a.set_xticklabels([])
        axs[0].set_title("foot contacts: robot flag (blue closed, orange slipping), measured |Fz| N (white), gate accepts (green bar)", fontsize=8.5); put(cv, f1.bgr(), 1100, 64)
        tdp = X.td[X.td.t <= T]; q = int(tdp.k.iloc[-1]) if len(tdp) else 0; ia2, ib2 = max(0, i - 600), min(X.N, i + 80); t2 = X.t[ia2:ib2]
        f2 = fig("gs", 820, 300, [(52, 30, 750, 92), (52, 128, 750, 70), (52, 204, 750, 70)]); a1, a2, a3 = f2.clear()
        a1.plot(t2, X.F[ia2:ib2, q], color=GRY, lw=.7, label="measured |Fz| (simulator)"); a1.plot(t2, X.grf[ia2:ib2, q], color=BLU, lw=1.2, label="gate input: GRF from J^T tau"); a1.axhline(X.thr[0], color=YEL, ls="--", lw=1); a1.axhline(X.thr[1], color=YEL, ls=":", lw=1); bands(a1, t2, X.cls[ia2:ib2, q], 0, 400, GRN, .22)
        a1.set_ylim(0, 400); a1.set_xlim(T - 1.5, T + .2); a1.legend(loc="upper left", fontsize=7, framealpha=.3); a1.set_title(f"gate signals, {A.FEET[q]} foot: on/off thresholds {X.thr[0]:.0f}/{X.thr[1]:.0f} N (dashed/dotted), accepted contact shaded green", fontsize=8.5); a1.set_xticklabels([])
        a2.plot(t2, X.delta[ia2:ib2, q], color=RED, lw=.9); a2.axhline(X.thr[2], color=YEL, ls="--", lw=1); a2.set_ylim(0, 100); a2.set_xlim(T - 1.5, T + .2); a2.set_ylabel("|dF| (N)\nstability", fontsize=8); a2.set_xticklabels([])
        a3.fill_between(t2, 0, X.onc[ia2:ib2, q], color=CYA, alpha=.7, step="post"); a3.axhline(X.thr[3], color=YEL, ls="--", lw=1); a3.set_ylim(0, 24); a3.set_xlim(T - 1.5, T + .2); a3.set_ylabel("dwell\n(samples)", fontsize=8)
        for aa in (a1, a2, a3): aa.axvline(T, color=WHT, lw=1)
        for r_ in X.td[(X.td.k == q) & (X.td.t > T - 1.5) & (X.td.t < T + .2)].itertuples():
            if r_.accepted: a1.plot(r_.acc_t, 20, "^", color=GRN, ms=8); a1.axvline(r_.t, color=ORG, lw=.7, alpha=.7)
            else: a1.plot(r_.t, 20, "x", color=RED, ms=9, mew=2)
        a3.set_xlabel("t (s)   triangle = accepted touchdown correction, orange line = robot's own touchdown flag, x = touchdown rejected", fontsize=7.5); put(cv, f2.bgr(), 1100, 364)
        f3 = fig("bt", W, 416, [(60, 44, 540, 310), (690, 44, 560, 310), (1340, 44, 180, 310)]); b1, b2, b3 = f3.clear(); tn = X.t[:i + 1][::40]
        for key, col, lab in (("off", RED, "ungated (robot flag)"), ("on", GRN, "gated")): b1.plot(tn, X.runs[key]["err400"][:i + 1][::40], color=col, lw=1.5, label=lab)
        b1.axvline(T, color=YEL, lw=1); b1.set_xlim(16.92, 146.1); b1.set_ylim(0, 3.4); b1.set_xlabel("t (s)"); b1.set_ylabel("position error to GT (m)"); b1.legend(fontsize=8, loc="upper right"); b1.set_title("drift of the two arms, error up to now\n(SE(3) fit over the whole run, scale fixed)", fontsize=9)
        ia3 = max(0, i - 2400); tm = X.t[ia3:i + 1]; b2.plot(tm, X.smax_off[ia3:i + 1], color=RED, lw=.8, label="fastest foot in the flagged contact set"); b2.plot(tm, X.smax_on[ia3:i + 1], color=GRN, lw=.8, label="fastest foot in the gated contact set"); b2.axhline(A.MOVING, color=YEL, ls="--", lw=1)
        b2.set_ylim(0, 1.2); b2.set_xlim(T - 6, T + .1); b2.set_xlabel("t (s)"); b2.set_ylabel("reference foot speed (m/s)"); b2.legend(fontsize=7.5, loc="upper left"); b2.set_title("foot velocity during contact should be ~0\n(reference: provided twist + joint kinematics)", fontsize=9)
        nu = {k_: int(np.searchsorted(X.runs[k_]["ut"], T)) for k_ in ("on", "off")}; mu = {k_: int(X.runs[k_]["cum_meas"][nu[k_] - 1]) if nu[k_] else 0 for k_ in nu}; mv = {k_: int(X.runs[k_]["cum_mv"][nu[k_] - 1]) if nu[k_] else 0 for k_ in nu}
        b3.bar([0, 1], [mu["off"], mu["on"]], color=[RED, GRN], width=.6); b3.bar([0, 1], [mv["off"], mv["on"]], color=YEL, width=.6); b3.set_xticks([0, 1]); b3.set_xticklabels(["ungated", "gated"], fontsize=8); b3.set_ylim(0, 4600); b3.set_title("foot-contact measurements\nused (yellow: foot > 0.1 m/s)", fontsize=8.5)
        put(cv, f3.bgr(), 0, 664); n_acc, n_all = td_acc(X, T); e_on = X.on["err400"][i]; e_off = X.off["err400"][i]
        cv = header(cv, "SG-ODOM: stability-gated contact updates for legged state estimation", "TartanGround Data_anymal Downtown/P2000 · ANYmal, 400 Hz proprioception · invariant EKF, gate ON vs OFF (config P) · replay 1.5x", [("GT (simulator)", "#ffffff"), ("gated", GRN), ("ungated", RED), ("flag says contact, gate rejects", ORG)])
        dim(cv, 0, 596, 1100, 664); cv = labels(cv, [(14, 600, "Robot = schematic from /tf_static offsets + provided joint angles (not a mesh), at the simulator pose.", F[13], "#c9ced8"),
            (14, 620, "Wireframes = SE(3)-aligned estimates (green gated, red ungated). Cyan ring = correction applied. Squares = footprints.", F[13], "#c9ced8"),
            (14, 640, "Feet: green = gate accepts, orange = flag says contact but gate rejects, grey = swing. Footprints: green accepted, red rejected.", F[13], "#c9ced8"),
            (1560, 680, f"t = {T - 16.92:5.1f} s of 129.2 s", FB[15], WHT), (1560, 712, f"touchdowns measured {n_all}, gate accepted {n_acc}", F[13], "#dddddd"), (1560, 736, f"updates so far  ungated {nu['off']}  gated {nu['on']}", F[13], "#dddddd"),
            (1560, 760, f"error now  ungated {e_off:.2f} m  gated {e_on:.2f} m" if np.isfinite(e_on) else "error now: warming up", F[13], "#dddddd"), (1560, 790, f"focus foot (gate panel): {A.FEET[q]}", F[13], YEL),
            (1560, 836, "Provenance", F[13], "#9aa2b1"), (1560, 856, "PROVIDED: flag, force, joints, pose", F[13], "#9aa2b1"), (1560, 876, "DERIVED: foot kinematics, foot speed", F[13], "#9aa2b1"), (1560, 896, "ESTIMATED: trajectory, GRF, gate decision", F[13], "#9aa2b1"),
            (1560, 926, "Both arms read the simulator orientation:", F[13], "#9aa2b1"), (1560, 946, "absolute accuracy is optimistic.", F[13], "#9aa2b1"), (1560, 976, "One trajectory, deterministic, invariant EKF only.", F[13], "#9aa2b1")])
        return cv
def td_acc(X, T): d = X.td[X.td.t <= T]; return int(d.accepted.sum()), len(d)

# ================================================================= video 2: gt_comparison
class GtComp:
    name = "gt_comparison"; speed = 1.5
    def __init__(s): ctx(); s.T0 = 16.92; s.T1 = 146.1; s.n = int((s.T1 - s.T0) / (s.speed / 10))
    def T(s, k): return s.T0 + k * s.speed / 10
    def frame(s, k):
        X = ctx(); T = s.T(k); i = X.idx(T); cv = canvas(); on, off = X.runs["on"], X.runs["off"]
        cv[64:664, :1100] = scene_frame(X, i, foot_cols(X, i, X.cls, X.fl), T=T, cam=dict(back=3.0, side=2.2, up=1.3), whisk=(("on", frgb(GRN)), ("off", frgb(RED))), foot_fp=False, rings=False)
        # plan view of the whole trajectory with error vectors x10
        f1 = fig("plan", 820, 300, [(48, 28, 760, 250)]); a, = f1.clear(); a.plot(X.pos[::400, 0], X.pos[::400, 1], color=WHT, lw=2.2, label="GT (simulator pose)")
        for key, col in (("off", RED), ("on", GRN)):
            p = X.est[key][0]; a.plot(p[:i + 1:400, 0], p[:i + 1:400, 1], color=col, lw=1.2, label=("ungated" if key == "off" else "gated"))
            ii = np.arange(0, i + 1, 4000); a.plot(np.c_[X.pos[ii, 0], X.pos[ii, 0] + 10 * (p[ii, 0] - X.pos[ii, 0])].T, np.c_[X.pos[ii, 1], X.pos[ii, 1] + 10 * (p[ii, 1] - X.pos[ii, 1])].T, color=col, lw=.8, alpha=.8)
        a.plot(X.pos[i, 0], X.pos[i, 1], "o", color=YEL, ms=6); a.set_aspect("equal"); a.set_title("plan view: GT vs aligned estimates; thin lines = error vectors drawn x10", fontsize=8.5); a.legend(fontsize=7, loc="upper left", framealpha=.3); a.set_xlabel("x (m)", fontsize=8); a.tick_params(labelsize=7); put(cv, f1.bgr(), 1100, 64)
        # error vs distance travelled and orientation error
        f2 = fig("de", 820, 300, [(60, 34, 340, 220), (470, 34, 330, 220)]); b1, b2 = f2.clear(); jj = slice(0, i + 1, 40); dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X.pos[::40], axis=0), axis=1))][:len(X.t[jj])]
        for key, col in (("off", RED), ("on", GRN)): b1.plot(dist, X.runs[key]["err400"][jj], color=col, lw=1.4); b2.plot(X.t[jj], X.runs[key]["rot400"][jj], color=col, lw=1.1)
        b1.plot([0, 143], [0, 1.43], color=GRY, ls=":", lw=1); b1.text(60, 0.9, "1 % of distance", color=GRY, fontsize=7); b1.set_xlim(0, 143); b1.set_ylim(0, 3.4); b1.set_xlabel("distance travelled (m)", fontsize=8); b1.set_ylabel("position error (m)", fontsize=8); b1.set_title("drift vs distance (SE(3) fit)", fontsize=8.5)
        b2.set_xlim(16.92, 146.1); b2.set_ylim(0, 3); b2.set_xlabel("t (s)", fontsize=8); b2.set_ylabel("orientation error (deg)", fontsize=8); b2.set_title("orientation error (aligned)", fontsize=8.5); put(cv, f2.bgr(), 1100, 364)
        # estimated vs reference foot velocity, 4 feet
        f3 = fig("fv", 1100, 416, [(70, 32 + q * 94, 1010, 80) for q in range(4)]); axs = f3.clear(); ia, ib = X.idx(T - 3), min(X.N, X.idx(T + .2)); tt = X.t[ia:ib]
        for q, a in enumerate(axs):
            bands(a, tt, X.fl[ia:ib, q] != 0, 0, 0.6, BLU, .22); bands(a, tt, X.cls[ia:ib, q], .55, .6, GRN, 1.0); a.plot(tt, X.sp[ia:ib, q], color=WHT, lw=1.3, label="reference (provided twist + kinematics)"); a.plot(tt, off["efs"][ia:ib, q], color=RED, lw=.9, label="ungated estimate"); a.plot(tt, on["efs"][ia:ib, q], color=GRN, lw=.9, label="gated estimate")
            a.axvline(T, color=YEL, lw=1.2); a.axhline(A.MOVING, color=YEL, ls="--", lw=.7); a.set_xlim(T - 3, T + .2); a.set_ylim(0, .6); a.set_ylabel(f"{A.FEET[q]} |v| m/s", fontsize=8); a.tick_params(labelsize=7)
            if q < 3: a.set_xticklabels([])
        axs[0].set_title("foot speed: reference vs each arm's own estimate (blue = robot flag contact, green bar = gate accepts). In true stance the speed should be ~0.", fontsize=8.5); axs[0].legend(fontsize=7, ncol=3, loc="upper right", framealpha=.3); put(cv, f3.bgr(), 0, 664)
        f4 = fig("bv", 820, 416, [(60, 40, 720, 140), (60, 232, 720, 130)]); c1, c2 = f4.clear(); ia, ib = X.idx(T - 6), min(X.N, X.idx(T + .2)); tt = X.t[ia:ib]
        c1.plot(tt, X.c["v_lin_base"][ia:ib, 0], color=WHT, lw=1.6, label="GT forward speed (provided twist)"); c1.plot(tt, off["vbody"][ia:ib, 0], color=RED, lw=1, label="ungated estimate"); c1.plot(tt, on["vbody"][ia:ib, 0], color=GRN, lw=1, label="gated estimate"); c1.set_xlim(T - 6, T + .2); c1.set_ylabel("v_x body (m/s)", fontsize=8); c1.legend(fontsize=7, loc="lower left", framealpha=.3); c1.set_title("base velocity (body frame): estimate vs GT", fontsize=8.5); c1.set_xticklabels([])
        for key, col in (("off", RED), ("on", GRN)): c2.plot(tt, np.linalg.norm(X.runs[key]["vbody"][ia:ib] - X.c["v_lin_base"][ia:ib], axis=1), color=col, lw=1)
        c2.set_xlim(T - 6, T + .2); c2.set_ylim(0, .4); c2.set_ylabel("|v_est - v_GT| (m/s)", fontsize=8); c2.set_xlabel("t (s)", fontsize=8); put(cv, f4.bgr(), 1100, 664)
        cv = header(cv, "SG-ODOM vs the simulator ground truth: trajectory, drift, orientation and foot velocity", "SE(3)-aligned (scale fixed to 1) · GT = simulator pose/twist (PROVIDED; also read by the node as orientation: optimistic) · replay 1.5x", [("GT", "#ffffff"), ("gated", GRN), ("ungated", RED)])
        dim(cv, 0, 636, 1100, 664); e_on, e_off = on["err400"][i], off["err400"][i]
        cv = labels(cv, [(14, 642, f"t = {T - 16.92:5.1f} s   position error: ungated {e_off:.2f} m, gated {e_on:.2f} m   (wireframes = estimates; lines = error vectors, 1:1 here)", F[13], "#dddddd")]); return cv

# ================================================================= video 3: ablation
class Ablation:
    name = "ablation"; speed = 2.0; nA = 650; nB = 250
    def __init__(s): ctx(); s.T0 = 16.92; s.n = s.nA + s.nB; s.met = pd.read_csv(DEL / "metrics.csv").set_index("run"); s.cs = pd.read_csv(DEL / "contact_stats.csv")
    def frame(s, k): return s.partA(k) if k < s.nA else s.partB(k - s.nA)
    def partA(s, k):
        X = ctx(); T = s.T0 + k * s.speed / 10; T = min(T, 146.1); i = X.idx(T); cv = canvas()
        for xo, arm, ttl in ((0, "off", "gate OFF: robot contact flag (config P)"), (960, "on", "gate ON: stability gate (config P)")):
            col = frgb(RED if arm == "off" else GRN); im = scene_frame(X, i, arm_cols(X, i, arm), ghosts=((arm, col),), trail_keys=("gt", arm), T=T, cam=dict(back=2.8, side=1.9, up=1.1), whisk=((arm, col),), foot_fp=False, rings=True, w=960, h=520, ring_arm=arm, name="r" + arm)
            cv[64:584, xo:xo + 960] = im
        f = fig("ab", W, 496, [(64, 40, 560, 380), (740, 40, 560, 380), (1400, 40, 460, 380)]); b1, b2, b3 = f.clear(); tn = X.t[:i + 1][::40]
        for key, col in (("off", RED), ("on", GRN)): b1.plot(tn, X.runs[key]["err400"][:i + 1][::40], color=col, lw=1.6, label=("ungated" if key == "off" else "gated"))
        b1.axvline(T, color=YEL, lw=1); b1.set_xlim(16.92, 146.1); b1.set_ylim(0, 3.4); b1.set_xlabel("t (s)"); b1.set_ylabel("position error (m)"); b1.set_title("drift (SE(3) fit, whole run)", fontsize=9); b1.legend(fontsize=8)
        for key, col in (("off", RED), ("on", GRN)):
            r = X.runs[key]; nu = int(np.searchsorted(r["ut"], T)); b2.step(r["ut"][:nu], r["cum_mv"][:nu], color=col, lw=1.6, where="post", label=f"{'ungated' if key == 'off' else 'gated'}: {int(r['cum_mv'][nu - 1]) if nu else 0} of {int(r['cum_meas'][nu - 1]) if nu else 0}")
        b2.set_xlim(16.92, 146.1); b2.set_ylim(0, 1000); b2.set_xlabel("t (s)"); b2.set_ylabel("cumulative measurements"); b2.set_title("contact measurements used while the reference foot moves > 0.1 m/s", fontsize=9); b2.legend(fontsize=8, loc="upper left")
        j = min(i // 20, len(X.gt_cum) - 1)
        for key, col in (("off", RED), ("on", GRN)):
            pc = X.runs[key]["path_cum"]; m_ = X.gt_cum[:j + 1] > 10; b3.plot(X.t[::20][:j + 1][m_], (pc[:j + 1] / np.maximum(X.gt_cum[:j + 1], 1))[m_], color=col, lw=1.6)
        b3.axhline(1, color=WHT, lw=.8, ls="--"); b3.set_xlim(16.92, 146.1); b3.set_ylim(.94, 1.06); b3.set_xlabel("t (s)"); b3.set_ylabel("est. path / GT path so far"); b3.set_title("scale of the estimated motion (1 = true; after 10 m of GT path)", fontsize=9); put(cv, f.bgr(), 0, 584)
        cv = header(cv, "Ablation: the stability gate ON vs OFF, same data, same code, one parameter", "anymal_contact_classifier = stability_gate | state · invariant EKF · config P (force on/off 95/85 N scaled to the standing load) · replay 2x", [("GT", "#ffffff"), ("gate ON", GRN), ("gate OFF", RED)])
        dim(cv, 0, 548, 1920, 584); e_on, e_off = X.on["err400"][i], X.off["err400"][i]
        cv = labels(cv, [(14, 554, f"t = {T - 16.92:5.1f} s", FB[15], WHT), (190, 556, f"ungated: error {e_off:.2f} m", F[15], RED), (480, 556, f"gated: error {e_on:.2f} m", F[15], GRN), (960 + 14, 556, "feet: green = in the arm's contact set and stationary, red = in the set while moving > 0.1 m/s, grey = not used", F[13], "#c9ced8")]); return cv
    def partB(s, k):
        m = s.met; p = min(1.0, k / 40.0); cv = canvas(); f = fig("abB", W, 520, [(100, 60, 500, 400), (730, 60, 500, 400), (1420, 60, 420, 400)]); a1, a2, a3 = f.clear(); cfg = ["P", "Q", "R"]; w = .36
        for ax, key, ttl, yl in ((a1, "ate_se3_rmse_m", "ATE, SE(3) RMSE (m)", 2.4), (a2, "rpe_5s_trans_rmse_m", "RPE over 5 s, translation RMSE (m)", .6)):
            for j, c_ in enumerate(cfg):
                off, on = A.PAIRS[c_]; ax.bar(j - w / 2, m.loc[off, key] * p, w, color=RED); ax.bar(j + w / 2, m.loc[on, key] * p, w, color=GRN)
                if p > .99: ax.text(j - w / 2, m.loc[off, key] + yl * .02, f"{m.loc[off, key]:.2f}", ha="center", fontsize=9, color=WHT); ax.text(j + w / 2, m.loc[on, key] + yl * .02, f"{m.loc[on, key]:.2f}", ha="center", fontsize=9, color=WHT)
            ax.set_xticks(range(3)); ax.set_xticklabels(["P", "Q (authors' 110/100 N)", "R (rebuilt IMU)"], fontsize=8); ax.set_ylim(0, yl); ax.set_title(ttl, fontsize=11)
        a1.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=RED), plt.Rectangle((0, 0), 1, 1, fc=GRN)], labels=["gate OFF", "gate ON"], fontsize=9)
        d = s.cs[(s.cs.configuration == "P") & s.cs.gate.isin(["gate accepts", "gate rejects"]) & s.cs.robot_flag.isin(["closed", "slipping"])]; lab = [f"{r.robot_flag}, {r.gate}" for r in d.itertuples()]; cols = [BLU, "#2563eb", ORG, "#c2410c"]
        order = [0, 1, 2, 3]; a3.barh(range(4), d.share_of_flag_contact_pct.values[order] * p, color=[GRN, RED, GRN, RED]); a3.set_yticks(range(4)); a3.set_yticklabels([lab[j].replace(", ", "\n") for j in order], fontsize=8); a3.invert_yaxis(); a3.set_xlim(0, 80); a3.set_title("what the gate removes: robot-flag contact samples (% of all)", fontsize=11)
        for j in order:
            r = d.iloc[j]
            if p > .99: a3.text(r.share_of_flag_contact_pct + 1, j, f"{r.share_of_flag_contact_pct:.0f} %: foot {r.ref_foot_speed_mean_ms:.3f} m/s, {r.moving_pct:.1f} % > 0.1", va="center", fontsize=8, color=WHT)
        put(cv, f.bgr(), 0, 64)
        fe = fig("abB2", W, 496, [(80, 20, 1750, 440)]); ax, = fe.clear(); ax.axis("off")
        rows = [("configuration", "ATE (m) OFF -> ON", "RPE 5 s (m) OFF -> ON", "update rate (Hz) OFF -> ON", "node CPU (s) OFF -> ON")]
        for c_ in cfg:
            off, on = A.PAIRS[c_]; mo, mg = m.loc[off], m.loc[on]; cpu = (m.loc["D2_state_noinit_ds_repeat"].node_cpu_s, m.loc["C2_gate_noinit_ds_repeat"].node_cpu_s) if c_ == "Q" else (mo.node_cpu_s, mg.node_cpu_s); rows.append((A.PAIR_NAME[c_], f"{mo.ate_se3_rmse_m:.2f} -> {mg.ate_se3_rmse_m:.2f}", f"{mo.rpe_5s_trans_rmse_m:.3f} -> {mg.rpe_5s_trans_rmse_m:.3f}", f"{mo.update_rate_hz:.1f} -> {mg.update_rate_hz:.1f}", f"{cpu[0]:.1f} -> {cpu[1]:.1f}"))
        for r_i, row in enumerate(rows):
            for c_i, (txt, x) in enumerate(zip(row, (0.0, 0.40, 0.55, 0.70, 0.86))): ax.text(x, 0.92 - r_i * 0.13, txt, transform=ax.transAxes, fontsize=11 if r_i else 10, color=GRY if r_i == 0 else WHT, weight="bold" if r_i == 0 else "normal")
        ax.text(0, 0.35, "Gate behaviour (config P): 96.5 % of 801 measured touchdowns accepted, median acceptance delay 72 ms (20-sample dwell = 50 ms + settling), 28 never pass (stances of 2.5-110 ms).\nNode CPU 13.5-19.5 s per 129 s replay (about 10-15 % of one core); gate ON costs +1.0 to +1.8 s (single measurements, no repeats of the same configuration: within run-to-run noise).\nLimits: ONE trajectory, deterministic runs (no spread), invariant EKF only (fixed-lag smoother not run), simulator contact flags / IMU,\nboth arms read the simulator orientation: absolute accuracy is optimistic. Q row CPU from the repeat runs C2 / D2.", transform=ax.transAxes, fontsize=10.5, color="#c9ced8", va="top", linespacing=1.6)
        put(cv, fe.bgr(), 0, 584)
        return header(cv, "Ablation result: three configurations, ON vs OFF", "all numbers from deliverables/metrics.csv (reproducible with sg_analysis.py) · ATE after SE(3) alignment, RPE in the body frame", [("gate OFF", RED), ("gate ON", GRN)])

# ================================================================= video 4: failure_cases
class Fail:
    name = "failure_cases"
    SEG = [dict(kind="reject_stand", T0=16.75, T1=21.35, step=0.05, title="Case 1 of 4: the gate rejects a true stance (authors' 110 N threshold)"),
           dict(kind="fastfoot", T0=40.10, T1=41.20, step=0.01, title="Case 2 of 4: the gate accepts a moving foot, and delays a true stance", foot=0, foot2=2, tA=40.56, tB=40.72),
           dict(kind="fastfoot", T0=125.15, T1=125.95, step=0.01, title="Case 2b of 4: a foot at 1.7 m/s accepted (17 ms)", foot=0, foot2=1, tA=125.51, tB=None),
           dict(kind="start_drift", T0=16.92, T1=26.0, step=0.10, title="Case 3 of 4: both arms drift before the first contact update (robot standing)"),
           dict(kind="startup_cfg", T0=16.75, T1=40.0, step=0.25, title="Case 4a of 4: all-feet condition and the default configuration (no trajectory)"),
           dict(kind="native_bias", T0=16.92, T1=146.1, step=0.80, title="Case 4b of 4: the native startup bias estimate ruins both arms")]
    def __init__(s):
        ctx(); s.ns = [int(round((g["T1"] - g["T0"]) / g["step"])) for g in s.SEG]; s.n = sum(s.ns); s.name = "failure_cases"; s.Q = A.run("C_gate_noinit_ds")
    def frame(s, k):
        c = 0
        for g, n in zip(s.SEG, s.ns):
            if k < c + n: return getattr(s, "f_" + g["kind"])(g, k - c, g["T0"] + (k - c) * g["step"])
            c += n
    def base(s, g, T, sub): return header(canvas(), g["title"], sub)
    def f_reject_stand(s, g, kk, T):
        X = ctx(); i = X.idx(T); Q = s.Q; cv = canvas(); cols = []
        for q in range(4): cols.append(frgb(GRN) if Q["cls"][i, q] else (frgb(ORG) if X.fl[i, q] != 0 else (.45, .47, .52)))
        cv[64:664, :1100] = scene_frame(X, i, cols, ghosts=(), trail_keys=("gt",), T=T, foot_fp=False, rings=False, cam=dict(back=2.0, side=1.5, up=0.8))
        f1 = fig("fr1", 820, 600, [(70, 40 + q * 92, 730, 76) for q in range(4)] + [(70, 420, 730, 130)]); axs = f1.clear(); fq = (0, 1, 2, 3)
        foot_axes(axs[:4], X, T, (T - g["T0"] + .05, g["T1"] - T + .05), fq, Q["cls"], np.abs(Q["grf"]), (110, 100), hi=300)
        for a in axs[:3]: a.set_xticklabels([])
        for a in axs[:4]: a.set_xlim(g["T0"], g["T1"])
        axs[0].set_title("config Q (authors' thresholds 110/100 N): GRF (white), simulator |Fz| (grey), flag (blue), gate accepts (green bar)", fontsize=8.5); speed_axes(axs[4], X, T, (T - g["T0"] + .05, g["T1"] - T + .05), fq, [BLU, ORG, GRN, RED], .3); axs[4].set_xlim(g["T0"], g["T1"]); axs[4].set_xlabel("t (s)"); put(cv, f1.bgr(), 1100, 64)
        rej = [q for q in range(4) if X.fl[i, q] != 0 and not Q["cls"][i, q]]; lbl = ", ".join(A.FEET[q] for q in rej) or "none"
        cv = header(cv, g["title"], "Robot standing still (t = 16.75-21.3 s): all four feet carry the load, but RF and LH carry 97-100 N, below the 110 N 'on' threshold: the gate never accepts them", [("gate accepts", GRN), ("flag contact, gate rejects", ORG), ("swing", GRY)])
        mx = X.sp[X.idx(g["T0"]):X.idx(T) + 1][:, [1, 2]].mean() if i > X.idx(g["T0"]) else 0
        dim(cv, 0, 664, W, H, .6); cv = labels(cv, [(24, 690, f"t = {T - 16.75:4.1f} s   feet the robot reports in contact but the gate rejects now: {lbl}", FB[15], ORG),
            (24, 730, "RF and LH: reference foot speed < 0.01 m/s while rejected (mean so far %.3f m/s): true, stationary stance. Rejected for 4.2 s = every sample of the stand (1660-1689 samples)." % mx, F[15], "#dddddd"),
            (24, 770, "Cause: the force threshold (authors', tuned for the real ANYmal D) is above this simulated robot's standing load (total ~492 N, uneven: 97 / 100 N on RF / LH).", F[15], "#dddddd"),
            (24, 810, "Consequence: with 110 N no 4-foot packet is ever formed (0.0 % of samples), so the node logs NO trajectory in its default configuration (case 4a).", F[15], "#dddddd"),
            (24, 850, "Same feet with the 95/85 N threshold (config P): accepted after the 50 ms dwell. The threshold is robot-specific; it was set a priori from the standing load, not tuned on the result.", F[15], "#dddddd"),
            (24, 900, "Provenance: flag/force/joints PROVIDED (simulator), GRF + gate decision ESTIMATED (re-implemented in python, 100 % agreement with the C++ output), foot speed DERIVED.", F[13], "#9aa2b1")]); return cv
    def f_fastfoot(s, g, kk, T):
        X = ctx(); i = X.idx(T); cv = canvas(); P = X.runs["on"]; cols = foot_cols(X, i, X.cls, X.fl); f1_, f2_ = g["foot"], g["foot2"]
        cv[64:664, :1100] = scene_frame(X, i, cols, ghosts=(), trail_keys=("gt",), T=T, foot_fp=False, rings=True, cam=dict(back=1.8, side=1.3, up=0.7), half=5, fp_cut=0)
        f1 = fig("ff", 820, 600, [(70, 40, 730, 120), (70, 180, 730, 110), (70, 310, 730, 120), (70, 450, 730, 90)]); axs = f1.clear(); win = (T - g["T0"] + .02, g["T1"] - T + .02)
        foot_axes(axs[:2], X, T, win, (f1_, f2_), P["cls"], np.abs(P["grf"]), (95, 85)); [a.set_xlim(g["T0"], g["T1"]) for a in axs[:2]]
        axs[0].set_title("config P (95/85 N): gate accepts (green bar), flag (blue/orange), GRF (white)", fontsize=8.5); speed_axes(axs[2], X, T, win, (f1_, f2_), [RED, BLU], 2.0); axs[2].set_xlim(g["T0"], g["T1"])
        a4 = axs[3]; a4.plot(X.t[X.idx(g["T0"]):X.idx(g["T1"])], X.delta[X.idx(g["T0"]):X.idx(g["T1"]), f1_], color=RED, lw=.9, label=f"{A.FEET[f1_]} |dF| (stability)"); a4.axhline(40, color=YEL, ls="--", lw=1); a4.axvline(T, color=YEL, lw=1.2); a4.set_xlim(g["T0"], g["T1"]); a4.set_ylim(0, 150); a4.set_xlabel("t (s)"); a4.legend(fontsize=7)
        put(cv, f1.bgr(), 1100, 64); tA = g["tA"]; ia, ib = X.idx(tA - .1), X.idx(tA + .3)
        acc = (P["cls"][ia:ib, f1_] & (X.sp[ia:ib, f1_] > A.MOVING)); pk = X.sp[ia:ib, f1_][acc].max() if acc.any() else np.nan; dur = acc.sum() * 2.5
        txt = [f"{A.FEET[f1_]} foot at t = {tA:.2f} s: gate = contact for {dur:.0f} ms while the reference foot speed is up to {pk:.2f} m/s (> 0.1 m/s)."]
        if g["tB"]: ib2 = X.idx(g["tB"] + .3); ia2 = X.idx(g["tB"] - .05); m2 = (X.fl[ia2:ib2, f2_] == 1) & (~P["cls"][ia2:ib2, f2_]) & (X.sp[ia2:ib2, f2_] < .05); txt.append(f"{A.FEET[f2_]} foot at t = {g['tB']:.2f} s: robot flag closed and foot stationary (< 0.05 m/s) for {m2.sum() * 2.5:.0f} ms, gate still rejecting (dwell / force settling).")
        txt += ["Why: the gate sees force level and steadiness (|dF| < 40 N for 20 samples) and releases only after 3 unstable samples (7.5 ms); it has no foot-motion input, so a foot that slides under load stays in.", "Effect: 0.69 % of gated contact samples have a foot above 0.1 m/s, against 2.8 % when the robot flag is used (see metrics.csv); not zero."]
        cv = header(cv, g["title"], "Replay at 0.1x (10 ms of data per video frame). The foot is drawn green while the gate holds it in contact, orange when the flag says contact but the gate rejects.", [("gate accepts", GRN), ("flag contact, gate rejects", ORG), ("swing", GRY)])
        dim(cv, 0, 664, W, H, .6); cv = labels(cv, [(24, 690, f"t = {T:6.2f} s   (slow motion)", FB[15], WHT)] + [(24, 730 + 44 * j, t_, F[15], "#dddddd") for j, t_ in enumerate(txt)] + [(24, 960, "Provenance: reference foot speed = provided base twist + w x p + dp/dt (joint kinematics) = DERIVED; gate decision = ESTIMATED; flag = PROVIDED.", F[13], "#9aa2b1")]); return cv
    def f_start_drift(s, g, kk, T):
        X = ctx(); i = X.idx(T); cv = canvas(); cv[64:664, :1100] = scene_frame(X, i, foot_cols(X, i, X.cls, X.fl), T=T, foot_fp=False, cam=dict(back=3.0, side=2.0, up=1.2), whisk=None, trail_keys=("gt", "on", "off"), est=X.anch, rings=False)
        f1 = fig("sd", 820, 600, [(70, 44, 730, 230), (70, 330, 730, 200)]); a1, a2 = f1.clear(); ia, ib = X.idx(g["T0"]), X.idx(T) + 1; tt = X.t[ia:ib]
        for key, col in (("off", RED), ("on", GRN)):
            r = X.runs[key]; p = r["pe"]; e = np.stack([np.interp(X.t[ia:ib], r["te"], p[:, q]) for q in range(3)], 1); e = (e - e[0]) @ r["Ra"].T; d = np.linalg.norm(e - (X.pos[ia:ib] - X.pos[ia]), axis=1); a1.plot(tt, d, color=col, lw=1.8, label=("ungated (identical until 21.34 s)" if key == "off" else "gated"))
            ve = np.linalg.norm(np.stack([np.interp(tt, r["te"], r["ve"][:, q]) for q in range(3)], 1), axis=1); a2.plot(tt, ve, color=col, lw=1.4)
        a2.plot(tt, np.linalg.norm(X.c["v_lin_base"][ia:ib], axis=1), color=WHT, lw=1.4, label="GT speed")
        for key, col in (("on", GRN), ("off", RED)):
            u0 = X.runs[key]["ut"][0]; a1.axvline(u0, color=col, ls=":", lw=1.2); a2.axvline(u0, color=col, ls=":", lw=1.2)
        for a in (a1, a2): a.axvline(T, color=YEL, lw=1.2); a.set_xlim(g["T0"], g["T1"])
        a1.set_ylim(0, 1.0); a1.set_ylabel("displacement error since start (m)\n(no alignment)", fontsize=8); a1.legend(fontsize=8, loc="upper left"); a1.set_title("estimated minus true displacement; dotted = first contact update of each arm", fontsize=8.5); a2.set_ylim(0, .5); a2.set_ylabel("speed (m/s)", fontsize=8); a2.legend(fontsize=8); a2.set_xlabel("t (s)"); put(cv, f1.bgr(), 1100, 64)
        e_on = float(np.linalg.norm(X.est["on"][0][i] - X.pos[i])); cv = header(cv, g["title"], "t = 16.9-26 s at 1x: the robot stands, then starts to trot in place at about 20.9 s; GT speed stays below 0.14 m/s", [("GT", "#ffffff"), ("gated", GRN), ("ungated", RED)])
        r_on, r_off = X.runs["on"], X.runs["off"]; dim(cv, 0, 664, W, H, .6)
        cv = labels(cv, [(24, 690, f"t = {T - 16.92:4.1f} s", FB[15], WHT), (24, 730, "Both arms are identical until the first contact update (gated 20.94 s, ungated 21.34 s): the filter dead-reckons the IMU while the robot stands.", F[15], "#dddddd"),
            (24, 770, "Estimated displacement error reaches 0.78 m at 21 s although the robot has not moved (GT displacement < 1 cm).", F[15], "#dddddd"), (24, 810, "After the first updates the error stops growing but a 0.64 m (gated) / 0.77 m (ungated) offset remains: this is a constant start-pose offset.", F[15], "#dddddd"),
            (24, 850, "SE(3) alignment absorbs it, so ATE (0.22 m gated) does not show it; RPE over 5 s does (0.65 m gated at the first window).", F[15], "#dddddd"), (24, 890, "Why no update while standing (my inference): updates are triggered by touchdowns (or a 0.1 s timeout after a touchdown packet), and a standing robot has none.", F[15], "#dddddd"),
            (24, 940, "The gate cannot fix this: both arms share it. Provenance: displacement from GT pose PROVIDED; estimate ESTIMATED.", F[13], "#9aa2b1")]); return cv
    def f_startup_cfg(s, g, kk, T):
        X = ctx(); cv = canvas(); f1 = fig("sc", W, 1016, [(80, 70, 520, 440), (720, 70, 1100, 440), (80, 580, 1740, 300)]); a1, a2, a3 = f1.clear(); I = A.run("I_gate_defaults_nativeinit"); F_ = X.on; t = X.t; i = X.idx(T)
        d = np.abs(X.c["wrench"][..., 2])[X.idx(16.75):X.idx(18.0)].mean(0); a1.bar(np.arange(4) - .2, d, .4, color=GRY, label="simulator |Fz| (standing)"); a1.bar(np.arange(4) + .2, np.abs(I["grf"])[X.idx(16.75):X.idx(18.0)].mean(0), .4, color=BLU, label="gate input (GRF from torques)")
        a1.axhline(110, color=YEL, ls="--", lw=1.2); a1.axhline(95, color=ORG, ls="--", lw=1.2); a1.text(3.4, 112, "110 N (authors')", color=YEL, fontsize=8, ha="right"); a1.text(3.4, 97, "95 N (config P)", color=ORG, fontsize=8, ha="right"); a1.set_xticks(range(4)); a1.set_xticklabels(A.FEET); a1.set_ylim(0, 190); a1.set_ylabel("N"); a1.legend(fontsize=8, loc="upper right"); a1.set_title("standing load per foot (t = 16.75-18 s) vs the 'on' thresholds", fontsize=10)
        ia, ib = X.idx(16.75), X.idx(T) + 1; tt = t[ia:ib]; a2.plot(tt, (X.fl[ia:ib] != 0).sum(1) + .06, color=BLU, lw=1.4, label="robot flag (any non-open)"); a2.plot(tt, X.cls[ia:ib].sum(1), color=ORG, lw=1.4, label="gate 95/85 N"); a2.plot(tt, I["cls"][ia:ib].sum(1) - .06, color=YEL, lw=1.4, label="gate 110/100 N (default)")
        a2.axhline(4, color=WHT, lw=.6, ls=":"); a2.set_ylim(-.3, 4.5); a2.set_xlim(16.75, 40); a2.set_xlabel("t (s)"); a2.set_ylabel("feet in contact set"); a2.legend(fontsize=8, loc="lower right"); a2.set_title("number of feet each classifier holds in contact: the estimator waits for all four (full-contact initialisation)", fontsize=10)
        a3.axis("off"); fr = {k_: (r["cls"].sum(1) == 4).mean() * 100 for k_, r in (("95", F_), ("110", I))}; fl4 = ((X.fl != 0).sum(1) == 4).mean() * 100
        lines = ["Default configuration (gate ON, 110/100 N, native bias startup): the node runs 129.7 s, executes 1455 contact updates and writes NO trajectory row (I_gate_defaults_nativeinit, 0 rows, contact residual 0.50 m).",
                 f"Samples with all four feet in the contact set over the whole run: robot flag {fl4:.1f} %, gate 95 N {fr['95']:.1f} %, gate 110 N {fr['110']:.1f} % (never).  In the first 3 s of standing: flag 4.0 feet, gate 95 N 3.9 feet, gate 110 N 2.0 feet.",
                 "Root cause: the estimator starts logging only after a contact packet with all four feet; with 110 N the gate never holds RF and LH (97-100 N). The fix used here is a configuration, not a code change: force_on/off 95/85 (config P) or disable_full_contact_initialization (config Q).",
                 "This is a calibration mismatch of a robot-specific threshold (real ANYmal D vs this simulated robot), not a flaw of the gating idea; but a gate that needs per-robot thresholds is a deployment cost."]
        for j, t_ in enumerate(lines): a3.text(0, 0.9 - j * 0.24, t_, transform=a3.transAxes, fontsize=10.5, color="#dddddd", va="top", wrap=True)
        put(cv, f1.bgr(), 0, 64); return header(cv, g["title"], "Provenance: load and flags PROVIDED (simulator), GRF + gate ESTIMATED, node outputs from the unmodified SG-ODOM build · run I = repo defaults (see evaluation.md section 4)")
    def f_native_bias(s, g, kk, T):
        X = ctx(); cv = canvas(); runs = [("E_state_zb_ds", RED, "P OFF (ATE 1.81)"), ("F_gate95_zb_ds", GRN, "P ON (ATE 0.22)"), ("A_state_ds", "#c084fc", "native-bias OFF (ATE 17.9)"), ("B_gate95_ds", "#38bdf8", "native-bias ON (ATE 17.3)")]
        f1 = fig("nb", W, 1016, [(80, 70, 1100, 430), (1300, 70, 540, 430), (80, 590, 1740, 280)]); a1, a2, a3 = f1.clear(); gt = X.c["gt_p"]; tg = X.c["gt_t"]; j = int(np.searchsorted(tg, T))
        a1.plot(gt[:, 0], gt[:, 1], color=WHT, lw=3, label="GT")
        for tag, col, lab in runs:
            r = A.run(tag); jj = int(np.searchsorted(r["tq"], T)); a1.plot(r["pa"][:jj, 0], r["pa"][:jj, 1], color=col, lw=1.4, label=lab); a2.plot(r["tq"][:jj], r["err"][:jj] if False else np.linalg.norm(r["pa"][:jj] - r["gq"][:jj], axis=1), color=col, lw=1.4)
        a1.set_aspect("equal"); a1.legend(fontsize=8, loc="upper left"); a1.set_title("plan view, SE(3)-aligned: bias-startup runs diverge", fontsize=10); a2.set_xlim(16.92, 146.1); a2.set_ylim(0, 45); a2.set_xlabel("t (s)"); a2.set_ylabel("position error after the whole-run SE(3) fit (m)"); a2.set_title("error to date", fontsize=10)
        a3.axis("off"); lines = ["Native startup (bias_recalc_at_start: true): the stationary test needs |gyro| < 0.01 rad/s, but the standing simulated robot has ~0.03 rad/s, so the fallback averages 101 moving samples into a gyro bias of [0.003, -0.014, 0.022] rad/s.",
                 "The dataset IMU has no bias at all, so this estimate is pure error: ATE 17.88 m (OFF) and 17.28 m (ON): the gate cannot repair a corrupted startup (both arms ruined, rotation drift in RPE 5 s: 6.4 deg).",
                 "Workaround (bias_recalc_at_start := false with zero manual bias, correct for this data) gives configurations P, Q, R. The deterministic repeats (C2, D2) reproduce C and D bit-identically."]
        for jq, t_ in enumerate(lines): a3.text(0, 0.9 - jq * 0.3, t_, transform=a3.transAxes, fontsize=11, color="#dddddd", va="top", wrap=True)
        put(cv, f1.bgr(), 0, 64); return header(cv, g["title"], f"t = {T - 16.92:5.1f} s of 129.2 s (replay speed 8x) · estimates are SE(3)-aligned to the simulator GT (PROVIDED) · runs A, B, E, F from runs/sg_odom/out")

# ================================================================= driver (parallel chunks -> H.264)
VIDEO = None
def _work(a):
    name, lo, hi, tmp = a; v = VIDEO; vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H)); t0 = time.time()
    for k in range(lo, hi):
        vw.write(v.frame(k))
        if (k - lo) % 20 == 0: print(f"{name} {k}/{v.n} chunk {lo}-{hi} {time.time() - t0:.0f}s", flush=True)
    vw.release(); return str(tmp)
def render(v, a=None, b=None, workers=12):
    global VIDEO; VIDEO = v; ctx(); n = v.n; a = 0 if a is None else a; b = n if b is None else b; scratch = Path(os.environ.get("SG_SCRATCH", "/tmp")) / f"sgv_{v.name}"; scratch.mkdir(parents=True, exist_ok=True)
    edges = np.linspace(a, b, workers + 1).astype(int); jobs = [(v.name, int(lo), int(hi), scratch / f"p{j:02d}.mp4") for j, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])) if hi > lo]
    with mp.get_context("fork").Pool(len(jobs)) as pool: parts = pool.map(_work, jobs, chunksize=1)
    lst = scratch / "list.txt"; lst.write_text("".join(f"file '{p}'\n" for p in parts)); out = DEL / f"{v.name}.mp4" if (a, b) == (0, n) else scratch / "partial.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "slow", "-r", "10", str(out)], check=True); print("wrote", out, flush=True)

VIDEOS = {"demo": Demo, "gt_comparison": GtComp, "ablation": Ablation, "failure_cases": Fail}
if __name__ == "__main__":
    nm = sys.argv[1]; a = b = None; wk = 12
    for x in sys.argv[2:]:
        if x.startswith("--frames"): a, b = map(int, x.split("=")[1].split(":"))
        if x.startswith("--workers"): wk = int(x.split("=")[1])
    render(VIDEOS[nm](), a, b, wk)
