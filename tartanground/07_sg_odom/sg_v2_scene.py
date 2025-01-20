"""SG-ODOM v2: dynamic scene content + overlay cards shared by the four cinematic videos.
Scene: ground + grid, schematic kinematic ANYmal (from /tf_static link offsets + provided joint angles; NOT a mesh), feet coloured by the gate decision, foot glows, measured force arrows,
reference foot-velocity arrows, dwell arcs (the gate's 20-sample dwell counter), accept / reject pulses, footprints, trajectory tubes (GT / gated / ungated) + drift curtains."""
import math
import numpy as np
from scipy.ndimage import uniform_filter1d
import sg_v2_data as D, sg_v2_gfx as G
from sg_v2_gfx import Mesh, smooth, smoother, lerp
HX = D.HEX; FR = D.frgb
ACC, REJ, WAIT, SWG, ON_, OFF_, GTC = [FR(HX[k]) for k in ("accept", "reject", "wait", "swing", "on", "off", "gt")]
MOVING = 0.10

class Anchor:
    """smoothed camera anchor (position and heading) along the run (20 Hz grid, boxcar smoothing)"""
    def __init__(s, S):
        s.t = S.t[::20]; P = S.pos[::20]; s.P = uniform_filter1d(P, 20, axis=0, mode="nearest"); V = np.gradient(uniform_filter1d(P, 60, axis=0, mode="nearest"), s.t, axis=0); s.yaw = np.unwrap(np.arctan2(V[:, 1], V[:, 0])); s.yaw = uniform_filter1d(s.yaw, 10, mode="nearest")
        s.gz = uniform_filter1d(S.gz[::20], 10, mode="nearest")
    def at(s, T): return np.array([np.interp(T, s.t, s.P[:, i]) for i in range(3)]), float(np.interp(T, s.t, s.yaw)), float(np.interp(T, s.t, s.gz))

class Trails:
    """prebuilt trajectory tubes in 2 s chunks (shown by time) + a head piece rebuilt per frame; optional drift curtains (est vs GT) coloured by error"""
    def __init__(s, H, S, tag, arms=("gt", "on", "off"), mode="identity", curtain=True, vmax=1.5, r_tube=0.028, chunk=40, series=None, flat=False):
        s.H, s.S, s.tag, s.arms, s.mode, s.vmax, s.chunk, s.rt, s.curtain = H, S, tag, arms, mode, vmax, chunk, r_tube, curtain
        s.t = S.t[::20]; s.P = {"gt": S.pos[::20]}
        for k in ("on", "off"): s.P[k] = S.est[k][0][::20]
        if series: s.P.update(series); s.t = series.get("_t", s.t)
        s.err = {k: np.linalg.norm(s.P[k] - s.P["gt"], axis=1) for k in ("on", "off") if k in s.P}
        if flat:                                                                      # ribbons lie on the ground (display) so they do not hide the robot; errors above are computed from the true 3D positions
            gz = uniform_filter1d(S.gz[::20], 6, mode="nearest")
            for i_, k in enumerate(arms): s.P[k] = np.c_[s.P[k][:, :2], gz + 0.04 + 0.018 * i_]
        s.n = len(s.t); s.nch = int(math.ceil((s.n - 1) / chunk)); s.vis = {}; s.name = lambda k, c, kind: f"{tag}_{kind}_{k}_{c}"
        for k in arms:
            for c in range(s.nch):
                H.put(s.name(k, c, "tube"), s.build(k, c * chunk, min((c + 1) * chunk, s.n - 1) + 1, "tube"), "lit", rough=0.35); H.show(s.name(k, c, "tube"), False)
                if curtain and k != "gt": H.put(s.name(k, c, "cur"), s.build(k, c * chunk, min((c + 1) * chunk, s.n - 1) + 1, "cur"), "unlit_t", alpha=0.42); H.show(s.name(k, c, "cur"), False)
    def col(s, k, a, b):
        m = b - a
        if s.mode == "error" and k != "gt": return G.magma(0.15 + 0.85 * np.clip(s.err[k][a:b] / s.vmax, 0, 1))
        return np.tile({"gt": GTC, "on": ON_, "off": OFF_}[k], (m, 1))
    def build(s, k, a, b, kind):
        M = Mesh(); P = s.P[k][a:b]
        if len(P) < 2: return M
        if kind == "tube": M.tube(P, s.rt * (0.7 if k == "gt" else 1.0), s.col(k, a, b), 6)
        else: M.strip(P, s.P["gt"][a:b], G.magma(0.15 + 0.85 * np.clip(s.err[k][a:b] / s.vmax, 0, 1)))
        return M
    def update(s, T, full=False):
        j = int(np.clip(np.searchsorted(s.t, T), 0, s.n - 1)); done = j // s.chunk if not full else s.nch
        for k in s.arms:
            for c in range(s.nch):
                v = c < done
                for kind in (("tube", "cur") if (s.curtain and k != "gt") else ("tube",)):
                    nm = s.name(k, c, kind)
                    if s.vis.get(nm) != v: s.H.show(nm, v); s.vis[nm] = v
            hd = f"{s.tag}_head_{k}"; a = done * s.chunk
            if not full and j - a >= 1:
                s.H.put(hd, s.build(k, a, j + 1, "tube"), "lit", rough=0.35)
                if s.curtain and k != "gt": s.H.put(hd + "c", s.build(k, a, j + 1, "cur"), "unlit_t", alpha=0.42)
            else: s.H.put(hd, None); s.H.put(hd + "c", None)

def foot_colors(d, arm):
    """foot colour list for the arm's contact set. gated: accepted (lime) / waiting (amber) / swing. ungated: flag contact orange (magenta when the foot moves > 0.1 m/s) / swing"""
    out = []
    for k in range(4):
        if arm == "on": out.append(ACC if d["cls"][k] else (WAIT if d["flag"][k] != 0 else SWG))
        else: out.append((REJ if d["sp"][k] > MOVING else OFF_) if d["flag"][k] != 0 else SWG)
    return out

def dynamic(H, S, T, speed=1.0, arm="on", Tr=None, ghosts=(), show_robot=True, vel=True, prefix="", cam_c=None, foot_r=0.045, force_scale=0.0016, trail_full=False, ground=True, est_robot=None, ghost_alpha=0.38, fade_pulses=True, fp_window=10.0, pulse_max=1.0, grid=True, gate_cfg="P", events=True, err_vec=(), ghost_est=None):
    """build all dynamic geometry for sim time T (bag clock) in hero H"""
    d = S.at(T); gz = d["gz"]; c = d["pos"] if cam_c is None else cam_c
    if gate_cfg == "Q": d = dict(d, cls=d["cls_q"], onc=d["onc_q"])
    if ground:
        H.put(prefix + "ground", G.ground_mesh(c, zc=gz - 0.003), "lit", rough=1.0, refl=0.05); A_, B_, C_ = G.grid_lines(c, gz); H.lines(prefix + "grid", A_, B_, C_, 2.0) if grid else H.lines(prefix + "grid", [], [], [])
    fc = foot_colors(d, arm)
    if show_robot: H.put(prefix + "robot", G.robot_mesh(d, fc), "lit", rough=0.5)
    # ghosts: translucent estimate robots (aligned estimate pose, same joint angles) in the arm colour
    for gk in ghosts:
        pe, Re = (S.anch if ghost_est else S.est)[gk]; i = d["i"]; dg = dict(d); dg["pos"] = pe[i]; dg["R"] = Re[i].as_matrix(); col = ON_ if gk == "on" else OFF_
        H.put(prefix + "ghost_" + gk, G.robot_mesh(dg, [col] * 4, tint=1.0, solid=col), "lit_t", rough=0.6, alpha=ghost_alpha)
    glow, ring, arrows, foot, disc = Mesh(), Mesh(), Mesh(), Mesh(), Mesh()
    for k in range(4):
        fp = d["foot_w"][k]; F = d["F"][k]; contact = (d["cls"][k] if arm == "on" else d["flag"][k] != 0); wait = (arm == "on" and d["flag"][k] != 0 and not d["cls"][k])
        if contact or wait:
            col = fc[k]; a = np.clip(F / 300, 0.25, 1.0); glow.sphere(fp, 0.085 + 0.05 * a, np.array(col) * 0.9, 14, 8); disc.disc(np.array([fp[0], fp[1], gz]), 0.16 + 0.06 * a, np.array(col) * 0.8, z=0.012, n=36)
        if F > 15: arrows.arrow(fp + [0, 0, 0.03], fp + [0, 0, 0.03 + min(force_scale * F, 1.1)], 0.011, (1.0, 0.95, 0.62))
        if vel and (contact or wait) and d["sp"][k] > 0.015:
            v = S.X.c["vref"][d["i"], k]; v = v * 1.0; sp_ = np.linalg.norm(v); colv = REJ if sp_ > MOVING else (0.35, 0.85, 0.95)
            if sp_ > 1e-3: arrows.arrow(fp + [0, 0, 0.05], fp + [0, 0, 0.05] + v / sp_ * min(sp_ * 0.9, 1.1), 0.014 if sp_ > MOVING else 0.009, colv)
        if wait and d["onc"][k] > 0: ring.disc(np.array([fp[0], fp[1], gz]), 0.27, WAIT, z=0.02, n=48, r_in=0.21, a0=0, a1=2 * np.pi * min(d["onc"][k] / 20.0, 1.0))
    H.put(prefix + "glow", glow, "unlit_t", alpha=0.36); H.put(prefix + "disc", disc, "unlit_t", alpha=0.55); H.put(prefix + "dwell", ring, "unlit")
    if arrows.n: H.put(prefix + "arrows", arrows, "lit", rough=0.4)
    else: H.put(prefix + "arrows", None)
    # footprints + accept / reject pulses from the touchdown events of the gated arm (S.td); durations scale with the playback speed so they stay visible in time-lapse
    td = S.td.iloc[0:0] if not events else S.td; lo = np.searchsorted(td.t.values, T - fp_window); hi = np.searchsorted(td.t.values, T + 0.01); rows = td.iloc[lo:hi]; rows = rows[rows.t >= T - fp_window]; fp_acc, fp_rej, fp_wait, pul = Mesh(), Mesh(), Mesh(), Mesh()
    dur = min(max(0.5, 0.6 * speed), pulse_max)
    for r in rows.itertuples():
        i0 = int(r.i0); pw = S.fw[min(i0 + 6, S.N - 1), int(r.k)]; pw = np.array([pw[0], pw[1], gz]); t_end = float(S.t[min(int(r.i_end), S.N - 1)])
        if arm == "on":
            if r.accepted:
                if T >= r.t_acc: fp_acc.disc(pw, 0.075, ACC, z=0.006, n=24)
                else: fp_wait.disc(pw, 0.075, WAIT, z=0.006, n=24)
                age = T - r.t_acc
                if 0 <= age < dur: u = age / dur; pul.disc(pw, 0.10 + 0.42 * smooth(u), tuple(np.array(ACC) * (1 - 0.7 * u)), z=0.018, n=48, r_in=0.10 + 0.42 * smooth(u) - 0.03 * (1 - u) - 0.008)
            elif r.stance_s >= 0.02:
                if T >= t_end: fp_rej.disc(pw, 0.075, REJ, z=0.006, n=24)
                age = T - t_end
                if 0 <= age < dur: u = age / dur; pul.disc(pw, 0.10 + 0.42 * smooth(u), tuple(np.array(REJ) * (1 - 0.7 * u)), z=0.018, n=48, r_in=0.10 + 0.42 * smooth(u) - 0.03 * (1 - u) - 0.008)
        else:
            if T >= r.t: fp_wait.disc(pw, 0.075, OFF_, z=0.006, n=24)
    for nm, m, c_ in (("fp_acc", fp_acc, 0.8), ("fp_rej", fp_rej, 0.85), ("fp_wait", fp_wait, 0.7)): H.put(prefix + nm, m, "unlit_t", alpha=c_)
    H.put(prefix + "pulse", pul, "unlit_t", alpha=0.9)
    if err_vec:
        ev = Mesh()
        for gk in err_vec:
            pe = S.est_pos(gk, T) if ghost_est is None else S.est_pos(gk, T, anch=ghost_est); e = np.linalg.norm(pe - d["pos"]); ev.cyl(d["pos"], pe, 0.012, G.magma(0.15 + 0.85 * np.clip(e / 3.0, 0, 1))); ev.sphere(pe, 0.04, FR(HX[gk]))
        H.put(prefix + "evec", ev, "lit", rough=0.4)
    if Tr is not None: Tr.update(T, full=trail_full)
    return d

def proj_px(H, P): p, ok = H.project(P); return p[0], bool(ok[0])

# ================================================================= overlay cards (drawn in 1080p units into an Ov)
WH = (240, 244, 250, 255); DIM = (148, 163, 184, 255); MUT = (100, 116, 139, 255)
col255 = lambda c, a=255: (int(c[0] * 255), int(c[1] * 255), int(c[2] * 255), a)
CGT, CON, COFF, CACC, CREJ, CWAIT, CSWG = [col255(FR(HX[k])) for k in ("gt", "on", "off", "accept", "reject", "wait", "swing")]
PROV_COL = {"PROVIDED": (110, 231, 183, 255), "DERIVED": (147, 197, 253, 255), "ESTIMATED": (253, 186, 116, 255), "UNAVAILABLE": (148, 163, 184, 255)}
def chip(ov, x, y, t, sz=9, col=None):
    col = col or PROV_COL[t]; w = ov.tw(t, sz, True) + 10; ov.rrect(x, y, x + w, y + sz + 7, 4, fill=(col[0], col[1], col[2], 40), outline=(col[0], col[1], col[2], 150), w=0.7); ov.text((x + 5, y + 3), t, sz, col, True); return w + 4
def card_title(ov, x, y, t, tag=None, w=None):
    ov.text((x, y), t, 11, DIM, True)
    if tag: chip(ov, x + ov.tw(t, 11, True) + 8, y - 1, tag, 8)

def _runs(m, idx):
    dd = np.diff(np.r_[0, m.astype(int), 0]); return list(zip(np.where(dd == 1)[0], np.where(dd == -1)[0]))
def card_gait(ov, S, T, box, mode="both", win=3.0, title="gait diagram", cls=None):
    """4 foot rows over [T - win, T + win]: grey bar = robot's contact flag (PROVIDED); lime bar = gate decision (ESTIMATED; mode 'both'); orange = flag used as contact (mode 'ungated'); cursor at T"""
    x0, y0, x1, y1 = box; card_title(ov, x0 + 12, y0 + 8, title, None); lx = x0 + 44; rx = x1 - 12; top = y0 + 30; rh = (y1 - top - 22) / 4; cls = S.cls if cls is None else cls
    i0 = S.idx(T - win); i1 = S.idx(T + win); idx = np.arange(i0, i1 + 1, 4); tt = S.t[idx]; px = lambda t_: lx + (t_ - (T - win)) / (2 * win) * (rx - lx)
    for k in range(4):
        yy = top + k * rh; ov.text((x0 + 12, yy + rh / 2 - 7), D.FEET[k], 10, DIM, True); ov.rrect(lx, yy + 1, rx, yy + rh - 1, 3, fill=(255, 255, 255, 12)); hh = (rh - 6) / 2
        fcol = (251, 146, 60, 235) if mode == "ungated" else (255, 255, 255, 95)
        for a, b in _runs(S.fl[idx, k] != 0, idx): ov.rect(px(tt[a]), yy + 3, max(px(tt[min(b, len(tt)) - 1]), px(tt[a]) + 1.5), yy + 3 + hh, fcol)
        if mode != "ungated":
            for a, b in _runs(cls[idx, k], idx): ov.rect(px(tt[a]), yy + 3 + hh, max(px(tt[min(b, len(tt)) - 1]), px(tt[a]) + 1.5), yy + 3 + 2 * hh, (163, 230, 53, 240))
    cx = px(T); ov.line([(cx, top - 2), (cx, y1 - 20)], (255, 255, 255, 230), 1.4); ly = y1 - 15
    ov.rect(lx, ly + 4, lx + 8, ly + 8, fcol); ov.text((lx + 12, ly - 1), "robot flag" + (" = contact used" if mode == "ungated" else ""), 8.5, DIM)
    if mode != "ungated": ov.rect(lx + 80, ly + 4, lx + 88, ly + 8, (163, 230, 53, 240)); ov.text((lx + 92, ly - 1), "gate accepts", 8.5, DIM)
    ov.text((rx, ly - 1), f"{2 * win:.0f} s window", 8.5, MUT, anchor="ra")

def ts_axes(ov, box, T, win, ylim, series, hlines=(), ylabel="", ytx=(), fmt="{:.0f}", cursor=True, fill=None, ct=None):
    """minimal time-series axes; series = list of (t_array, y_array, rgba, width)"""
    x0, y0, x1, y1 = box; ov.rrect(x0, y0, x1, y1, 3, fill=(255, 255, 255, 10)); tl, tr = T - win, T + win; ya, yb = ylim
    px = lambda t_: x0 + (t_ - tl) / (tr - tl) * (x1 - x0); py = lambda v: y1 - (np.clip(v, ya, yb) - ya) / (yb - ya) * (y1 - y0)
    for v in ytx: ov.line([(x0, py(v)), (x1, py(v))], (255, 255, 255, 28), 0.6); ov.text((x0 - 3, py(v) - 6), fmt.format(v), 8, MUT, anchor="ra")
    for (v, c, lab) in hlines:
        ov.line([(x0, py(v)), (x1, py(v))], c, 1.2); ov.text((x1 - 3, py(v) - 11), lab, 8, c, anchor="ra")
    for (tt, yy, col, w) in series:
        m = (tt >= tl) & (tt <= tr)
        if m.sum() > 1: ov.line([(px(a), py(b)) for a, b in zip(tt[m], yy[m])], col, w)
    if cursor: cx = px(T if ct is None else ct); ov.line([(cx, y0), (cx, y1)], (255, 255, 255, 200), 1.0)
    if ylabel: ov.text((x0 + 4, y0 + 2), ylabel, 8.5, DIM)

def card_gate(ov, S, T, box, k, thr=(95, 85), win=0.8, cfg="P", title=None):
    """force (measured, PROVIDED) vs the gate's GRF estimate (ESTIMATED) vs the on-threshold, the stability measure |dF| vs 40 N and the 20-sample dwell counter"""
    x0, y0, x1, y1 = box; title = title or f"gate internals, foot {D.FEET[k]}"; card_title(ov, x0 + 12, y0 + 8, title, "ESTIMATED")
    gx0 = x0 + 44; gx1 = x1 - 14; i0 = S.idx(T - win); i1 = S.idx(T + win); sl = slice(i0, i1 + 1); tt = S.t[sl]; grf = S.grf_q if cfg == "Q" else S.grf; cls = S.cls_q if cfg == "Q" else S.cls
    h1 = (y1 - y0 - 80) * 0.52; ts_axes(ov, (gx0, y0 + 30, gx1, y0 + 30 + h1), T, win, (0, 450), [(tt, S.F[sl, k], (255, 255, 255, 150), 1.1), (tt, grf[sl, k], (56, 189, 248, 255), 1.8)], hlines=[(thr[0], (251, 191, 36, 255), f"on {thr[0]} N")], ytx=(0, 200, 400), ylabel="force |F| [N]")
    ov.text((gx0 + 150, y0 + 32), "measured", 8.5, (255, 255, 255, 170)); ov.text((gx0 + 205, y0 + 32), "gate GRF (J^T tau)", 8.5, (56, 189, 248, 255))
    ya = y0 + 30 + h1 + 8; h2 = (y1 - y0 - 80) * 0.30; ts_axes(ov, (gx0, ya, gx1, ya + h2), T, win, (0, 120), [(tt, S.delta[sl, k], (253, 186, 116, 255), 1.2)], hlines=[(40, (240, 171, 252, 255), "40 N")], ytx=(0, 60), ylabel="|dF| steadiness [N]")
    # state ribbon: accepted (lime) / measured flag
    yr = ya + h2 + 8; ov.rrect(gx0, yr, gx1, yr + 10, 3, fill=(255, 255, 255, 10)); px = lambda t_: gx0 + (t_ - (T - win)) / (2 * win) * (gx1 - gx0)
    for arr, colr, yy0, yy1 in ((S.fl[sl, k] != 0, (255, 255, 255, 90), yr, yr + 4), (cls[sl, k], (163, 230, 53, 240), yr + 5, yr + 10)):
        dd = np.diff(np.r_[0, arr.astype(int), 0]); a_ = np.where(dd == 1)[0]; b_ = np.where(dd == -1)[0]
        for a, b in zip(a_, b_): ov.rect(px(tt[a]), yy0, max(px(tt[min(b, len(tt)) - 1]), px(tt[a]) + 1), yy1, colr)
    onc = (S.onc_q if cfg == "Q" else S.onc)[S.idx(T), k]; yb = yr + 20; ov.text((x0 + 12, yb - 1), "dwell", 9, DIM); ov.rrect(gx0, yb, gx1 - 60, yb + 9, 3, fill=(255, 255, 255, 20)); w = (gx1 - 60 - gx0) * min(onc / 20.0, 1.0)
    if w > 1: ov.rrect(gx0, yb, gx0 + w, yb + 9, 3, fill=(251, 191, 36, 255) if onc < 20 else (163, 230, 53, 255))
    ov.text((gx1, yb - 2), f"{int(onc)}/20", 10, WH, True, anchor="ra", mono=True)

def card_counter_row(ov, x, y, label, val, col, unit="", sz=22):
    ov.text((x, y), label, 9.5, DIM); ov.text((x, y + 12), val, sz, col, True);
    if unit: ov.text((x + ov.tw(val, sz, True) + 4, y + 12 + sz * 0.55), unit, 10, DIM)

def card_err(ov, S, T, box, keys=("off", "on"), vmax=3.3, title="position error vs ground truth (SE(3)-aligned, retrospective)", full=True, ev=()):
    x0, y0, x1, y1 = box; card_title(ov, x0 + 12, y0 + 8, title, "DERIVED"); gx0 = x0 + 40; gx1 = x1 - 14; gy0 = y0 + 30; gy1 = y1 - 18; ov.rrect(gx0, gy0, gx1, gy1, 3, fill=(255, 255, 255, 10))
    px = lambda t_: gx0 + (t_ - S.t0) / (S.t1 - S.t0) * (gx1 - gx0); py = lambda v: gy1 - np.clip(v / vmax, 0, 1) * (gy1 - gy0)
    for v in range(0, int(vmax) + 1): ov.line([(gx0, py(v)), (gx1, py(v))], (255, 255, 255, 28), 0.6); ov.text((gx0 - 4, py(v) - 6), f"{v}", 8, MUT, anchor="ra")
    ov.text((x0 + 8, gy0 - 2), "m", 8, MUT)
    for k in keys:
        e = S.err[k][::80]; tt = S.t[::80]; ok = np.isfinite(e); m = ok & (tt <= T); col = COFF if k == "off" else CON
        if m.sum() > 1: ov.line([(px(a), py(b)) for a, b in zip(tt[m], e[m])], col, 1.8)
        m2 = ok & (tt > T)
        if m2.sum() > 1: ov.line([(px(a), py(b)) for a, b in zip(tt[m2], e[m2])], (col[0], col[1], col[2], 60), 1.0)
    for (t_, c_) in ev: ov.line([(px(t_), gy1), (px(t_), gy1 - 6)], c_, 1.4)
    ov.line([(px(T), gy0), (px(T), gy1)], (255, 255, 255, 220), 1.0)
    for i, t_ in enumerate((20, 60, 100, 140)): ov.text((px(t_), gy1 + 2), f"{t_}", 8, MUT, anchor="ma")
    ov.text((gx1, gy1 + 2), "t [s]", 8, MUT, anchor="ra")
    cy = gy0 + 3
    for k, lab in (("off", "gate OFF"), ("on", "gate ON")):
        v = S.err_at(k, T); col = COFF if k == "off" else CON; ov.text((gx0 + 6 + (0 if k == "off" else 120), cy), f"{lab}  {v:.2f} m" if np.isfinite(v) else f"{lab}  --", 11, col, True)

def card_speed(ov, S, T, box, arm="on", win=3.0, title="foot speed over the contact set (DERIVED reference)"):
    """max reference foot speed among the feet this arm treats as in contact; 0.1 m/s = 'moving' convention"""
    x0, y0, x1, y1 = box; card_title(ov, x0 + 12, y0 + 8, title, "DERIVED"); i0 = S.idx(T - win); i1 = S.idx(T + win); sl = slice(i0, i1 + 1, 2); tt = S.t[sl]; cs = (S.cls if arm == "on" else (S.fl != 0))
    spm = np.where(cs.any(1), np.where(cs, S.sp, 0).max(1), np.nan)[sl]; col = (56, 189, 248, 255) if arm == "on" else (251, 146, 60, 255)
    ts_axes(ov, (x0 + 40, y0 + 30, x1 - 14, y1 - 12), T, win, (0, 0.6), [(tt, np.nan_to_num(spm, nan=0.0), col, 1.5)], hlines=[(0.1, (240, 171, 252, 255), "0.1 m/s 'moving'")], ytx=(0, 0.3, 0.6), fmt="{:.1f}", ylabel="m/s")

def callout(ov, H, P3, lines, dxy, col=WH, w=None, sz=11, title=None, tcol=None):
    """leader line from the 3D anchor P3 (projected with the camera matrices) to a text box offset by dxy (1080p px). Skipped if behind the camera."""
    p, ok = proj_px(H, P3)
    if not ok or not (-100 < p[0] < 2020 and -100 < p[1] < 1180): return None
    bx, by = p[0] + dxy[0], p[1] + dxy[1]; wmax = max([ov.tw(l, sz) for l in lines] + [ov.tw(title or "", sz, True)]) + 18; hh = (len(lines) + (1 if title else 0)) * (sz + 5) + 12
    x0 = bx if dxy[0] >= 0 else bx - wmax; y0 = by - hh / 2; ax = x0 if dxy[0] >= 0 else x0 + wmax
    ov.line([(p[0], p[1]), (ax, by)], (255, 255, 255, 200), 1.2); ov.circ(p, 4, fill=(255, 255, 255, 255)); ov.circ(p, 8, outline=(255, 255, 255, 120), w=1)
    ov.rrect(x0, y0, x0 + wmax, y0 + hh, 8, fill=(10, 14, 24, 205), outline=(col[0], col[1], col[2], 170), w=1); yy = y0 + 6
    if title: ov.text((x0 + 9, yy), title, sz, tcol or col, True); yy += sz + 5
    for l in lines: ov.text((x0 + 9, yy), l, sz, WH); yy += sz + 5
    return p

def scrubber(ov, T, v, vdur, S, chapters, events=(), y=1046, x0=60, x1=1860, sim_rng=None):
    """bottom timeline: video progress with chapter ticks, sim-time stamp; event markers are drawn on the sim-time track of the current chapter"""
    ov.rect(x0, y, x1, y + 3, (255, 255, 255, 40)); px = x0 + (x1 - x0) * v / vdur; ov.rect(x0, y, px, y + 3, (255, 255, 255, 190)); ov.circ((px, y + 1.5), 5, fill=(255, 255, 255, 255))
    for (c0, nm) in chapters:
        cx = x0 + (x1 - x0) * c0 / vdur; ov.line([(cx, y - 6), (cx, y + 9)], (255, 255, 255, 140), 1.0); ov.text((cx + 5, y + 8), nm, 9, DIM)
    ov.text((x1, y - 22), f"t = {T:6.2f} s (bag clock)", 12, WH, True, anchor="ra", mono=True)

def card_footspeed(ov, S, T, box, k, win=1.5, title=None, ymax=0.8):
    """reference foot speed (DERIVED) vs the foot speed implied by each arm's own estimated base velocity (ESTIMATED), one foot"""
    x0, y0, x1, y1 = box; card_title(ov, x0 + 12, y0 + 8, title or f"foot {D.FEET[k]}: speed, reference vs each arm's estimate", "DERIVED"); i0 = S.idx(T - win); i1 = S.idx(T + win); sl = slice(i0, i1 + 1, 2); tt = S.t[sl]
    ts_axes(ov, (x0 + 40, y0 + 30, x1 - 14, y1 - 26), T, win, (0, ymax), [(tt, S.efs["off"][sl, k], (251, 146, 60, 255), 1.4), (tt, S.efs["on"][sl, k], (56, 189, 248, 255), 1.4), (tt, S.sp[sl, k], (255, 255, 255, 255), 1.8)], hlines=[(0.1, (240, 171, 252, 255), "0.1 m/s")], ytx=(0, ymax / 2, ymax), fmt="{:.1f}", ylabel="m/s")
    ov.rect(x0 + 44, y1 - 18, x0 + 52, y1 - 14, (255, 255, 255, 255)); ov.text((x0 + 56, y1 - 23), "reference", 8.5, DIM); ov.rect(x0 + 120, y1 - 18, x0 + 128, y1 - 14, (56, 189, 248, 255)); ov.text((x0 + 132, y1 - 23), "gated estimate", 8.5, DIM); ov.rect(x0 + 220, y1 - 18, x0 + 228, y1 - 14, (251, 146, 60, 255)); ov.text((x0 + 232, y1 - 23), "ungated estimate", 8.5, DIM)

def card_force_bars(ov, S, T, box, cfg="Q", thr=(110, 100), title="standing load vs the gate threshold"):
    """per foot: measured |F| (PROVIDED, white) and the gate's GRF estimate (ESTIMATED, blue) against the 'on' threshold; label = gate decision"""
    x0, y0, x1, y1 = box; card_title(ov, x0 + 12, y0 + 8, title, "ESTIMATED"); d = S.at(T); gx0 = x0 + 50; gx1 = x1 - 20; sc = lambda f: gx0 + min(f, 450) / 450 * (gx1 - gx0); rh = (y1 - y0 - 66) / 4; cl = d["cls_q"] if cfg == "Q" else d["cls"]
    for k in range(4):
        yy = y0 + 32 + k * rh; ov.text((x0 + 12, yy + rh / 2 - 8), D.FEET[k], 11, DIM, True); ov.rrect(gx0, yy + 2, gx1, yy + rh - 4, 3, fill=(255, 255, 255, 12)); fq = d["F"][k]; fe = d["grf_q"][k] if cfg == "Q" else d["grf"][k]
        ov.rect(gx0, yy + 4, sc(fq), yy + rh / 2 - 1, (255, 255, 255, 190)); ov.rect(gx0, yy + rh / 2 + 1, sc(fe), yy + rh - 6, (56, 189, 248, 255))
        lab, col = ("accepted", (163, 230, 53, 255)) if cl[k] else (("rejected" if d["flag"][k] != 0 else "swing"), (232, 121, 249, 255) if d["flag"][k] != 0 else MUT); ov.text((gx1 - 2, yy + 3), lab, 9, col, True, anchor="ra")
    ov.line([(sc(thr[0]), y0 + 30), (sc(thr[0]), y1 - 30)], (251, 191, 36, 255), 1.5); ov.text((sc(thr[0]) + 4, y1 - 30), f"on {thr[0]} N", 9, (251, 191, 36, 255), True)
    ov.line([(sc(95), y0 + 30), (sc(95), y1 - 30)], (251, 191, 36, 110), 1.0) if thr[0] != 95 else None
    if thr[0] != 95: ov.text((sc(95) - 4, y1 - 16), "95 N (config P)", 8.5, (251, 191, 36, 170), anchor="ra")
    ov.text((x1 - 14, y1 - 30), "white: measured, blue: gate GRF", 8.5, MUT, anchor="ra")
