"""SG-ODOM v2 storyboards: python3 -I sg_v2_videos.py <demo|gt_comparison|ablation|failure_cases> [--workers=N] [--frames=a:b] [--preview=v0,v1,...]"""
import sys, math
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, cv2
import sg_v2_data as D, sg_v2_gfx as G, sg_v2_scene as C, sg_v2_video as V
from sg_v2_video import Seg, CX, locate, total_dur, follow, orbit, blend, camera_for, fade_factor, compose, header, chapter_card, counters, result_card, init, trails
from sg_v2_gfx import smooth, smoother, lerp, Ov, card_backing
HERO_KW = {}
HX = D.HEX
M = None
def metrics():
    global M
    if M is None: M = D.metrics()
    return M
def polar(S, T, az, dist, elev, up=-0.15, la=0.0):
    """camera at azimuth az (deg, relative to the heading; 180 = straight behind) around the smoothed robot anchor"""
    P, yaw, gz = V.anchor(S).at(T); a = yaw + math.radians(az); e = math.radians(elev); f = np.array([math.cos(yaw), math.sin(yaw), 0])
    return P + dist * np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)]), P + la * f + [0, 0, up]
def use_trails(name, **kw):
    for k, tr in CX.trails.items():
        if k != name: tr.update(-1e9)
    return trails(name, **kw) if name else None

# ================================================================= generic per-frame renderer for storyboards with one hero
def make_render(extra_boxes=lambda seg, S, T: [], footer=True):
    def render(segs, v):
        i, seg, vl, a0 = locate(segs, v); S = CX.S; H = CX.H; u = vl / seg.dur if seg.dur > 0 else 0; T = seg.T(vl); spd = seg.speed(T)
        info = seg.scene(H, S, T, spd, u, seg); eye, ctr = camera_for(segs, i, seg, u, T, vl)[:2]; H.camera(eye, ctr, 42.0); img = H.render()
        boxes = seg.kw.get("boxes", []); chs = []; acc = 0.0
        for s_ in segs: chs.append((acc, s_.name)); acc += s_.dur
        def draw(ov):
            header(ov, S, seg.kw.get("video", ""), T, spd); chapter_card(ov, seg, vl, i, len(segs)); C.scrubber(ov, T, v, total_dur(segs), S, chs)
            if seg.draw: seg.draw(ov, H, S, T, u, vl, spd, info)
            if spd < 0.5: ov.rrect(1100, 30, 1260, 56, 6, fill=(240, 171, 252, 60), outline=(240, 171, 252, 200), w=1); ov.text((1180, 35), f"SLOW MOTION {spd:.2f}x", 11.5, (245, 208, 254, 255), True, anchor="ma")
        return compose(img, boxes, draw, fade_factor(segs, i, seg, vl))
    return render

# ================================================================= DEMO
RC = (1400, 92, 1872, 262); RG = (1400, 276, 1872, 540); RS = (1400, 554, 1872, 700); LC = (60, 770, 470, 1000); RE = (1330, 770, 1872, 1000)
def scene_follow(tr="fine", arm="on", ghosts=(), **opt):
    def f(H, S, T, spd, u, seg):
        Tr = use_trails(tr, **TRAIL_KW[tr]) if tr else None; return C.dynamic(H, S, T, spd, arm, Tr, ghosts=ghosts, **opt)
    return f
TRAIL_KW = {"fine": dict(arms=("gt", "on", "off"), curtain=False, r_tube=0.016, flat=True), "chase": dict(arms=("gt", "on", "off"), curtain=True, r_tube=0.09, vmax=2.0), "ov": dict(arms=("gt", "on", "off"), curtain=True, r_tube=0.45, vmax=2.0)}
def build_demo():
    m = metrics(); S = D.sim()
    def cam_intro(u, T): P, yaw, gz = V.anchor(CX.S).at(T); c = np.array(P) + [0, 0, -0.1]; return orbit(c, lerp(205, 275, smoother(u)), lerp(5.2, 3.6, smoother(u)), lerp(14, 22, u)), c
    def draw_intro(ov, H, S, T, u, vl, spd, info):
        a = smoother(vl / 0.8) * (1 - smoother((vl - 4.0) / 0.8)); al = int(255 * a)
        ov.text((960, 215), "Stability-gated contact updates", 46, (250, 252, 255, al), True, anchor="ma", stroke=1); ov.text((960, 277), "for legged-robot state estimation (SG-ODOM, arXiv 2611.20710)", 18, (203, 213, 225, al), anchor="ma", stroke=1)
        ov.text((960, 315), "accept a foot as contact only when its reconstructed ground force is above threshold and steady for 50 ms", 14, (148, 163, 184, al), anchor="ma", stroke=1)
    s0 = Seg("intro", 16.9, 21.0, rate=0.82, cam=cam_intro, scene=scene_follow("fine"), draw=draw_intro, video="gate in action")
    def cam1(u, T): return polar(CX.S, T, lerp(232, 150, smoother(u)), lerp(5.2, 4.2, u), lerp(20, 28, smoother(u)), up=-0.1)
    def draw1(ov, H, S, T, u, vl, spd, info):
        C.card_gait(ov, S, T, RC, "both", 3.0, "gait: robot flag vs gate decision"); C.card_gate(ov, S, T, RG, 1, (95, 85), 0.8); C.card_speed(ov, S, T, RS, "on", 3.0); counters(ov, S, T, LC)
        d = info
        for k in range(4):
            if d["flag"][k] != 0 and not d["cls"][k] and d["onc"][k] > 0: C.callout(ov, H, d["foot_w"][k] + [0, 0, 0.3], [f"foot {D.FEET[k]}: dwell {int(d['onc'][k])}/20", f"force steady? |dF| = {d['delta'][k]:.0f} N"], (110, -70), C.CWAIT, title="gate waiting", tcol=C.CWAIT); break
    s1 = Seg("gate in action", 26.0, 38.0, rate=0.8, cam=cam1, scene=scene_follow("fine"), draw=draw1, title="The gate in action", sub="lime feet = accepted contact, amber = measured but not yet accepted; rings = dwell progress", boxes=[RC, RG, RS, LC], video="gate in action")
    def cam2(u, T):
        d = CX.S.at(T); c = d["foot_w"][0] + [0, 0, 0.25]; az = lerp(300, 395, smoother(u)); e = orbit(c, az, lerp(2.9, 3.6, smooth(u)), lerp(20, 30, u)); fwd = c - e; fwd[2] = 0; fwd /= np.linalg.norm(fwd); right = np.cross(fwd, [0, 0, 1]); c2 = c + 0.95 * right; return e + 0.95 * right, c2
    def draw2(ov, H, S, T, u, vl, spd, info):
        C.card_gait(ov, S, T, RC, "both", 0.8, "gait (0.8 s window)"); C.card_gate(ov, S, T, RG, 0, (95, 85), 0.35); C.card_speed(ov, S, T, RS, "on", 0.8)
        d = info; fp = d["foot_w"][0]
        if 40.15 < T < 40.62: C.callout(ov, H, fp + [0, 0, 0.1], ["measured touchdown, 110 ms stance", "force never steady for the 50 ms dwell", "-> no contact update (a rejected touchdown)"], (140, -110), C.CREJ, title="rejected touchdown", tcol=C.CREJ)
        if 40.6 < T < 40.78: C.callout(ov, H, fp + [0, 0, 0.1], ["gate holds LF for 37 ms (15 samples)", f"reference foot speed up to 1.46 m/s, |F| = {d['F'][0]:.0f} N", "the gate sees force level + steadiness, not foot motion"], (140, -110), C.CREJ, title="failure case: moving foot accepted", tcol=C.CREJ)
    s2 = Seg("slow motion", 40.0, 40.8, rate=0.45, slow=(40.38, 0.22, 0.06), cam=cam2, scene=scene_follow("fine"), draw=draw2, title="Slow motion at touchdown", sub="what the gate rejects, and what it still lets through (LF, t = 40.0 - 40.8 s)", boxes=[RC, RG, RS], video="gate in action")
    def cam3(u, T): return polar(CX.S, T, lerp(205, 150, u), lerp(9, 13, smooth(u)), lerp(36, 30, u), up=-0.4)
    def draw3(ov, H, S, T, u, vl, spd, info):
        counters(ov, S, T, LC, "contact measurements used so far (cumulative)"); C.card_err(ov, S, T, RE, ("off", "on"), 3.3)
        for k, nm, col in (("on", "gated", C.CON), ("off", "ungated", C.COFF)):
            p = S.est_pos(k, T); e = S.err_at(k, T)
            if np.isfinite(e) and T > 22: C.callout(ov, H, p + [0, 0, 0.4], [f"{nm}: {e:.2f} m from GT"], (-70, -60) if k == "on" else (70, -60), col)
    s3 = Seg("drift", 16.9, 146.1, rate=5.6, cam=cam3, scene=scene_follow("chase", vel=False, fp_window=3.0, pulse_max=0.7), draw=draw3, title="Drift, gated vs ungated vs ground truth", sub="white = simulator ground truth, blue = gate ON, orange = gate OFF; curtain = error (SE(3)-aligned)", boxes=[LC, RE], video="gate in action")
    ctr_all = np.array([float(S.pos[:, 0].mean()), float(S.pos[:, 1].mean()), float(S.gz.mean())])
    def cam4(u, T): c = ctr_all + [0, 0, 0]; return orbit(c, lerp(255, 315, smoother(u)), lerp(100, 86, smoother(u)), lerp(38, 32, smoother(u))), c
    RR = (60, 730, 470, 995)
    def draw4(ov, H, S, T, u, vl, spd, info):
        result_card(ov, RR, metrics()); a = smoother((vl - 1.0) / 1.0)
        for k, nm, col, off in (("on", "gate ON", C.CON, (110, 70)), ("off", "gate OFF", C.COFF, (110, -70))):
            p = S.est[k][0][-1]; e = metrics().loc["F_gate95_zb_ds" if k == "on" else "E_state_zb_ds"].ate_se3_final_m; C.callout(ov, H, p + [0, 0, 0.5], [f"final error {e:.2f} m (SE(3)-aligned)"], off, col, title=nm)
        ov.text((60, 90), "same data, same code, one parameter: anymal_contact_classifier = stability_gate vs state", 13, (203, 213, 225, 255), anchor="la", stroke=1)
    s4 = Seg("result", 146.1, 146.1, dur=12.0, cam=cam4, scene=lambda H, S, T, spd, u, seg: C.dynamic(H, S, T, 1.0, "on", use_trails("ov", **TRAIL_KW["ov"]), trail_full=True, vel=False, show_robot=False, cam_c=ctr_all, grid=False), draw=draw4, title="Result", sub="ATE 0.22 m vs 1.81 m on one 142.7 m trajectory", boxes=[RR], video="gate in action")
    return [s0, s1, s2, s3, s4], make_render()


# ================================================================= GT COMPARISON
TRAIL_KW.update({"fine_err": dict(arms=("gt", "on", "off"), curtain=False, r_tube=0.02, flat=True, mode="error", vmax=3.0), "chase_err": dict(arms=("gt", "on", "off"), curtain=True, r_tube=0.10, mode="error", vmax=3.0)})
def build_gt():
    m = metrics(); S = D.sim()
    def cam1(u, T): return polar(CX.S, T, lerp(215, 140, smoother(u)), lerp(7.5, 6.5, u), lerp(26, 34, smoother(u)), up=-0.3)
    def draw1(ov, H, S, T, u, vl, spd, info):
        C.card_err(ov, S, T, RE, ("off", "on"), 3.3, "position error vs ground truth (SE(3)-aligned)"); counters(ov, S, T, LC, "estimate vs ground truth, now")
        for k, nm, col, dx in (("on", "gate ON", C.CON, (-90, -50)), ("off", "gate OFF", C.COFF, (90, -50))):
            pe = S.est_pos(k, T); e = S.err_at(k, T); C.callout(ov, H, pe + [0, 0, 0.35], [f"{nm}: {e:.2f} m from GT"], dx, col)
        ov.text((60, 90), "solid robot = provided simulator pose (ground truth);  translucent ghosts = SG-ODOM estimates (aligned, pose + provided joint angles);  lines = error vectors", 12, (203, 213, 225, 255), anchor="la", stroke=1)
    s1 = Seg("estimate vs GT", 34.0, 43.0, rate=0.75, cam=cam1, scene=scene_follow("fine_err", ghosts=("on", "off"), err_vec=("on", "off"), vel=False, fp_window=2.0, events=False), draw=draw1, title="Estimate vs ground truth", sub="ghosts = estimated base pose, tube colour = error (magma, 0 - 3 m)", boxes=[LC, RE], video="ground-truth comparison")
    def cam2(u, T): return polar(CX.S, T, lerp(200, 140, u), lerp(11, 17, smooth(u)), lerp(40, 32, u), up=-0.4)
    def draw2(ov, H, S, T, u, vl, spd, info):
        C.card_err(ov, S, T, RE, ("off", "on"), 3.3); counters(ov, S, T, LC, "contact measurements used so far (cumulative)")
        for k, nm, col, off in (("on", "gated", C.CON, (-70, -60)), ("off", "ungated", C.COFF, (70, -60))):
            e = S.err_at(k, T)
            if np.isfinite(e) and T > 22: C.callout(ov, H, S.est_pos(k, T) + [0, 0, 0.4], [f"{nm}: {e:.2f} m"], off, col)
    s2 = Seg("error along the run", 16.9, 146.1, rate=8.2, cam=cam2, scene=scene_follow("chase_err", ghosts=("on", "off"), vel=False, fp_window=1.0, pulse_max=0.5, events=False, ghost_alpha=0.5), draw=draw2, title="Error along the whole run", sub="ribbon colour = position error to GT; curtain = drift band; the SE(3) alignment uses the whole run, so this is retrospective", boxes=[LC, RE], video="ground-truth comparison")
    RF3 = (1400, 92, 1872, 300)
    def cam3(u, T): d = CX.S.at(T); c = d["pos"] + [0, 0, -0.35]; P, yaw, gz = V.anchor(CX.S).at(T); e = orbit(c, math.degrees(yaw) + lerp(200, 145, smoother(u)), lerp(3.4, 3.0, u), 18); return e, c
    def draw3(ov, H, S, T, u, vl, spd, info):
        C.card_footspeed(ov, S, T, RF3, 0, 1.5); C.card_footspeed(ov, S, T, (1400, 314, 1872, 522), 1, 1.5)
        ov.rrect(1400, 536, 1872, 690, 14, fill=(8, 12, 22, 0)); C.card_title(ov, 1412, 544, "mean foot speed over the arm's contact samples (config P)", "DERIVED"); y = 568
        for lab, val, col in (("reference (provided twist + kinematics)", "0.023 m/s", C.WH), ("gated arm, own estimate", "0.075 m/s", C.CON), ("ungated arm, own estimate", "0.097 m/s", C.COFF)): ov.text((1412, y), lab, 11, C.DIM); ov.text((1860, y - 2), val, 14, col, True, anchor="ra", mono=True); y += 28
        ov.text((1412, y + 2), "both estimates sit above the reference; the gated one is closer (evaluation.md, Fig. 5c)", 9, C.MUT)
    s3 = Seg("foot velocity", 52.0, 56.5, rate=0.36, cam=cam3, scene=scene_follow("fine", ghosts=(), vel=True, fp_window=2.0, events=True), draw=draw3, title="Foot velocity in contact", sub="cyan arrow = reference foot velocity of a contact foot (should be ~0); magenta = moving > 0.1 m/s", boxes=[RF3, (1400, 314, 1872, 522), (1400, 536, 1872, 690)], video="ground-truth comparison")
    def cam4(u, T): c = np.array(S.pos[S.idx(21.0)]) + [0, 0, -0.2]; return orbit(c, lerp(230, 290, smoother(u)), lerp(9, 6.5, smoother(u)), lerp(35, 26, u)), c
    RS4 = (1330, 92, 1872, 330)
    def draw4(ov, H, S, T, u, vl, spd, info):
        C.card_title(ov, 1342, 100, "start-anchored displacement error (no whole-run fit)", "DERIVED"); ts_ = S.t[::40]
        C.ts_axes(ov, (1372, 126, 1858, 310), T, 4.7, (0, 1.0), [(ts_, np.nan_to_num(S.err_anch["off"][::40]), (251, 146, 60, 255), 1.8), (ts_, np.nan_to_num(S.err_anch["on"][::40]), (56, 189, 248, 255), 1.8)], ytx=(0, 0.5, 1.0), fmt="{:.1f}", ylabel="m", ct=T) if False else None
        i = np.arange(0, S.N, 40); tt = S.t[i]; sel = (tt > 16.5) & (tt < 26.5)
        C.ts_axes(ov, (1372, 126, 1858, 310), 21.5, 5.0, (0, 1.0), [(tt[sel], np.nan_to_num(S.err_anch["off"][i][sel]), (251, 146, 60, 255), 1.8), (tt[sel], np.nan_to_num(S.err_anch["on"][i][sel]), (56, 189, 248, 255), 1.8)], ytx=(0, 0.5, 1.0), fmt="{:.1f}", ylabel="m", ct=T)
        ov.text((1860, 312), "t [s]", 8, C.MUT, anchor="ra"); e1 = S.err_at("on", T, True); e2 = S.err_at("off", T, True)
        if np.isfinite(e1): ov.text((1380, 322), f"gate ON {e1:.2f} m", 11, C.CON, True); ov.text((1560, 322), f"gate OFF {e2:.2f} m", 11, C.COFF, True)
        for k, nm, col, off in (("on", "gate ON", C.CON, (-100, -70)), ("off", "gate OFF", C.COFF, (100, 70))):
            C.callout(ov, H, S.est_pos(k, T, True) + [0, 0, 0.4], [f"{nm}: {S.err_at(k, T, True):.2f} m from GT"], off, col) if np.isfinite(S.err_at(k, T, True)) else None
        ov.text((1860, 345), "until the first contact update (gated 20.94 s, ungated 21.34 s)", 9.5, C.DIM, anchor="ra"); ov.text((1860, 360), "the filter dead-reckons the IMU: 0.78 m at 21 s in both arms", 9.5, C.DIM, anchor="ra")
        ov.text((60, 90), "the whole-run SE(3) alignment absorbs a constant start offset, so ATE hides it; RPE 5 s shows it (worst window 0.65 m gated, 0.80 m ungated)", 12, (203, 213, 225, 255), anchor="la", stroke=1)
    s4 = Seg("stationary start", 16.9, 23.5, rate=0.55, cam=cam4, scene=scene_follow("fine", ghosts=("on", "off"), err_vec=("on", "off"), ghost_est=True, vel=False, fp_window=2.0, events=False), draw=draw4, title="Both arms: the stationary start", sub="anchored at the GT start pose, no alignment: 0.78 m before the first contact update", boxes=[(1330, 92, 1872, 380)], video="ground-truth comparison")
    ctr_all = np.array([float(S.pos[:, 0].mean()), float(S.pos[:, 1].mean()), float(S.gz.mean())])
    def cam5(u, T): c = ctr_all; return orbit(c, lerp(290, 250, smoother(u)), 150, 40), c
    RR = (60, 730, 470, 995)
    def draw5(ov, H, S, T, u, vl, spd, info): result_card(ov, RR, metrics()); ov.text((60, 90), "SE(3)-aligned, tube colour = error to GT (magma 0 - 2 m); one trajectory, deterministic", 12, (203, 213, 225, 255), anchor="la", stroke=1)
    s5 = Seg("summary", 146.1, 146.1, dur=8.0, cam=cam5, scene=lambda H, S, T, spd, u, seg: C.dynamic(H, S, T, 1.0, "on", use_trails("ov_err", **TRAIL_KW["ov_err"]), trail_full=True, vel=False, show_robot=False, cam_c=ctr_all, grid=False), draw=draw5, title="Summary", sub="ATE 0.22 m vs 1.81 m", boxes=[RR], video="ground-truth comparison")
    return [s1, s2, s3, s4, s5], make_render()
TRAIL_KW["ov_err"] = dict(arms=("gt", "on", "off"), curtain=True, r_tube=0.40, mode="error", vmax=2.0)

# ================================================================= FAILURE CASES
def build_fail():
    S = D.sim(); mv = D.moving_accepted(S)
    def cam1(u, T): d = CX.S.at(T); c = d["pos"] + [0, 0, -0.25]; return orbit(c, lerp(215, 285, smoother(u)), lerp(4.6, 3.8, u), lerp(16, 24, u)), c
    FB = (1400, 92, 1872, 400); FG = (1400, 414, 1872, 680)
    def draw1(ov, H, S, T, u, vl, spd, info):
        C.card_force_bars(ov, S, T, FB, "Q", (110, 100)); C.card_gate(ov, S, T, FG, 1, (110, 100), 1.5, "Q", "gate internals, foot RF (authors' 110 / 100 N)")
        d = info
        for k in (1, 2):
            if d["flag"][k] != 0 and not d["cls"][k]: C.callout(ov, H, d["foot_w"][k] + [0, 0, 0.35], [f"{D.FEET[k]}: measured {d['F'][k]:.0f} N, flag closed", "reference foot speed < 0.01 m/s: a true stance", "gate: below 110 N, never accepted"], ((20, 140) if k == 1 else (-110, -80)), C.CREJ, title="gate rejects a true contact", tcol=C.CREJ)
        ov.text((60, 90), "standing t = 16.75 - 20.9 s: RF and LH carry 97 - 100 N, below the authors' 110 N threshold; with 95 / 85 N (config P) they are accepted. Cost: no trajectory is logged (repo default, run I)", 11.5, (203, 213, 225, 255), anchor="la", stroke=1)
    s1 = Seg("rejected stance", 16.8, 20.9, rate=0.5, cam=cam1, scene=scene_follow("fine", gate_cfg="Q", vel=True, events=False), draw=draw1, title="Failure 1: a true stance is rejected", sub="authors' threshold 110 N vs this robot's 97 - 100 N standing load", boxes=[FB, FG], video="failure cases")
    # moving-foot accepted: the longest episode and the second one
    def cam2(u, T): d = CX.S.at(T); c = d["foot_w"][0] + [0, 0, 0.25]; az = lerp(320, 395, smoother(u)); e = orbit(c, az, lerp(2.6, 3.2, u), lerp(14, 22, u)); fwd = c - e; fwd[2] = 0; fwd /= np.linalg.norm(fwd); right = np.cross(fwd, [0, 0, 1]); return e + 0.9 * right, c + 0.9 * right
    def draw2(ov, H, S, T, u, vl, spd, info):
        C.card_gate(ov, S, T, RG, 0, (95, 85), 0.3); C.card_footspeed(ov, S, T, RS, 0, 0.3, "foot LF: reference speed vs estimates", ymax=1.6); C.card_gait(ov, S, T, RC, "both", 0.6, "gait (0.6 s window)")
        d = info; sp_ = d["sp"][0]
        if d["cls"][0] and sp_ > 0.1: C.callout(ov, H, d["foot_w"][0] + [0, 0, 0.12], [f"gate: LF in contact, GRF estimate {d['grf'][0]:.0f} N, steady", f"reference foot speed {sp_:.2f} m/s (> 0.1 m/s)", "force level + steadiness do not see foot motion"], (120, -120), C.CREJ, title="gate accepts a moving foot", tcol=C.CREJ)
    s2 = Seg("moving foot accepted", 40.50, 40.75, rate=0.02, cam=cam2, scene=scene_follow("fine", vel=True, fp_window=1.0, events=True), draw=draw2, title="Failure 2: a moving foot is held", sub="LF at t = 40.61 s: held 37 ms while the foot moves at up to 1.46 m/s (second case: 125.52 s, 1.66 m/s, 3 samples)", boxes=[RC, RG, RS], video="failure cases")
    def cam3(u, T): c = np.array(S.pos[S.idx(21.0)]) + [0, 0, -0.2]; return orbit(c, lerp(240, 300, smoother(u)), lerp(9, 6.5, smoother(u)), lerp(34, 26, u)), c
    def draw3(ov, H, S, T, u, vl, spd, info):
        i = np.arange(0, S.N, 40); tt = S.t[i]; sel = (tt > 16.5) & (tt < 26.5); C.card_title(ov, 1342, 100, "start-anchored displacement error", "DERIVED")
        C.ts_axes(ov, (1372, 126, 1858, 310), 21.5, 5.0, (0, 1.0), [(tt[sel], np.nan_to_num(S.err_anch["off"][i][sel]), (251, 146, 60, 255), 1.8), (tt[sel], np.nan_to_num(S.err_anch["on"][i][sel]), (56, 189, 248, 255), 1.8)], ytx=(0, 0.5, 1.0), fmt="{:.1f}", ylabel="m", ct=T)
        for k, nm, col, off in (("on", "gate ON", C.CON, (-100, -70)), ("off", "gate OFF", C.COFF, (100, 70))):
            e = S.err_at(k, T, True)
            if np.isfinite(e): C.callout(ov, H, S.est_pos(k, T, True) + [0, 0, 0.4], [f"{nm}: {e:.2f} m from GT"], off, col)
        ov.text((60, 90), "no touchdown events while the robot stands and trots in place: the filter dead-reckons the IMU until the first contact update (gated 20.94 s, ungated 21.34 s). Shared by both arms; ATE hides it", 11.5, (203, 213, 225, 255), anchor="la", stroke=1)
    s3 = Seg("stationary start", 16.9, 23.5, rate=0.55, cam=cam3, scene=scene_follow("fine", ghosts=("on", "off"), err_vec=("on", "off"), ghost_est=True, vel=False, fp_window=2.0, events=False), draw=draw3, title="Failure 3: both arms drift at the start", sub="0.78 m at t = 21 s, identical in both arms (my inference: updates need touchdowns)", boxes=[(1330, 92, 1872, 330)], video="failure cases")
    # startup configuration: runs A / B (native bias) vs GT; default config logs nothing
    rA, rB = A_run("A_state_ds"), A_run("B_gate95_ds"); tq = rA["tq"]; gq = rA["gq"]; pB = np.stack([np.interp(tq, rB["tq"], rB["pa"][:, q]) for q in range(3)], 1); ser = {"_t": tq, "gt": gq, "on": pB, "off": rA["pa"]}
    allp = np.vstack([gq, rA["pa"], pB]); c4 = allp.mean(0) * [1, 1, 0] + [0, 0, float(S.gz.mean())]; ext = float(np.ptp(allp[:, :2], axis=0).max())
    def cam4(u, T): return orbit(c4, lerp(235, 300, smoother(u)), ext * 1.25, 36), c4
    def draw4(ov, H, S, T, u, vl, spd, info):
        Tr = CX.trails["fail4"]; j = int(np.clip(np.searchsorted(Tr.t, T), 0, Tr.n - 1)); eo, en = Tr.err["off"][j], Tr.err["on"][j]
        ov.rrect(60, 700, 560, 995, 14, fill=(0, 0, 0, 0)); C.card_title(ov, 72, 710, "start-up configuration pitfalls (runs A, B, I)", "DERIVED")
        ov.text((72, 738), "native bias estimate (bias_recalc_at_start: true)", 12, C.WH, True); ov.text((72, 758), "|gyro| < 0.01 rad/s test fails for the 0.03 rad/s standing robot:", 10.5, C.DIM); ov.text((72, 774), "gyro bias [0.003, -0.014, 0.022] rad/s from 101 moving samples", 10.5, C.DIM)
        ov.text((72, 806), "ATE SE(3), gate OFF", 11, C.DIM); ov.text((300, 802), "17.88 m", 18, C.COFF, True); ov.text((72, 836), "ATE SE(3), gate ON", 11, C.DIM); ov.text((300, 832), "17.28 m", 18, C.CON, True); ov.text((410, 836), "(-3 %: the gate cannot repair a corrupted start)", 9.5, C.MUT)
        ov.text((72, 872), "repo defaults (gate ON, 110 / 100 N, native start-up)", 12, C.WH, True); ov.text((72, 892), "node runs 129.7 s, 1455 contact updates, logs 0 trajectory rows:", 10.5, C.DIM); ov.text((72, 908), "logging starts only after a packet with all 4 feet in contact;", 10.5, C.DIM); ov.text((72, 924), "in a trot the 110 N gate never has all 4 feet in (0.0 % of samples)", 10.5, C.DIM)
        ov.text((72, 954), f"error now:  gate OFF {eo:.1f} m   gate ON {en:.1f} m   (aligned)", 12, C.WH, True)
        for k, nm, col, off in (("on", "gate ON", C.CON, (90, 50)), ("off", "gate OFF", C.COFF, (-90, 50))):
            pk = Tr.P[k][j] + [0, 0, 0.5]; C.callout(ov, H, pk, [nm + f": {Tr.err[k][j]:.1f} m from GT"], off, col)
    def scene4(H, S, T, spd, u, seg):
        Tr = use_trails("fail4", arms=("gt", "on", "off"), curtain=True, r_tube=0.45, vmax=25.0, mode="error", series=ser); Tr.update(T); H.put("ground", G.ground_mesh(c4, zc=float(S.gz.mean()) - 0.01), "lit", rough=1.0); H.lines("grid", [], [], []); return None
    s4 = Seg("start-up", 17.0, 146.0, rate=9.0, cam=cam4, scene=scene4, draw=draw4, title="Failure 4: start-up configuration", sub="native bias estimate corrupts both arms; the repo-default thresholds log no trajectory", boxes=[(60, 700, 560, 995)], video="failure cases")
    return [s1, s2, s3, s4], make_render()
def A_run(tag):
    import sg_analysis as A
    return A.run(tag)

# ================================================================= ABLATION (split screen, identical camera)
def hero2():
    if not hasattr(CX, "H2"): CX.H2 = G.Hero(CX.H.W, CX.H.H, **{})
    return CX.H2
def tr_of(H, name, **kw):
    d = H.__dict__.setdefault("_tr", {})
    for k, t in d.items():
        if k != name: t.update(-1e9)
    if name not in d: d[name] = C.Trails(H, CX.S, name, **kw)
    return d[name]
def build_ablation():
    global HERO_KW
    HERO_KW = dict(W_=1920, H2=2160); import pandas as pd
    m = metrics(); S = D.sim(); cs = pd.read_csv(D.A.DEL / "contact_stats.csv"); cs = cs[(cs.configuration == "P") & cs.robot_flag.isin(["closed", "slipping"])]
    ctr_all = np.array([float(S.pos[:, 0].mean()), float(S.pos[:, 1].mean()), float(S.gz.mean())])
    def sc_follow(H, S, T, spd, u, seg, arm, tr="fine"):
        kw = dict(TRAIL_KW[tr]); kw["arms"] = ("gt", arm); Tr = tr_of(H, tr + arm, **kw); return C.dynamic(H, S, T, spd, arm, Tr, ghosts=(arm,), vel=True, fp_window=3.0, pulse_max=0.7, ghost_alpha=0.30)
    def sc_over(H, S, T, spd, u, seg, arm):
        kw = dict(TRAIL_KW["ov_err"]); kw["arms"] = ("gt", arm); kw["r_tube"] = 0.5; Tr = tr_of(H, "ov" + arm, **kw); return C.dynamic(H, S, T, 1.0, arm, Tr, trail_full=True, vel=False, show_robot=False, cam_c=ctr_all, grid=False)
    BOX = lambda x: [(x + 20, 134, x + 460, 284), (x + 20, 296, x + 460, 420), (x + 20, 850, x + 460, 1000)]
    LB, RB = BOX(0), BOX(960)
    def half(ov, H, S, T, arm, x, info):
        col = C.CON if arm == "on" else C.COFF; nm = "GATE ON  (stability_gate)" if arm == "on" else "GATE OFF  (state: robot contact flag)"
        ov.rrect(x + 20, 98, x + 460, 126, 8, fill=(col[0], col[1], col[2], 50), outline=(col[0], col[1], col[2], 180), w=1); ov.text((x + 34, 104), nm, 13, col, True)
        C.card_gait(ov, S, T, (x + 20, 134, x + 460, 284), "both" if arm == "on" else "ungated", 3.0, "gait: contact set used by the filter"); C.card_speed(ov, S, T, (x + 20, 296, x + 460, 420), arm, 3.0, "foot speed over the contact set")
        r = S.X.on if arm == "on" else S.X.off; j = int(np.searchsorted(r["ut"], T)); mn = int(r["cum_meas"][j - 1]) if j else 0; mv = int(r["cum_mv"][j - 1]) if j else 0; e = S.err_at(arm, T)
        C.card_title(ov, x + 32, 858, "so far", "ESTIMATED"); C.card_counter_row(ov, x + 32, 878, "foot measurements fed to EKF", f"{mn}", col); C.card_counter_row(ov, x + 32, 928, "of which foot > 0.1 m/s", f"{mv}", col, f"({100 * mv / max(mn, 1):.1f} %)"); C.card_counter_row(ov, x + 250, 878, "position error now", f"{e:.2f}" if np.isfinite(e) else "--", col, "m")
        for k in range(4):
            if arm == "off" and info["flag"][k] != 0 and info["sp"][k] > 0.1: C.callout(ov, H, info["foot_w"][k] + [0, 0, 0.3], [f"{D.FEET[k]}: foot {info['sp'][k]:.2f} m/s", "pinned as contact"], (-80, -60), C.CREJ) if False else None
    def draw_split(ov, H, S, T, u, vl, spd, info, extra=None):
        half(ov, H, S, T, "on", 0, info[0]); half(ov, H, S, T, "off", 960, info[1])
    def render(segs, v):
        i, seg, vl, a0 = locate(segs, v); S = CX.S; H1 = CX.H; H2 = hero2(); u = vl / seg.dur if seg.dur > 0 else 0; T = seg.T(vl); spd = seg.speed(T)
        info1 = seg.scene(H1, S, T, spd, u, seg, "on"); info2 = seg.scene(H2, S, T, spd, u, seg, "off"); eye, ctr = camera_for(segs, i, seg, u, T, vl)[:2]; H1.camera(eye, ctr, 42.0); H2.camera(eye, ctr, 42.0)
        img = np.hstack([H1.render(), H2.render()]); chs = []; acc = 0.0
        for s_ in segs: chs.append((acc, s_.name)); acc += s_.dur
        if not hasattr(CX, "vigf"): CX.vigf = (G.vignette(3840, 2160, 0.55) * 256).astype(np.uint16)
        fr = ((img.astype(np.uint16) * CX.vigf) >> 8).astype(np.uint8)
        # soft divider glow
        if not seg.kw.get('nodiv'): fr[:, 1912:1928] = (fr[:, 1912:1928] * 0.35).astype(np.uint8)
        for b in seg.kw.get("boxes", []): card_backing(fr, *b)
        ov = Ov(fr)
        if not seg.kw.get('nodiv'): ov.rect(958.5, 0, 961.5, 1080, (255, 255, 255, 120))
        header(ov, S, "ablation: gate ON vs OFF", T, spd); chapter_card(ov, seg, vl, i, len(segs)); C.scrubber(ov, T, v, total_dur(segs), S, chs)
        if seg.draw: seg.draw(ov, H1, S, T, u, vl, spd, (info1, info2))
        if spd < 0.5: ov.rrect(1100, 30, 1260, 56, 6, fill=(240, 171, 252, 60), outline=(240, 171, 252, 200), w=1); ov.text((1180, 35), f"SLOW MOTION {spd:.2f}x", 11.5, (245, 208, 254, 255), True, anchor="ma")
        out = cv2.cvtColor(cv2.resize(ov.out(), (W, H_), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR); return V.dip(out, fade_factor(segs, i, seg, vl))
    W, H_ = V.W, V.H_
    def cam_a(u, T): return polar(CX.S, T, lerp(222, 160, smoother(u)), lerp(5.6, 4.8, u), lerp(22, 28, smoother(u)), up=-0.25)
    allb = LB + RB
    sa = Seg("same data, one switch", 26.0, 38.0, rate=0.75, cam=cam_a, scene=lambda H, S, T, spd, u, seg, arm: sc_follow(H, S, T, spd, u, seg, arm), draw=draw_split, title="Same robot, same data, one switch", sub="anymal_contact_classifier = stability_gate | state; event logic identical", boxes=allb, video="ablation: gate ON vs OFF")
    def cam_b(u, T): d = CX.S.at(T); c = d["foot_w"][1] + [0, 0, 0.25]; e = orbit(c, lerp(330, 385, smoother(u)), 2.8, 22); return e, c
    sb = Seg("slow motion", 72.0, 73.0, rate=0.5, slow=(72.45, 0.3, 0.06), cam=cam_b, scene=lambda H, S, T, spd, u, seg, arm: sc_follow(H, S, T, spd, u, seg, arm), draw=draw_split, title="Touchdowns the gate removes", sub="RF at t = 72.2 and 72.7 s: measured stance of 33 and 65 ms never reaches the 50 ms dwell", boxes=allb, video="ablation: gate ON vs OFF")
    def cam_c(u, T): return polar(CX.S, T, lerp(205, 150, u), lerp(10, 15, smooth(u)), lerp(38, 30, u), up=-0.4)
    def draw_c(ov, H, S, T, u, vl, spd, info):
        half(ov, H, S, T, "on", 0, info[0]); half(ov, H, S, T, "off", 960, info[1])
    sc = Seg("drift", 16.9, 146.1, rate=8.0, cam=cam_c, scene=lambda H, S, T, spd, u, seg, arm: (lambda Tr: C.dynamic(H, S, T, spd, arm, Tr, ghosts=(arm,), vel=False, fp_window=1.0, pulse_max=0.5, events=False, ghost_alpha=0.45))(tr_of(H, "chase_err" + arm, **dict(TRAIL_KW["chase_err"], arms=("gt", arm)))), draw=draw_c, title="Drift in the same camera", sub="left: gate ON, right: gate OFF; ribbon colour = error to GT (magma 0 - 3 m)", boxes=allb, video="ablation: gate ON vs OFF")
    def cam_d(u, T): return orbit(ctr_all, lerp(300, 250, smoother(u)), 175, 40), ctr_all
    BIG = (300, 130, 1620, 760)
    def bars(ov, x0, y0, w, h, vals, cols, vmax, p, fmt, labels, title, note=""):
        ov.text((x0, y0), title, 12, C.DIM, True); gy1 = y0 + h; n = len(vals); gw = w / n
        for g, (vv, lab) in enumerate(zip(vals, labels)):
            bx = x0 + g * gw
            for q, (vq, cq) in enumerate(zip(vv, cols)):
                bh = (h - 40) * (vq / vmax) * p; xx = bx + 16 + q * 60; ov.rrect(xx, gy1 - 24 - bh, xx + 50, gy1 - 24, 4, fill=cq); ov.text((xx + 25, gy1 - 24 - bh - 17), fmt.format(vq), 11.5, cq, True, anchor="ma")
            ov.text((bx + 76, gy1 - 18), lab, 12, C.WH, True, anchor="ma")
    def draw_d(ov, H, S, T, u, vl, spd, info):
        p = smoother((vl - 0.6) / 2.2); ov.text((BIG[0] + 20, BIG[1] + 12), "the gate lowers the error in every matched pair (one trajectory, deterministic: ratios, not statistics)", 14, C.WH, True); C.chip(ov, BIG[0] + 20, BIG[1] + 38, "DERIVED")
        pairs = [("P  95/85 N", "E_state_zb_ds", "F_gate95_zb_ds"), ("Q  110/100 N", "D_state_noinit_ds", "C_gate_noinit_ds"), ("R  IMU rebuilt", "H_state_noinit_rec", "G_gate_noinit_rec")]
        labs = [p_[0] for p_ in pairs]; ate = [(m.loc[a].ate_se3_rmse_m, m.loc[b].ate_se3_rmse_m) for _, a, b in pairs]; rpe = [(m.loc[a].rpe_5s_trans_rmse_m, m.loc[b].rpe_5s_trans_rmse_m) for _, a, b in pairs]
        bars(ov, BIG[0] + 30, BIG[1] + 90, 600, 440, ate, [C.COFF, C.CON], 2.2, p, "{:.2f}", labs, "ATE SE(3) RMSE [m]"); bars(ov, BIG[0] + 700, BIG[1] + 90, 600, 440, rpe, [C.COFF, C.CON], 0.6, p, "{:.3f}", labs, "RPE over 5 s, translation RMSE [m]")
        for g, (a, b) in enumerate(ate): ov.text((BIG[0] + 30 + g * 200 + 76, BIG[1] + 90 + 440 + 2), f"x{b / a:.2f}", 13, (163, 230, 53, 255), True, anchor="ma")
        ov.rect(BIG[0] + 40, BIG[1] + 600, BIG[0] + 52, BIG[1] + 606, C.COFF); ov.text((BIG[0] + 58, BIG[1] + 594), "gate OFF", 11, C.DIM); ov.rect(BIG[0] + 140, BIG[1] + 600, BIG[0] + 152, BIG[1] + 606, C.CON); ov.text((BIG[0] + 158, BIG[1] + 594), "gate ON", 11, C.DIM)
        ov.text((BIG[0] + 20, BIG[1] + 625), "native start-up bias estimate (run pair N): 17.88 vs 17.28 m; the gate does not repair a corrupted start. Rotation RPE is not improved (the node reads the simulator orientation in both arms).", 10.5, C.MUT)
    sd = Seg("three configurations", 146.1, 146.1, dur=11.0, cam=cam_d, scene=lambda H, S, T, spd, u, seg, arm: C.dynamic(H, S, T, 1.0, arm, tr_of(H, "ov" + arm, **dict(TRAIL_KW["ov_err"], arms=("gt", arm), r_tube=0.5)), trail_full=True, vel=False, show_robot=False, cam_c=ctr_all, grid=False), draw=draw_d, title="Three configurations", sub="P native thresholds scaled to the standing load, Q authors' thresholds, R IMU rebuilt from the 400 Hz state", boxes=[BIG], nodiv=True, video="ablation: gate ON vs OFF")
    def draw_e(ov, H, S, T, u, vl, spd, info):
        p = smoother((vl - 0.6) / 2.0); ov.text((BIG[0] + 20, BIG[1] + 12), "what the gate removes: the robot-flag contact samples (config P, 400 Hz)", 14, C.WH, True); C.chip(ov, BIG[0] + 20, BIG[1] + 38, "DERIVED"); x0 = BIG[0] + 30; wtot = 1250
        rows = [(r.robot_flag, r.gate, r.share_of_flag_contact_pct, r.ref_foot_speed_mean_ms, r.ref_foot_speed_p95_ms, r.moving_pct, r.measured_force_mean_N) for r in cs.itertuples()]
        colr = {("closed", "gate accepts"): (163, 230, 53, 255), ("closed", "gate rejects"): (232, 121, 249, 255), ("slipping", "gate accepts"): (101, 163, 13, 255), ("slipping", "gate rejects"): (192, 38, 211, 255)}; x = x0
        for fl, gt_, share, mean, p95, mvp, fm in rows:
            w = wtot * share / 100 * p; ov.rect(x, BIG[1] + 100, x + w, BIG[1] + 170, colr[(fl, gt_)]); x += w
        ov.text((x0, BIG[1] + 180), "0 %", 9, C.MUT); ov.text((x0 + wtot, BIG[1] + 180), "100 % of the robot-flag contact samples", 9, C.MUT, anchor="ra")
        ov.text((x0, BIG[1] + 215), "robot flag", 11, C.DIM, True); ov.text((x0 + 150, BIG[1] + 215), "gate", 11, C.DIM, True); ov.text((x0 + 330, BIG[1] + 215), "share", 11, C.DIM, True, anchor="ra"); ov.text((x0 + 560, BIG[1] + 215), "foot speed mean / p95 [m/s]", 11, C.DIM, True, anchor="ra"); ov.text((x0 + 760, BIG[1] + 215), "> 0.1 m/s", 11, C.DIM, True, anchor="ra"); ov.text((x0 + 960, BIG[1] + 215), "mean |F| [N]", 11, C.DIM, True, anchor="ra")
        y = BIG[1] + 245
        for fl, gt_, share, mean, p95, mvp, fm in rows:
            ov.rect(x0 - 16, y + 3, x0 - 6, y + 13, colr[(fl, gt_)]); ov.text((x0, y), fl, 13, C.WH); ov.text((x0 + 150, y), gt_, 13, C.WH); ov.text((x0 + 330, y), f"{share:.1f} %", 13, C.WH, anchor="ra", mono=True); ov.text((x0 + 560, y), f"{mean:.3f} / {p95:.3f}", 13, C.WH, anchor="ra", mono=True); ov.text((x0 + 760, y), f"{mvp:.1f} %", 13, C.WH, anchor="ra", mono=True); ov.text((x0 + 960, y), f"{fm:.0f}", 13, C.WH, anchor="ra", mono=True); y += 30
        ov.text((x0, y + 20), "contact samples with foot speed > 0.1 m/s:", 12, C.DIM); ov.text((x0, y + 46), "2.77 %", 30, C.COFF, True); ov.text((x0 + 130, y + 56), "gate OFF", 12, C.DIM); ov.text((x0 + 300, y + 46), "0.68 %", 30, C.CON, True); ov.text((x0 + 420, y + 56), "gate ON", 12, C.DIM)
        ov.text((x0 + 620, y + 20), "foot measurements fed to the EKF (update level):", 12, C.DIM); ov.text((x0 + 620, y + 46), "21 %", 30, C.COFF, True); ov.text((x0 + 720, y + 56), "gate OFF", 12, C.DIM); ov.text((x0 + 860, y + 46), "0.7 %", 30, C.CON, True); ov.text((x0 + 960, y + 56), "gate ON", 12, C.DIM)
        ov.text((x0, y + 100), "the causal link to the ATE is not isolated (no oracle arm was run); 54 % of the foot measurements the ungated arm used are ones the gate would reject.", 10.5, C.MUT)
    se = Seg("what the gate removes", 146.1, 146.1, dur=11.0, cam=lambda u, T: (orbit(ctr_all, lerp(250, 300, smoother(u)), 175, 40), ctr_all), scene=sd.scene, draw=draw_e, title="What the gate removes", sub="contact samples by robot flag and gate decision", boxes=[BIG], nodiv=True, video="ablation: gate ON vs OFF")
    return [sa, sb, sc, sd, se], render

BUILDERS = {"demo": build_demo, "gt_comparison": build_gt, "failure_cases": build_fail, "ablation": build_ablation}
def build(name): return BUILDERS[name]()
if __name__ == "__main__": V.main()
