"""cinematic_demo.mp4 (v2): ScaRF-SLAM on TartanGround P0000 - tracking decoupled from dense mapping, scale consistency.   python3 scarf_v2_demo.py [--qc i,j,k]
chapters: 0 establishing | 1 given poses -> DA3 depth -> submaps | 2 submap-scale pass (before/after morph) | 3 predicted vs PROVIDED depth as a 3D pair | 4 result vs the official reference.
Display-only liberties (stated on screen / README): poses slerp/lerp 10 -> 30 Hz; submap points appear when their nearest submap keyframe is fused; reference surface = Poisson display surface, not part of the method."""
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from scarf_v2_common import *
import pandas as pd
qc = None
if "--qc" in sys.argv: qc = set(int(x) for x in sys.argv[sys.argv.index("--qc") + 1].split(","))
DUR = 84.0; VDUR = 54.0; N = int(VDUR * FPS); CH = [("given poses > DA3 depth > submaps", 6, 34), ("submap scale pass", 34, 54), ("predicted vs provided depth", 54, 68), ("result vs official reference", 68, 84)]
TAU_END = 58.4; PROV = "PROVIDED: poses, depth, reference   ESTIMATED: DA3 depth, clouds, scales   DERIVED: error maps"
m = S.met.loc["gt_main"]; kdg = S.kd[S.kd.run == "gt_main"].sort_values("t").reset_index(drop=True); smg = S.smt[S.smt.run == "gt_main"].sort_values("submap").reset_index(drop=True)
keys = list(np.load(S.E / "gt_main/submaps.npz")["submap_keys"]); kix = {k: j for j, k in enumerate(keys)}; LK = [(kix[a], kix[b], int(n_), int(mx)) for a, b, n_, mx in zip(S.lk.submap_a, S.lk.submap_b, S.lk.n_frame_pairs, S.lk.inliers_max)]
ids = S.poses("gt_main")[1]; ANC = np.array([D3(path[ids[5 * j + 3]]) for j in range(29)])
import os; vw = View3D(W, H, ss=float(os.environ.get("SS", 1.0)), fov=52, ao=os.environ.get("AO", "0") == "1"); d = S.submap_display()
# ---- geometry (added once) ----
mref = mesh_disp(1.0); vw.add("ref", mref, mmat(True)); vw.add("refg", ground_mesh(0.4), mmat(True))
vw.add("grid", ground_grid(*PD[:, :2].mean(0), z=float(PD[:, 2].mean() - 1.2), half=22, step=2, fadeR=14), lmat(1.0))
B, Af, R_, I_, KF, NR = d["before"].astype(np.float64), d["after"], d["rgb"], d["idx"], d["kf"], d["nrm"].astype(np.float64)
lum = (R_ @ np.array([0.3, 0.59, 0.11]))[:, None]; COL = np.array([hue(j) for j in range(29)])[I_] * (0.45 + 0.75 * lum); COL = np.clip(COL, 0, 1); CH_NAMES = {}
for j in range(29):
    for kf in range(5 * j, min(5 * j + 6, 146)):
        sel = np.flatnonzero((I_ == j) & (KF == kf))
        if len(sel): nm = f"c{j}_{kf}"; vw.add(nm, make_pc(D3(B[sel]), COL[sel], NR[sel] * DISP), pmat(5.0, True)); vw.show(nm, False); CH_NAMES[nm] = (j, kf)
CH_BY_KF = {}; [CH_BY_KF.setdefault(kf, []).append((nm, j)) for nm, (j, kf) in CH_NAMES.items()]
for k, v in CH_BY_KF.items(): CH_BY_KF[k] = v
# covisibility arcs (unlit, glow-like)
def arc_pts(a, b): t = np.linspace(0, 1, 28)[:, None]; dist = np.linalg.norm(a - b); return a * (1 - t) + b * t + np.c_[np.zeros(28), np.zeros(28), 1.2 + np.sin(np.pi * t[:, 0]) * (0.5 + 0.16 * dist)]
for q, (ja, jb, npairs, mx) in enumerate(LK): P_ = arc_pts(ANC[ja], ANC[jb]); vw.add(f"arc{q}", tube(P_, np.tile([1.0, 0.70, 0.22], (len(P_), 1)), 0.035, 6), mmat(False)); vw.show(f"arc{q}", False)
LINKS_ORDER = sorted(range(len(LK)), key=lambda q: max(LK[q][0], LK[q][1]))
# buckets of the heat surface for chapter 4
BK = buckets()
for q, (dm, hm) in enumerate(BK):
    if hm is not None: vw.add(f"heat{q}", hm, mmat(True)); vw.show(f"heat{q}", False)
vw.show("grid", True)
def set_albedo(name, a): mt = mmat(True); mt.base_color = [a, a, a, 1.0]; vw.sc.modify_geometry_material(name, mt)
FRU = {}
def traj(upto, col=(0.34, 0.71, 0.91), r=0.075):
    vw.remove("tube"); n = max(3, int(np.searchsorted(TS, upto)) + 1); P_ = PD[:n:2] if n > 6 else PD[:3]; vw.add("tube", tube(P_, np.tile(col, (len(P_), 1)), r, 8), mmat(True))
def robot(t):
    T = PI(t); Tdisp = np.eye(4); Tdisp[:3, :3] = np.diag(DISP) @ T[:3, :3]; Tdisp[:3, 3] = T[:3, 3] * DISP; a, b = frustum_lines(Tdisp, 0.7); vw.remove("fru"); vw.add("fru", lineset(a, b, [1.0, 0.95, 0.6]), lmat(3.0)); vw.remove("rob"); vw.add("rob", sphere_mesh(Tdisp[:3, 3], 0.16, [1.0, 0.95, 0.6]), mmat(False))
def hide_robot(): vw.remove("fru"); vw.remove("rob")
def cap_chunks(kfmax, scale=None):
    for nm, (j, kf) in CH_NAMES.items(): vw.show(nm, kf <= kfmax)
def chunk_tf(sc):
    for nm, (j, kf) in CH_NAMES.items(): vw.xform(nm, submap_transform(j, sc[j]) if sc is not None else np.eye(4))
# reference: stills for ch3
def aerial(t, a0=-35, a1=40, T0=0, T1=1, r=26, z=15): ctr = PD.mean(0); a = np.radians(a0 + (a1 - a0) * (t - T0) / (T1 - T0)); return ctr + [r * np.cos(a), r * np.sin(a), z], ctr + [0, 0, -1]
SH_MAIN = None
# ---- chapter renderers: each sets the scene state and renders with its own camera; returns RGB float, camera tag
def r0(t):
    for q in range(31): vw.show(f"heat{q}", False)
    vw.show("ref", True); vw.show("refg", False); set_albedo("ref", 0.8); cap_chunks(-1); traj(1e9); hide_robot(); [vw.show(f"arc{q}", False) for q in range(len(LK))]
    e, c = aerial(t, -50, 10, 0, 7, r=30 - 3 * t / 7, z=17 - 2 * t / 7); vw.camera(e, c); return vw.render()
def tauof(t): return (t - 6) / 28.0 * TAU_END
def r1(t):
    for q in range(31): vw.show(f"heat{q}", False)
    vw.show("ref", False); vw.show("refg", True); tau = tauof(np.clip(t, 6, 34)); cap_chunks(int(tau / 0.4)); chunk_tf(None); traj(tau); robot(tau); [vw.show(f"arc{q}", False) for q in range(len(LK))]
    w = ease(seg(t, 15, 19)) * (1 - ease(seg(t, 27, 31))); e0, c0 = chase(tau, 3.2, 2.4, 1.6); e1, c1 = aerial(t, -30, 55, 6, 34, r=22, z=14); c1 = spath(tau) * 0.6 + PD.mean(0) * 0.4; e = e0 * (1 - w) + e1 * w; c = c0 * (1 - w) + c1 * w; vw.camera(e, c, fov=60 - 8 * w); return vw.render()
SC_CAM = CamPath([(34, *aerial(34, 55, 55, 34, 54, 22, 14)), (41, *aerial(41, 100, 100, 34, 54, 14, 6.5)), (48, *aerial(48, 200, 200, 34, 54, 14, 7.0)), (54, *aerial(54, 250, 250, 34, 54, 24, 16))])
def sc_state(t):
    """submap scale used at time t: 1 until 41 s, eases to the applied value by 49 s"""
    k = ease(seg(t, 41, 49)); return 1.0 + (smg.scale_applied.values - 1.0) * k
def r2(t):
    for q in range(31): vw.show(f"heat{q}", False)
    vw.show("ref", False); vw.show("refg", True); cap_chunks(145); chunk_tf(sc_state(t)); traj(1e9, r=0.06); hide_robot(); nl = int(len(LK) * ease(seg(t, 35, 41)) + 1e-9)
    shown = set(LINKS_ORDER[:nl]); [vw.show(f"arc{q}", q in shown and t < 54.5) for q in range(len(LK))]
    e, c = SC_CAM(t); vw.camera(e, c, fov=55); return vw.render()
PAIR = {}
def pair_for(k):
    if k in PAIR: return PAIR[k]
    Pp, Pg, rgb, rel, valid, p, g, row = S.dep_pair(k); ok = valid & (g < 12.0); mk = ok; mkd = D3(Pg[mk]); mp_ = D3(Pp[mk])
    rng = np.random.default_rng(1); li = np.flatnonzero(ok.ravel()); li = rng.choice(li, 260, replace=False); a_, b_ = D3(Pp.reshape(-1, 3)[li]), D3(Pg.reshape(-1, 3)[li]); PAIR[k] = dict(g=mkd, p=mp_, rel=rel[mk], rgb=rgb[mk], lines=(a_, b_), row=row, cards=depth_cards(k), Tk=Tcam[k])
    return PAIR[k]
KA, KB = 269, 453; CUR = {"k": None}
def load_pair(k):
    if CUR["k"] == k: return
    pr = pair_for(k)
    for nm in ("pg", "pp", "pl"): vw.remove(nm)
    vw.add("pg", make_pc(pr["g"], rgb01(OI["sky"]) * 0.9), pmat(5.0, False)); vw.add("pp", make_pc(pr["p"], err_color(pr["rel"], 0.5)), pmat(5.0, False)); vw.add("pl", lineset(*pr["lines"], [0.9, 0.9, 0.95]), lmat(1.0)); CUR["k"] = k
def r3(t):
    for q in range(31): vw.show(f"heat{q}", False)
    kk = KA if t < 61 else KB; load_pair(kk); pr = pair_for(kk); vw.show("ref", False); vw.show("refg", False); cap_chunks(-1); [vw.show(f"arc{q}", False) for q in range(len(LK))]; vw.remove("tube")
    Tk = pr["Tk"]; Td = np.eye(4); Td[:3, :3] = np.diag(DISP) @ Tk[:3, :3]; Td[:3, 3] = Tk[:3, 3] * DISP; a, b = frustum_lines(Td, 0.9); vw.remove("fru"); vw.add("fru", lineset(a, b, [1.0, 0.95, 0.6]), lmat(3.0))
    cpos = Td[:3, 3]; fw = Td[:3, 2]; fw = fw / np.linalg.norm(fw); rt = np.cross(fw, [0, 0, 1]); rt /= np.linalg.norm(rt); u = ease(seg(t, 54 if kk == KA else 61, 61 if kk == KA else 68)); tgt = cpos + fw * 5.0
    e = cpos - fw * (2.0 - 5.0 * u) + rt * (9.0 * u) + [0, 0, 1.0 + 3.5 * u]; vw.camera(e, tgt, fov=60 - 10 * u); return vw.render()
def r4(t):
    vw.show("ref", False); vw.show("refg", False); [vw.show(f"heat{q}", BK[q][1] is not None) for q in range(31)]; cap_chunks(-1); [vw.show(f"arc{q}", False) for q in range(len(LK))]; traj(1e9, (0.95, 0.95, 0.98), 0.05); hide_robot()
    e, c = aerial(t, 5, 95, 68, 84, r=24 - 3 * ease(seg(t, 68, 84)), z=15 - 3 * ease(seg(t, 68, 84))); vw.camera(e, c, fov=50); return vw.render()
def blend(a, b, w): return a * (1 - w) + b * w
def base(t):
    if t < 5.5: return r0(t), 0
    if t < 6.5: w = ease(seg(t, 5.5, 6.5)); return blend(r0(t), r1(t), w), 1
    if t < 34: return r1(t), 1
    if t < 34.8: return blend(r1(t), r2(t), ease(seg(t, 34, 34.8))), 2
    if t < 54: return r2(t), 2
    if t < 54.8: return blend(r2(t), r3(t), ease(seg(t, 54, 54.8))), 3
    if t < 61: return r3(t), 3
    if t < 67.4: return r3(t), 3
    if t < 68.8: return blend(r3(t), r4(t), ease(seg(t, 67.4, 68.8))), 4
    return r4(t), 4
# ---- overlays
def pip(F, t, tau):
    k = int(np.clip(round(tau * 10), 0, 588)); kfi = int(np.clip(tau / 0.4, 0, 145)); row = kdg.iloc[kfi]; cards = depth_cards(int(row.frame)); a = fade(t, 6.6, 7.6, 32.6, 33.6)
    rgb = seq.image(k); tiles = [(rgb, "RGB frame (input)", "PROVIDED", 1530, 70), (cards[1], f"DA3 depth x {row.frame_scale:.3f}", "ESTIMATED", 1480, 372), (cards[2], "PROVIDED depth", "PROVIDED", 1530, 674)]
    for img, lb, pv, x, y in tiles:
        F.card(x - 8, y - 8, 376, 316, r=20, alpha=0.6, a=a); F.image(img, x, y + 24, 360, 270, 14, a); F.text(x + 8, y, lb, 14, True, (240, 242, 246), a); provenance_chip(F, x + 360 - (int(font(12, True).getlength(pv)) + 24), y, pv, a)
    for img, lb, pv, x, y in tiles: pass
    return row, a
def stage_chips(F, t, a):
    names = ["poses (given)", "DA3 depth", "frame scale", "fuse submap"]; ph = int((t * 3.3) % 4); x = 640
    for i, n_ in enumerate(names): act = i == ph; F.card(x + i * 180, 70, 170, 34, r=17, alpha=0.7 if act else 0.5, tint=(30, 80, 60) if act else (14, 16, 24), a=a, shadow=False); F.text(x + i * 180 + 85, 78, n_, 15, act, (255, 255, 255) if act else (160, 168, 184), a, "ma", False)
    F.text(x + 360, 110, "stage highlight is schematic", 12, False, (150, 158, 172), a, "ma", False)
def overlay(t, ch, F, vwc):
    tau = tauof(np.clip(t, 6, 34)); scrubber(F, t, DUR, CH, [], 1.0 if t > 4 else 0.0)
    F.card(50, 958, 820, 58, r=14, alpha=0.6, shadow=False); F.text(64, 964, PROV, 12, False, (190, 196, 208), 0.95, shadow=False); F.text(64, 984, "FILE MODE: use_slam = false, poses given and fixed, NO loop closure. DA3-BASE. One run, no seeds. Display: submap points within 7 m of the path.", 12, False, (190, 196, 208), 0.95, shadow=False)
    tag_interp(F)
    title_card(F, t, 0.3, 5.6, "ScaRF-SLAM on TartanGround P0000", "tracking decoupled from dense mapping  |  scale-consistent submaps  |  scored against the official reference geometry")
    if t > 6:
        chapter_card(F, t, 6.0, 9.0, "1", "Given poses > DA3 depth > submaps", "colour = submap; each 6-view batch fused as it arrives (3x real time)")
        chapter_card(F, t, 34.0, 37.5, "2", "Submap scale pass", "covisibility links (31) tie the submaps; one scale per submap about its anchor camera")
        chapter_card(F, t, 54.0, 57.5, "3", "Predicted vs provided depth", "DA3 depth (error-coloured) and PROVIDED depth, both back-projected with the GT pose")
        chapter_card(F, t, 68.0, 71.5, "4", "Result vs the official reference", "reference surface coloured by distance to the map (grey = never viewed)")
    if 6 <= t < 34.5:
        row, a = pip(F, t, tau); kfi = int(np.clip(tau / 0.4, 0, 145)); done = min(29, max(0, (kfi - 0) // 5)); ar = kdg.absrel.values[:kfi + 1].mean(); stage_chips(F, t, fade(t, 7, 8, 32, 33))
        a2 = fade(t, 7, 8, 32, 33); F.card(60, 820, 560, 120, r=20, alpha=0.6, a=a2); stat(F, 84, 832, f"{kfi + 1}/146", "keyframes mapped", a2, bw=34); stat(F, 260, 832, f"{done}/29", "submaps complete", a2, bw=34); stat(F, 410, 832, f"{ar:.3f}", "running AbsRel (mean)", a2, bw=34)
        F.text(84, 908, f"DA3 AbsRel this keyframe {row.absrel:.3f}", 14, False, (200, 206, 216), a2)
    if 34 <= t < 54.8: ov2(t, F, vwc)
    if 54 <= t < 68.8: ov3(t, F, vwc)
    if t >= 67.4: ov4(t, F)
def dotplot(F, t, a):
    x0, y0, w, h = 60, 560, 600, 250; F.card(x0, y0, w, h, r=20, alpha=0.62, a=a); F.text(x0 + 18, y0 + 12, "scale per submap: applied (ScaRF) vs oracle (needs the reference, diagnostic)", 14, True, (240, 242, 246), a)
    px = lambda j: x0 + 40 + j * (w - 70) / 28; py = lambda s_: y0 + h - 40 - (s_ - 0.88) / (1.16 - 0.88) * (h - 100)
    for gv in (0.9, 1.0, 1.1): F.line((x0 + 30, int(py(gv))), (x0 + w - 20, int(py(gv))), (110, 116, 130) if gv != 1.0 else (170, 176, 190), 1, a * 0.7); F.text(x0 + 24, int(py(gv)) - 8, f"{gv:.1f}", 11, False, (170, 176, 188), a, "ra", False)
    n = int(29 * ease(seg(t, 41, 49)) + 0.999)
    for j in range(29):
        F.dot((int(px(j)), int(py(smg.scale_oracle[j]))), 4, (230, 159, 0), a * 0.9, ring=False)
        if j < n: F.dot((int(px(j)), int(py(smg.scale_applied[j]))), 5, (86, 180, 233), a, ring=False)
    F.text(x0 + w - 18, y0 + 12 + 24, "applied", 13, True, (86, 180, 233), a, "ra"); F.text(x0 + w - 18, y0 + 12 + 42, "oracle", 13, True, (230, 159, 0), a, "ra"); F.text(x0 + 18, y0 + h - 26, "Spearman(applied, oracle) = 0.54, n = 29", 12, False, (180, 188, 200), a)
def ov2(t, F, vwc):
    a = fade(t, 34.6, 36, 52.5, 54.2); nl = int(len(LK) * ease(seg(t, 35, 41)) + 1e-9); sc = sc_state(t); k = ease(seg(t, 41, 49))
    F.card(1330, 860, 530, 90, r=20, alpha=0.62, a=a); stat(F, 1354, 868, f"{nl}/31", "covisibility links (71 frame pairs)", a, bw=34); stat(F, 1590, 868, f"{sc.min():.3f}-{sc.max():.3f}", "submap scale range", a, bw=34)
    if t > 40.5: dotplot(F, t, fade(t, 40.5, 42, 52.5, 54.2))
    # callouts anchored on submaps (projected)
    jmax, jmin = int(np.argmax(smg.scale_applied)), int(np.argmin(smg.scale_applied)); P_, z = vwc.project(np.array([ANC[jmax] + [0, 0, 2.5], ANC[jmin] + [0, 0, 2.5]]))
    if t > 43 and (z > 0).all():
        a3 = fade(t, 43, 44.5, 52.5, 54)
        F.callout(P_[0], (min(max(P_[0][0] + 40, 60), W - 360), max(P_[0][1] - 110, 150)), [f"submap {jmax}: scale {1 + (smg.scale_applied[jmax] - 1) * k:.3f}", f"oracle {smg.scale_oracle[jmax]:.3f}; median error {smg.med_err_before[jmax] * 100:.1f} > {smg.med_err_after[jmax] * 100:.1f} cm"], (255, 214, 120), a3)
        F.callout(P_[1], (min(max(P_[1][0] + 40, 60), W - 360), min(P_[1][1] + 70, 640)), [f"submap {jmin}: scale {1 + (smg.scale_applied[jmin] - 1) * k:.3f}", f"oracle {smg.scale_oracle[jmin]:.3f}"], (160, 220, 255), a3)
    if t > 36.5 and t < 41:
        q = LINKS_ORDER[max(0, nl - 1)]; ja, jb, npairs, mx = LK[q]; mid = (ANC[ja] + ANC[jb]) / 2 + [0, 0, 1.2 + 0.5 + 0.16 * np.linalg.norm(ANC[ja] - ANC[jb])]; pp, zz = vwc.project(mid[None])
        if zz[0] > 0: F.callout(pp[0], (min(max(pp[0][0] + 30, 60), W - 380), max(pp[0][1] - 90, 160)), [f"link {ja}-{jb}", f"{npairs} frame pair(s), best {mx} inlier matches"], (255, 190, 80), fade(t, 36.5, 37.2, 40, 41))
    a4 = fade(t, 49.5, 50.5, 53.4, 54.4)
    if a4 > 0: F.card(700, 90, 880, 140, r=22, alpha=0.7, a=a4); F.text(728, 104, "Does the step help? Not on these data.", 22, True, (255, 214, 120), a4); F.text(728, 140, f"median distance to reference over submap points: {m.submap_med_err_before_m * 100:.2f} > {m.submap_med_err_after_m * 100:.2f} cm;  better in 15/29 submaps", 16, False, (235, 238, 244), a4); F.text(728, 168, "F1@5 cm (viewed): 0.560 with the step vs 0.593 without (single run per row, no seeds)", 16, False, (235, 238, 244), a4); F.text(728, 196, "morph = scaling about each anchor camera, exactly the applied scale; the whole pass is a reconstruction from the dumps, not a recording", 12, False, (160, 168, 184), a4)
def ov3(t, F, vwc):
    kk = KA if t < 61 else KB; pr = pair_for(kk); row = pr["row"]; a = fade(t, 54.6, 56, 67, 68.4); rgb, pc, gc, ec, _ = pr["cards"]
    for img, lb, x, y in [(rgb, "RGB", 1500, 70), (pc, "DA3 x frame scale", 1500, 350), (gc, "PROVIDED depth", 1500, 630)]:
        F.card(x - 8, y - 8, 336, 268, r=18, alpha=0.6, a=a); F.image(img, x, y + 22, 320, 232, 12, a); F.text(x + 6, y - 2, lb, 14, True, (240, 242, 246), a)
    F.card(60, 820, 760, 120, r=20, alpha=0.62, a=a); stat(F, 84, 832, f"{row.absrel:.3f}", "AbsRel (this keyframe)", a, bw=34); stat(F, 290, 832, f"{row.rmse:.2f} m", "RMSE", a, bw=34); stat(F, 470, 832, f"{row.delta125:.3f}", "delta < 1.25", a, bw=34); stat(F, 650, 832, f"frame {int(row.frame)}", f"t = {row.t:.1f} s", a, bw=26)
    F.card(840, 830, 440, 100, r=18, alpha=0.62, a=a); F.text(860, 838, "blue = PROVIDED depth back-projected", 14, False, (86, 180, 233), a); F.text(860, 862, "colour = DA3 depth relative error (0-50 %)", 14, False, (235, 238, 244), a); F.text(860, 886, "white segments = same pixel, DA3 vs provided", 14, False, (235, 238, 244), a)
    cb_ = np.linspace(0, 1, 160); bar = (err_color(cb_ * 0.5, 0.5)[None] * 255)[:, :, ::-1]; roi = F.im[912:920, 1090:1250]; roi[:] = roi * (1 - a) + np.repeat(bar, 8, 0) * a
def ov4(t, F):
    a = fade(t, 68.6, 70, 99, 100); n = ease(seg(t, 69, 76))
    F.card(60, 640, 640, 290, r=22, alpha=0.66, a=a); F.text(84, 654, "ScaRF-SLAM vs the official reference (GT poses, observable region)", 16, True, (240, 242, 246), a)
    for i, (lbl, val, sf) in enumerate([("F1@5 cm viewed", m.f1_5cm_viewed, ".3f"), ("precision@5 cm", m.precision_5cm, ".3f"), ("recall@5 cm viewed", m.recall_5cm_viewed, ".3f")]): stat(F, 84 + i * 200, 690, f"{val * n:{sf}}", lbl, a, bw=36)
    for i, (lbl, val, sf) in enumerate([("accuracy median (cm)", m.accuracy_median_m * 100, ".1f"), ("Chamfer-L1 viewed (m)", m.chamfer_l1_m_viewed, ".3f"), ("depth AbsRel", m.depth_absrel_mean, ".3f")]): stat(F, 84 + i * 200, 790, f"{val * n:{sf}}", lbl, a, bw=36)
    F.text(84, 886, "no scale step: F1@5 viewed 0.593;  frame scale only 0.593, no scale optimisation 0.575.  H1 (scale step helps) refuted on these data.", 13, False, (255, 214, 120), a)
    colorbar(F, 1380, 900, 440, "distance reference to map (magma, clipped at 20 cm)", "0 cm", "20 cm", a); F.text(1380, 930, "grey = never in view of a mapped keyframe (43%)", 13, False, (170, 178, 192), a)
    a5 = fade(t, 80, 81, 83.6, 84); F.text(W // 2, 520, "", 20, False, (255, 255, 255), 0)
    if a5 > 0: F.card(560, 380, 800, 120, r=24, alpha=0.7, a=a5); F.text(W // 2, 396, "ScaRF-SLAM: tracking is an input; the map is only as good as the poses", 24, True, (245, 246, 250), a5, "ma"); F.text(W // 2, 440, "F1@5 viewed: GT 0.560 > 0.1 m noise 0.506 > 0.3 m noise 0.327 > KISS-ICP 0.146", 18, False, (200, 210, 225), a5, "ma")
# ---- main loop
outp = rq_out(S.V2 / "cinematic_demo.mp4"); wr = Writer(outp, qc); S.V2.mkdir(exist_ok=True); Scr = S.SCR
for i in rq_range(N):
    if qc is not None and i not in qc: continue
    t = i / FPS * DUR / VDUR; img, ch = base(t); vwc = vw
    F = Frame(img); F.vignette(); overlay(t, ch, F, vwc); wr.add(i, F.out(), Scr)
wr.close()
