"""cinematic_gt_comparison.mp4 (v2): live evaluation against the OFFICIAL reference geometry.   python3 scarf_v2_gt.py [--qc i,j,k]
A accuracy: map points (error-coloured, distance to the nearest reference point) appear as their nearest keyframe is fused | B completeness: the display surface of the reference is coloured by distance to the final map,
revealed as the keyframes see it (grey = never viewed) | C summary with P/R curves and the oracle row.  Display liberties: 10 -> 30 Hz poses slerp/lerp; points appear at their nearest keyframe; Poisson display surface (not part of the method)."""
import sys, os
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from scarf_v2_common import *
qc = None
if "--qc" in sys.argv: qc = set(int(x) for x in sys.argv[sys.argv.index("--qc") + 1].split(","))
VDUR = 48.0; N = int(VDUR * FPS); CHAP = [("accuracy: map to reference", 0, 22), ("completeness: reference to map", 22, 40), ("summary", 40, 48)]
PROV = "PROVIDED: poses, depth, reference   ESTIMATED: DA3 depth, map   DERIVED: error maps, 12 m region, viewed mask"
m = S.met.loc["gt_main"]; o = S.met.loc["oracle_gt_depth"]; kdg = S.kd[S.kd.run == "gt_main"].sort_values("t").reset_index(drop=True); ids = S.poses("gt_main")[1]; KP = path[ids]
# ---- data: error-coloured map sample + running metrics
d = S.disp("gt_main"); rng = np.random.default_rng(0); sel = rng.choice(len(d["xyz"]), 1_300_000, replace=False); X, E_, N_ = d["xyz"][sel].astype(np.float64), d["err"][sel], d["nrm"][sel].astype(np.float64)
from scipy.spatial import cKDTree
kfn = cKDTree(KP).query(X, workers=8)[1]; bk = np.minimum(kfn // 5, 29)
rcache = S.recon_cache("gt_main"); kf_all = cKDTree(KP).query(rcache["xyz"].astype(np.float64), workers=8)[1]; e_all = rcache["err"].astype(np.float32)
prec_run = np.array([(e_all[kf_all <= k] < 0.05).mean() if (kf_all <= k).any() else 0 for k in range(146)]); med_run = np.array([np.median(e_all[kf_all <= k]) if (kf_all <= k).any() else 0 for k in range(146)]); cnt_run = np.array([(kf_all <= k).sum() for k in range(146)])
kth = S.ref_thin(); fv = S.first_visible(); dCt = rcache["dC"][kth].astype(np.float32); vist = rcache["vis"][kth]
rec_run = np.array([(dCt[(fv <= k) & vist] < 0.05).mean() if ((fv <= k) & vist).any() else 0 for k in range(146)]); view_run = np.array([(fv <= k).mean() for k in range(146)])
vw = View3D(W, H, ss=float(os.environ.get("SS", 1.0)), fov=52, ao=False)
vw.add("grid", ground_grid(*PD[:, :2].mean(0), z=float(PD[:, 2].mean() - 1.2), half=22, step=2, fadeR=14), lmat(1.0)); vw.add("refg", ground_mesh(0.4), mmat(True))
for b in range(30):
    s_ = bk == b
    if s_.any(): vw.add(f"p{b}", make_pc(D3(X[s_]), err_color(E_[s_], 0.2), N_[s_] * DISP), pmat(5.0, True)); vw.show(f"p{b}", False)
BK = buckets()
for q, (dm_, hm_) in enumerate(BK):
    if hm_ is not None: vw.add(f"dim{q}", dm_, mmat(True)); vw.add(f"heat{q}", hm_, mmat(True)); vw.show(f"dim{q}", False); vw.show(f"heat{q}", False)
def tau_of(t, a, b): return float(np.clip((t - a) / (b - a), 0, 1)) * 58.4
def aerial(t, a0, a1, T0, T1, r, z, tgt=None): ctr = PD.mean(0) if tgt is None else tgt; a = np.radians(a0 + (a1 - a0) * np.clip((t - T0) / (T1 - T0), 0, 1)); return ctr + [r * np.cos(a), r * np.sin(a), z], ctr + [0, 0, -1]
def rA(t):
    for q in range(31): vw.show(f"dim{q}", False); vw.show(f"heat{q}", False)
    vw.show("refg", True); tau = tau_of(t, 0.5, 20.5); k = int(tau / 0.4); [vw.show(f"p{b}", b <= k // 5 or False) for b in range(30) if f"p{b}" in vw.names]
    w = ease(seg(t, 7, 10)) * (1 - ease(seg(t, 15, 18))); e0, c0 = chase(tau, 3.6, 3.2, 1.8); e1, c1 = aerial(t, -40, 160, 0, 22, 19 - 3 * seg(t, 0, 22), 11 - 3 * seg(t, 0, 22)); e = e1 * (1 - w) + e0 * w; c = c1 * (1 - w) + c0 * w; vw.camera(e, c, fov=56); return vw.render()
def rB(t):
    [vw.show(f"p{b}", False) for b in range(30) if f"p{b}" in vw.names]; vw.show("refg", False); tau = tau_of(t, 22.5, 36.5); k = int(tau / 0.4)
    for q in range(31):
        if BK[q][1] is None: continue
        rev = q < 30 and (q * 5 <= k) ; vw.show(f"heat{q}", rev); vw.show(f"dim{q}", not rev)
    e, c = aerial(t, 160, 330, 22, 40, 15 - 2 * seg(t, 22, 40), 9 + 4 * ease(seg(t, 30, 40)), PD.mean(0) + [0, 0, 0.5]); vw.camera(e, c, fov=50); return vw.render()
def rC(t):
    [vw.show(f"p{b}", False) for b in range(30) if f"p{b}" in vw.names]; vw.show("refg", False)
    for q in range(31):
        if BK[q][1] is None: continue
        vw.show(f"heat{q}", True); vw.show(f"dim{q}", False)
    e, c = aerial(t, 330, 450, 40, 48, 17 - 2 * seg(t, 40, 48), 11, PD.mean(0)); vw.camera(e, c, fov=48); return vw.render()
def base(t):
    if t < 21.2: return rA(t), 0
    if t < 22.6: return blend(rA(t), rB(t), ease(seg(t, 21.2, 22.6))), 1
    if t < 39.2: return rB(t), 1
    if t < 40.4: return blend(rB(t), rC(t), ease(seg(t, 39.2, 40.4))), 2
    return rC(t), 2
def blend(a, b, w): return a * (1 - w) + b * w
def tiles(F, tau, a):
    kf = int(np.clip(tau / 0.4, 0, 145)); row = kdg.iloc[kf]; c = depth_cards(int(row.frame))
    for img, lb, x, y in [(c[1], "DA3 depth x frame scale (ESTIMATED)", 1520, 80), (c[2], "provided depth (PROVIDED)", 1520, 330), (c[3], "relative error (DERIVED)", 1520, 580)]:
        F.card(x - 8, y - 8, 336, 248, r=18, alpha=0.6, a=a); F.image(img, x, y + 22, 320, 208, 12, a); F.text(x + 6, y - 2, lb, 13, True, (240, 242, 246), a)
    return row
def curves(F, x, y, w, h, a):
    f = S.fcur; fm = f[f.run == "gt_main"]; fo = f[f.run == "oracle_gt_depth"]; F.card(x, y, w, h, r=20, alpha=0.64, a=a); F.text(x + 16, y + 10, "precision / recall vs threshold", 14, True, (240, 242, 246), a)
    px = lambda th: x + 46 + (w - 70) * th / 0.30; py = lambda v: y + h - 40 - (h - 100) * v
    for gv in (0, .5, 1): F.line((x + 40, int(py(gv))), (x + w - 20, int(py(gv))), (100, 106, 120), 1, a * .7); F.text(x + 34, int(py(gv)) - 8, f"{gv:.1f}", 11, False, (170, 176, 188), a, "ra", False)
    F.line((int(px(0.05)), int(py(0))), (int(px(0.05)), int(py(1))), (200, 200, 210), 1, a * .6); F.text(int(px(0.05)) + 4, int(py(1)), "5 cm", 11, False, (200, 200, 210), a, shadow=False)
    for df_, col, key in [(fm, (86, 180, 233), "precision"), (fm, (230, 159, 0), "recall_viewed"), (fo, (160, 160, 168), "precision")]:
        pts = [(int(px(t_)), int(py(v))) for t_, v in zip(df_.thr_m, df_[key]) if t_ <= 0.30]
        for p_, q_ in zip(pts[:-1], pts[1:]): F.line(p_, q_, col, 2, a)
    F.text(x + 16, y + h - 26, "blue precision, orange recall (viewed), grey oracle precision (PROVIDED depth)", 11, False, (190, 196, 208), a, shadow=False)
def overlay(t, ch, F, vwc):
    scrubber(F, t, VDUR, CHAP, [], 1.0 if t > 1 else 0.0); tag_interp(F)
    F.card(50, 958, 860, 58, r=14, alpha=0.6, shadow=False); F.text(64, 964, PROV, 12, False, (190, 196, 208), 0.95, shadow=False); F.text(64, 984, "FILE MODE: use_slam = false, GT poses given and fixed, NO loop closure. DA3-BASE. One run, no seeds. Metrics: official reference, observable region <= 12 m.", 12, False, (190, 196, 208), 0.95, shadow=False)
    title_card(F, t, 0.2, 3.6, "Evaluation against the official reference", "ScaRF-SLAM on TartanGround P0000: where is the map right, and where is it not?")
    chapter_card(F, t, 4.0, 7.0, "1", "Accuracy: map to reference", "each map point coloured by its distance to the nearest reference point (clipped at 20 cm)")
    chapter_card(F, t, 22.5, 25.5, "2", "Completeness: reference to map", "the reference surface coloured by distance to the final map; grey = never in view of a mapped keyframe")
    chapter_card(F, t, 40.5, 43.5, "3", "Summary")
    a = fade(t, 1, 2, 20.5, 21.5)
    if t < 22.5:
        tau = tau_of(t, 0.5, 20.5); kf = int(np.clip(tau / 0.4, 0, 145)); row = tiles(F, tau, a)
        F.card(60, 800, 600, 140, r=20, alpha=0.62, a=a); stat(F, 84, 812, f"{prec_run[kf]:.3f}", "running precision@5 cm", a, bw=34); stat(F, 330, 812, f"{med_run[kf] * 100:.1f} cm", "running accuracy median", a, bw=34); F.text(84, 900, f"keyframe {kf + 1}/146   map points scored {cnt_run[kf]:,}   depth AbsRel (this keyframe) {row.absrel:.3f}", 12, False, (190, 196, 208), a)
        colorbar(F, 1520, 900, 320, "map accuracy error", "0", "20 cm", a)
    if 22 <= t < 40.6:
        tau = tau_of(t, 22.5, 36.5); kf = int(np.clip(tau / 0.4, 0, 145)); a2 = fade(t, 23, 24, 38.5, 39.8)
        F.card(60, 800, 760, 140, r=20, alpha=0.62, a=a2); stat(F, 84, 812, f"{rec_run[kf]:.3f}", "running recall@5 cm (viewed so far)", a2, bw=34); stat(F, 420, 812, f"{100 * view_run[kf]:.0f}%", "of the reference seen so far", a2, bw=34); F.text(84, 900, f"final: recall@5 viewed {m.recall_5cm_viewed:.3f}; whole region {m.recall_5cm:.3f}; 43% of the reference is never in view", 12, False, (190, 196, 208), a2)
        colorbar(F, 1520, 900, 320, "distance reference to map (magma)", "0", "20 cm", a2); F.text(1520, 930, "grey = never viewed", 12, False, (170, 178, 192), a2)
    if t >= 40:
        a3 = fade(t, 40.6, 41.8, 47.6, 48); n = ease(seg(t, 41, 45))
        F.card(60, 640, 700, 300, r=22, alpha=0.66, a=a3); F.text(84, 654, "ScaRF-SLAM (GT poses) vs the official reference", 16, True, (240, 242, 246), a3)
        for i, (lbl, v, sf) in enumerate([("F1@5 cm viewed", m.f1_5cm_viewed, ".3f"), ("precision@5 cm", m.precision_5cm, ".3f"), ("recall@5 cm viewed", m.recall_5cm_viewed, ".3f")]): stat(F, 84 + i * 220, 690, f"{v * n:{sf}}", lbl, a3, bw=36)
        for i, (lbl, v, sf) in enumerate([("F1@5 whole region", m.f1_5cm, ".3f"), ("Chamfer-L1 viewed (m)", m.chamfer_l1_m_viewed, ".3f"), ("oracle F1@5 viewed", o.f1_5cm_viewed, ".3f")]): stat(F, 84 + i * 220, 790, f"{v * n:{sf}}", lbl, a3, bw=36, col=(245, 246, 250) if i < 2 else (170, 175, 185))
        F.text(84, 890, "oracle = PROVIDED depth with GT poses through the same code: the floor set by the reference, not a method.", 12, False, (190, 196, 208), a3)
        curves(F, 1180, 560, 680, 300, a3)
outp = rq_out(S.V2 / "cinematic_gt_comparison.mp4"); S.V2.mkdir(exist_ok=True); wr = Writer(outp, qc)
for i in rq_range(N):
    if qc is not None and i not in qc: continue
    t = i / FPS; img, ch = base(t); F = Frame(img); F.vignette(); overlay(t, ch, F, vw); wr.add(i, F.out(), S.SCR)
wr.close()
