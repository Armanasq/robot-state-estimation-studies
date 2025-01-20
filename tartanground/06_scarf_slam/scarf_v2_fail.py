"""cinematic_failure_cases.mp4 (v2): 1 worst depth keyframes as 3D pairs | 2 where the map is wrong (worst 2 m cells) | 3 the scale step makes a submap worse (before/after morph) | 4 the KISS-ICP pose collapse.   python3 scarf_v2_fail.py [--qc i,j,k]
Diagnosis text for the glazed windows is the report's (by inspection of the images); the numbers shown next to it are measured here from the dumps."""
import sys, os
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from scarf_v2_common import *
from scipy.spatial import cKDTree
pd = S.pd; qc = None
if "--qc" in sys.argv: qc = set(int(x) for x in sys.argv[sys.argv.index("--qc") + 1].split(","))
VDUR = 48.0; N = int(VDUR * FPS); CHAP = [("worst depth keyframes", 0, 17), ("worst map cells", 17, 29), ("scale-step failure", 29, 40), ("KISS-ICP collapse", 40, 48)]
PROV = "PROVIDED: poses, depth, reference   ESTIMATED: DA3 depth, map, KISS-ICP poses   DERIVED: error maps, oracle scale, class labels"
m = S.met.loc["gt_main"]; mk = S.met.loc["kiss"]; kdg = S.kd[S.kd.run == "gt_main"].sort_values("t").reset_index(drop=True); smg = S.smt[S.smt.run == "gt_main"].sort_values("submap").reset_index(drop=True); ids = S.poses("gt_main")[1]
vw = View3D(W, H, ss=float(os.environ.get("SS", 1.0)), fov=55, ao=False); rng = np.random.default_rng(0)
vw.add("refg", ground_mesh(0.4), mmat(True))
WORST = [100, 80, 68]; PAIRS = {}; info = {}
for k_ in WORST:
    Pp, Pg, rgb, rel, valid, p, g, row = S.dep_pair(k_); ok = valid & (g < 12.0); mkk = ok; pp, pg = D3(Pp[mkk]), D3(Pg[mkk]); li = rng.choice(np.flatnonzero(ok.ravel()), 300, replace=False)
    vw.add(f"pg{k_}", make_pc(pg, rgb01(OI["sky"]) * 0.9), pmat(5.0, False)); vw.add(f"pp{k_}", make_pc(pp, err_color(rel[mkk], 0.5)), pmat(5.0, False)); vw.add(f"pl{k_}", lineset(D3(Pp.reshape(-1, 3)[li]), D3(Pg.reshape(-1, 3)[li]), [0.92, 0.92, 0.96]), lmat(1.0))
    for nm in ("pg", "pp", "pl"): vw.show(f"{nm}{k_}", False)
    hi = (rel > 0.5) & valid; info[k_] = dict(row=row, cards=depth_cards(k_), anchor=D3(Pp[hi]).mean(0) if hi.any() else D3(Pp[valid]).mean(0), d0=float(np.clip(np.median(g[valid]), 1.0, 4.0)), gt_med=float(np.median(g[hi])) if hi.any() else 0, da_med=float(np.median(p[hi])) if hi.any() else 0, frac=float(hi.mean()), Tk=Tcam[k_])
# map error clouds (display filter: within 7 m of the path)
def map_cloud(run, name, n=1_000_000):
    d = S.disp(run); sel = rng.choice(len(d["xyz"]), min(n, len(d["xyz"])), replace=False); X, E_, N_ = d["xyz"][sel].astype(np.float64), d["err"][sel], d["nrm"][sel].astype(np.float64); kk = cKDTree(path).query(X, workers=8)[0] <= 7.0
    vw.add(name, make_pc(D3(X[kk]), err_color(E_[kk], 0.2), N_[kk] * DISP), pmat(5.0, True)); vw.show(name, False)
map_cloud("gt_main", "map_gt"); map_cloud("kiss", "map_kiss")
rc = S.recon_cache("gt_main"); Xc = rc["xyz"].astype(np.float64); ec = rc["err"].astype(np.float32); df = pd.DataFrame(dict(gx=np.floor(Xc[:, 0] / 2).astype(int), gy=np.floor(Xc[:, 1] / 2).astype(int), e=ec)).groupby(["gx", "gy"]).e.agg(["median", "count"]).reset_index()
CELLS = df[df["count"] > 1500].sort_values("median", ascending=False).head(5).reset_index(drop=True); zc0 = float(path[:, 2].mean())
for q, r in CELLS.iterrows():
    x0, y0 = r.gx * 2.0, r.gy * 2.0; c = np.array([[x0, y0], [x0 + 2, y0], [x0 + 2, y0 + 2], [x0, y0 + 2]]); lo = np.c_[c, np.full(4, zc0 - 2.0)]; hi_ = np.c_[c, np.full(4, zc0 + 4.0)]
    A_ = np.vstack([lo, hi_, lo]); B_ = np.vstack([np.roll(lo, -1, 0), np.roll(hi_, -1, 0), hi_]); vw.add(f"cell{q}", lineset(D3(A_), D3(B_), [0.34, 0.71, 0.91]), lmat(3.0)); vw.show(f"cell{q}", False)
cl = S.cls.sort_values("accuracy_median_m", ascending=False).head(5)
# scale-step failure: submaps 9-11, error before / after (cache sub_gt_main), morph
sm = A.submap_sample("gt_main", 40000); WJ = int(np.argmax((smg.med_err_after - smg.med_err_before).values)); selj = np.isin(sm["idx"], [WJ - 1, WJ, WJ + 1]); SB, SA, EB, EA, IJ = D3(sm["before"][selj]), D3(sm["after"][selj]), sm["eb"][selj], sm["ea"][selj], sm["idx"][selj]
CJ = SB[IJ == WJ].mean(0); ANCW = D3(path[ids[5 * WJ + 3]]); rowW = smg.iloc[WJ]
# KISS: tubes + connectors
_, idk, Tk_ = S.poses("kiss"); PEk = S.pose_err("kiss"); Pk = D3(Tk_[:, :3, 3]); Pg_k = D3(path[idk]); colk = np.asarray(matplotlib.colormaps["viridis"](np.clip(PEk / 4.0, 0, 1)))[:, :3]
vw.add("gtp", tube(PD[::2], np.tile([0.92, 0.94, 0.98], (len(PD[::2]), 1)), 0.045, 6), mmat(False)); vw.add("kissp", tube(Pk, colk, 0.09, 6), mmat(False)); vw.add("conn", lineset(Pg_k, Pk, colk), lmat(1.5))
for nm in ("gtp", "kissp", "conn"): vw.show(nm, False)
def aerial(t, a0, a1, T0, T1, r, z, tgt=None): ctr = PD.mean(0) if tgt is None else tgt; a = np.radians(a0 + (a1 - a0) * np.clip((t - T0) / (T1 - T0), 0, 1)); return ctr + [r * np.cos(a), r * np.sin(a), z], ctr + [0, 0, -1]
def hide_all():
    for k_ in WORST:
        for nm in ("pg", "pp", "pl"): vw.show(f"{nm}{k_}", False)
    for nm in ("map_gt", "map_kiss", "gtp", "kissp", "conn", "refg"): vw.show(nm, False)
    for q in range(5): vw.show(f"cell{q}", False)
    vw.remove("morph"); vw.remove("anc"); vw.remove("fru")
SEG = [(0, 5.6, 100), (5.6, 11.2, 80), (11.2, 17, 68)]
def r1(t):
    hide_all(); k_ = [s[2] for s in SEG if s[0] <= t < s[1] or (s[1] == 17 and t >= 17)][0]; a0 = [s[0] for s in SEG if s[2] == k_][0]; [vw.show(f"{nm}{k_}", True) for nm in ("pg", "pp", "pl")]
    i = info[k_]; Td = np.eye(4); Td[:3, :3] = np.diag(DISP) @ i["Tk"][:3, :3]; Td[:3, 3] = i["Tk"][:3, 3] * DISP; a, b = frustum_lines(Td, 0.9); vw.add("fru", lineset(a, b, [1.0, 0.95, 0.6]), lmat(3.0))
    cpos = Td[:3, 3]; fw = Td[:3, 2] / np.linalg.norm(Td[:3, 2]); rt = np.cross(fw, [0, 0, 1]); rt /= np.linalg.norm(rt); u = ease(seg(t, a0 + 0.4, a0 + 5.0)); d0 = i['d0']; tgt = cpos + fw * d0
    vw.camera(cpos - fw * (0.5 * d0 - 0.9 * d0 * u) + rt * (2.4 * d0 * u) + [0, 0, 0.3 * d0 + 0.8 * d0 * u], tgt, fov=60 - 6 * u); return vw.render(), k_
def r2(t):
    hide_all(); vw.show("map_gt", True); vw.show("refg", True); [vw.show(f"cell{q}", True) for q in range(5)]; u = ease(seg(t, 17, 29)); cell = CELLS.iloc[min(4, int((t - 17.5) / 2.2))]; tg = D3(np.array([cell.gx * 2 + 1, cell.gy * 2 + 1, zc0]))
    e, c = aerial(t, -10 + 200 * u, 0, 0, 1, 17 - 6 * ease(seg(t, 24, 29)), 11 - 4 * ease(seg(t, 24, 29)), PD.mean(0) * (1 - ease(seg(t, 22, 29))) + tg * ease(seg(t, 22, 29))); vw.camera(e, c, fov=52, ao=False); return vw.render(), None
def r3(t):
    hide_all(); vw.show("refg", True); s = ease(seg(t, 31, 35)); P = SB * (1 - s) + SA * s; E_ = EB * (1 - s) + EA * s; pcd = make_pc(P, err_color(E_, 0.2)); vw.add("morph", pcd, pmat(9.0, False)); vw.add("anc", sphere_mesh(ANCW, 0.07, [1, 1, 1]), mmat(False))
    e, c = aerial(t, 10 + 120 * ease(seg(t, 29, 40)), 0, 0, 1, 8.0 - 2.0 * ease(seg(t, 29, 36)), 4.5, CJ * 0.7 + ANCW * 0.3); vw.camera(e, c, fov=55, ao=False); return vw.render(), s
def r4(t):
    hide_all(); vw.show("map_kiss", True); vw.show("gtp", True); vw.show("kissp", True); vw.show("conn", True); vw.show("refg", True)
    e, c = aerial(t, 200 + 110 * ease(seg(t, 40, 48)), 0, 0, 1, 20 - 3 * ease(seg(t, 40, 48)), 12 - 2 * ease(seg(t, 40, 48)), PD.mean(0)); vw.camera(e, c, fov=52, ao=False); return vw.render(), None
def blend(a, b, w): return a * (1 - w) + b * w
def base(t):
    if t < 17: return r1(t)[0], 0
    if t < 17.8: return blend(r1(16.99)[0], r2(t)[0], ease(seg(t, 17, 17.8))), 1
    if t < 29: return r2(t)[0], 1
    if t < 29.8: return blend(r2(28.99)[0], r3(t)[0], ease(seg(t, 29, 29.8))), 2
    if t < 40: return r3(t)[0], 2
    if t < 40.8: return blend(r3(39.99)[0], r4(t)[0], ease(seg(t, 40, 40.8))), 3
    return r4(t)[0], 3
def overlay(t, ch, F):
    scrubber(F, t, VDUR, CHAP, [], 1.0); tag_interp(F)
    F.card(50, 958, 860, 58, r=14, alpha=0.6, shadow=False); F.text(64, 964, PROV, 12, False, (190, 196, 208), 0.95, shadow=False); F.text(64, 984, "FILE MODE: use_slam = false, NO loop closure. DA3-BASE. One run per row, no seeds. Display: map points within 7 m of the path.", 12, False, (190, 196, 208), 0.95, shadow=False)
    title_card(F, t, 0.1, 3.0, "Where ScaRF-SLAM fails", "same production value, same numbers: depth outliers, error hot spots, a scale-step failure, a pose collapse")
    chapter_card(F, t, 3.2, 6.2, "1", "Worst depth keyframes", "DA3 depth error-coloured, PROVIDED depth blue; white segments join the same pixel")
    chapter_card(F, t, 17.4, 20.4, "2", "Where the map is wrong", "distance to the official reference, 20 cm clip; blue boxes = worst 2 m cells")
    chapter_card(F, t, 29.4, 32.4, "3", f"Scale-step failure: submap {WJ}", "before / after the submap-scale step, error-coloured vs the reference")
    chapter_card(F, t, 40.4, 43.4, "4", "KISS-ICP pose collapse", "same depth, same scale steps; only the pose input differs")
    if t < 17.6:
        k_ = [s[2] for s in SEG if s[0] <= t < s[1]] or [68]; k_ = k_[0]; i = info[k_]; row = i["row"]; a = fade(t, 0.8 if k_ == 100 else [s[0] for s in SEG if s[2] == k_][0] + 0.3, 1.6 if k_ == 100 else [s[0] for s in SEG if s[2] == k_][0] + 1.0, [s[1] for s in SEG if s[2] == k_][0] - 0.5, [s[1] for s in SEG if s[2] == k_][0]) if t > 0.7 else 0
        rgb, pc, gc, ec, _ = i["cards"]
        for img, lb, x, y in [(rgb, "RGB", 1520, 70), (pc, "DA3 x frame scale", 1520, 330), (gc, "PROVIDED depth", 1520, 590)]: F.card(x - 8, y - 8, 336, 248, r=18, alpha=0.6, a=a); F.image(img, x, y + 22, 320, 208, 12, a); F.text(x + 6, y - 2, lb, 13, True, (240, 242, 246), a)
        F.card(60, 790, 780, 150, r=20, alpha=0.62, a=a); stat(F, 84, 802, f"{row.absrel:.3f}", f"AbsRel, frame {k_} (mean {kdg.absrel.mean():.3f})", a, bw=34); stat(F, 400, 802, f"{row.rmse:.1f} m", "RMSE", a, bw=34); stat(F, 560, 802, f"{row.delta125:.3f}", "delta < 1.25", a, bw=34)
        F.text(84, 884, f"pixels with > 50% error: {100 * i['frac']:.0f}% of the frame; GT median depth there {i['gt_med']:.1f} m, DA3 {i['da_med']:.1f} m", 13, False, (255, 214, 120), a)
        F.text(84, 906, "report diagnosis (by inspection of the images): glazed window, depth disagrees across the glass", 12, False, (190, 196, 208), a)
        pp, zz = vw.project(i["anchor"][None])
        if zz[0] > 0 and a > 0.3: F.callout(pp[0], (min(max(pp[0][0] + 60, 60), 1100), max(pp[0][1] - 130, 150)), ["glass pane region", f"GT {i['gt_med']:.1f} m vs DA3 {i['da_med']:.1f} m (median of >50% error pixels)"], (255, 214, 120), a)
    if 17.2 <= t < 29.8:
        a = fade(t, 17.8, 19, 28.2, 29.6); F.card(1330, 120, 540, 330, r=22, alpha=0.66, a=a); F.text(1352, 134, "worst 2 m cells (median error)", 16, True, (240, 242, 246), a)
        for q, r in CELLS.iterrows(): F.text(1352, 168 + q * 26, f"#{q + 1}   {r['median'] * 100:.0f} cm   ({int(r['count']):,} pts)", 14, False, (255, 214, 120) if q == min(4, max(0, int((t - 17.5) / 2.2))) else (225, 228, 236), a)
        F.text(1352, 306, "median accuracy error by class (DERIVED labels)", 14, True, (240, 242, 246), a)
        for q, (_, r) in enumerate(cl.iterrows()): F.text(1352, 332 + q * 22, f"{r['name'][:22]:<22s} {r.accuracy_median_m * 100:5.1f} cm", 13, False, (225, 228, 236), a)
        F.card(60, 800, 760, 140, r=20, alpha=0.62, a=a); stat(F, 84, 812, f"{m.accuracy_median_m * 100:.1f} cm", "map accuracy median", a, bw=34); stat(F, 330, 812, f"{m.accuracy_mean_m * 100:.1f} cm", "mean (heavy tail)", a, bw=34); stat(F, 560, 812, f"{m.precision_5cm:.2f}", "precision@5 cm", a, bw=34); F.text(84, 900, "large surfaces are accurate (building 4.5 cm, ground 4.6 cm); thin / unlabelled structure is not", 12, False, (190, 196, 208), a)
        colorbar(F, 1520, 900, 320, "map accuracy error", "0", "20 cm", a)
        for q, r in CELLS.iterrows():
            pp, zz = vw.project(D3(np.array([r.gx * 2 + 1, r.gy * 2 + 1, zc0 + 4.0]))[None])
            if zz[0] > 0 and 0 < pp[0][0] < W and 0 < pp[0][1] < H: F.text(int(pp[0][0]), int(pp[0][1]) - 22, f"#{q + 1}  {r['median'] * 100:.0f} cm", 16, True, (120, 200, 255), a, "ma")
    if 29.4 <= t < 40.8:
        a = fade(t, 30, 31.2, 39, 40.4); s = ease(seg(t, 31, 35)); cur_s = 1 + (rowW.scale_applied - 1) * s; med = (rowW.med_err_before + (rowW.med_err_after - rowW.med_err_before) * s) * 100
        F.card(60, 780, 760, 160, r=20, alpha=0.64, a=a); stat(F, 84, 792, f"{cur_s:.3f}", f"scale of submap {WJ} (oracle {rowW.scale_oracle:.3f})", a, bw=34); stat(F, 420, 792, f"{med:.1f} cm", "median error of the submap", a, bw=34); F.text(84, 886, f"before {rowW.med_err_before * 100:.1f} cm > after {rowW.med_err_after * 100:.1f} cm ({(rowW.med_err_after - rowW.med_err_before) * 100:+.1f} cm); the step improves 15/29 submaps, worsens 14", 12, False, (255, 214, 120), a)
        F.text(84, 908, "oracle scale = diagnostic using the reference, never an input; points shown are submaps 9-11 (sampled)", 11, False, (170, 178, 192), a)
        colorbar(F, 1520, 900, 320, "distance to reference", "0", "20 cm", a); pp, zz = vw.project(ANCW[None] + [0, 0, 1.2])
        if zz[0] > 0: F.callout(pp[0], (min(max(pp[0][0] + 50, 60), 1300), max(pp[0][1] - 120, 150)), [f"submap {WJ} anchor camera", f"scaled about this point: x{rowW.scale_applied:.3f}"], (255, 255, 255), a)
    if t >= 40.2:
        a = fade(t, 40.8, 42, 47.6, 48); F.card(60, 640, 780, 300, r=22, alpha=0.68, a=a); F.text(84, 654, "KISS-ICP poses, same DA3 depth, same scale steps", 16, True, (240, 242, 246), a); n = ease(seg(t, 41.5, 45))
        for i_, (lb, v_, sf) in enumerate([("F1@5 cm viewed", mk.f1_5cm_viewed, ".3f"), ("ATE Sim(3) (m)", mk.ate_sim3_m, ".2f"), ("path length ratio", mk.path_ratio, ".2f")]): stat(F, 84 + i_ * 240, 690, f"{v_ * n:{sf}}", lb, a, bw=36, col=(255, 150, 120) if i_ == 0 else (245, 246, 250))
        for i_, (lb, v_, sf) in enumerate([("depth AbsRel (GT poses 0.092)", mk.depth_absrel_mean, ".3f"), ("submap-scale std (GT 0.040)", mk.submap_scale_std, ".3f"), ("precision@5 cm (GT 0.527)", mk.precision_5cm, ".3f")]): stat(F, 84 + i_ * 240, 790, f"{v_ * n:{sf}}", lb, a, bw=36)
        F.text(84, 890, "F1@5 viewed 0.560 > 0.146: a pose collapse, not a mapping one; ScaRF cannot correct poses in file mode", 12, False, (255, 214, 120), a)
        F.card(1120, 640, 740, 100, r=18, alpha=0.66, a=a); F.text(1140, 650, "white tube: GT path", 14, True, (235, 238, 245), a); F.text(1140, 674, "colour tube: KISS-ICP (Sim(3)-aligned), position error 0-4 m (viridis)", 14, False, (200, 206, 218), a); F.text(1140, 698, "thin segments join each keyframe to its GT position", 13, False, (170, 178, 192), a)
outp = rq_out(S.V2 / "cinematic_failure_cases.mp4"); S.V2.mkdir(exist_ok=True); wr = Writer(outp, qc)
for i in rq_range(N):
    if qc is not None and i not in qc: continue
    t = i / FPS; img, ch = base(t); F = Frame(img); F.vignette(); overlay(t, ch, F); wr.add(i, F.out(), S.SCR)
wr.close()
