"""FoundationVIO v2 cinematic videos (Open3D filament lit render at 2x + overlay toolkit).
   python fvio_v2_video.py <demo|gt_comparison|ablation|failure_cases> [--workers 3]        render all frames in parallel worker processes, concat -> deliverables/v2/cinematic_<name>.mp4
   python fvio_v2_video.py <name> --stills 3.0,12.5 --out DIR                              write review stills (PNG) only
   python fvio_v2_video.py <name> --chunk i n --part FILE                                   (internal) one worker
Display note: poses are 5 Hz (estimate) / 10 Hz (ground truth); they are interpolated (cubic spline positions, slerp rotations) to 30 fps for display and the videos say so."""
import sys, argparse, subprocess, time
import numpy as np
import fvio_v2_engine as E
from fvio_v2_engine import *
from fvio_v2_world import World
from scipy.ndimage import gaussian_filter1d
from tg_metrics import umeyama

DUR = {"demo": 46.0, "gt_comparison": 38.0, "ablation": 40.0, "failure_cases": 42.0}; FPS = 30
d = None; st = None; wd = None
def setup(name):
    global d, st, wd
    d = Data(); st = Stage()
    cfg = dict(demo=dict(clouds=("slam",), modes=("rgb",), ref_modes=("rgb",)), gt_comparison=dict(clouds=("slam",), modes=("rgb", "err"), ref_modes=("rgb", "slam")), ablation=dict(clouds=("slam",), modes=("rgb", "err"), ref_modes=("rgb",)),
               failure_cases=dict(clouds=("slam",), modes=("rgb",), ref_modes=("rgb",)))[name]
    wd = World(d, st, **cfg); return d, st, wd
TS_END = 57.6
gt_c = None
def cam_center(t):
    global gt_c
    if gt_c is None: P = gaussian_filter1d(d.gt.p, 14, axis=0, mode="nearest"); gt_c = CubicSpline(d.gt.ts, P)
    return gt_c(np.clip(t, 0, d.gt.ts[-1]))
def gt_summary(): return d.met

# ---------------------------------------------------------------- shared overlay pieces
SHORT = {'Scene': 'scene', 'Model units to metres': 'units to metres', 'Fusion over time': 'fusion', 'The factor graph': 'graph', 'Result': 'result', 'SE(3) alignment': 'alignment', 'Error against ground truth': 'error', 'Reconstruction on the reference': 'reconstruction', 'Summary': 'summary', 'Same images, same model': 'IMU vs none', 'Where the error lives': 'error', 'Five variants': 'variants', 'Scale per batch': 'scale', 'What fails': 'overview', 'Pattern': 'pattern'}
def common_ov(ov, t, T, chapters, events, n, name, stamps, note=None, a=1.0):
    ov.vignette(0.55)
    for i, (ta, tb, nm) in enumerate(chapters):
        if ta <= t < tb: aa = smooth((t - ta) / 0.5) * (1 - smooth((t - (tb - 0.4)) / 0.4)) if i < len(chapters) - 1 else smooth((t - ta) / 0.5); ov.chapter(i + 1, nm, max(aa, 0.0)); break
    ov.stamps(stamps); ov.scrubber(t, T, events, [(ta, tb, SHORT.get(nm, nm)) for ta, tb, nm in chapters], x0=640, x1=1560)
    if note: ov.text((1880, 1054), note, 10, "#9aa3b2", anchor="rd")
def colorbar(ov, box, hi, label, cap=None, ticks=(0, 0.5, 1.0)):
    x0, y0, x1, y1 = box; ov.card([x0 - 10, y0 - 26, x1 + 10, y1 + 24], 10, alpha=170); g = (err_rgb(np.linspace(0, 1, int((x1 - x0) * Q))[None, :].repeat(int((y1 - y0) * Q), 0), 1.0) * 255).astype(np.uint8)
    im = Image.fromarray(g); m = Image.new("L", im.size, 0); ImageDraw.Draw(m).rounded_rectangle([0, 0, im.width - 1, im.height - 1], 6 * Q, fill=255); ov.im.paste(im, (int(x0 * Q), int(y0 * Q)), m); ov.d = ImageDraw.Draw(ov.im, "RGBA")
    ov.text((x0, y0 - 21), label, 11, "#c9d2e3", True)
    for tk in ticks: ov.text((x0 + (x1 - x0) * tk / (ticks[-1]), y1 + 3), f"{tk * hi / ticks[-1]:.1f}" + ("+" if tk == ticks[-1] else ""), 10, "#c9d2e3", anchor="ma")
def run_so_far(run, t):
    tr = d.runs[run]; m = tr.ts <= t
    if m.sum() < 2: return 0.0, 0.0, 0.0
    err = tr.err[m]; pe = np.linalg.norm(np.diff(tr.p[m], axis=0), axis=1).sum(); k = np.clip(np.rint(tr.ts[m] * 10).astype(int), 0, d.seq.n - 1); pg = np.linalg.norm(np.diff(d.Pw[k], axis=0), axis=1).sum(); return float(np.sqrt((err ** 2).mean())), float(err[-1]), float(pe / max(pg, 1e-6))
def imu_ribbon(t_end, t_start=0.0, hz=15, up=(0, 0, 1.0), scale=0.55, name="imu_rib"):
    tt = np.arange(t_start, t_end, 1 / hz)
    if len(tt) < 3: st.remove(name); return
    P = d.gt.pos(tt) + np.array([0, 0, 0.55]); i = np.clip((tt * 100).astype(int), 0, len(d.imu["gyro"]) - 1); gz = gaussian_filter1d(np.abs(d.imu["gyro"][:, 2]), 8)[i]; a = gaussian_filter1d(np.linalg.norm(d.imu["acc_nograv_body"], axis=1), 10)[i]
    col = matplotlib.colormaps["plasma"](np.clip(a / 12.0, 0, 1))[:, :3]; st.add(name, ribbon(P, up, 0.25 + scale * gz, col), lit("defaultLit", base_color=[1, 1, 1, 1]))

# ---------------------------------------------------------------- factor graph (schematic from the logged factor counts)
G_Z = 4.7; node_pos = None
def graph_nodes():
    global node_pos
    if node_pos is None: g = d.graph; tm = 0.5 * (g.t_start.values + g.t_end.values); node_pos = d.gt.pos(tm) + np.array([0, 0, G_Z]); node_pos[:, :2] *= 1.0
    return node_pos
def draw_graph(t, lc_anim=True, name="fg", ncol=None, th=1.0):
    g = d.graph; P = graph_nodes(); done = g.t_end.values <= t; n = int(done.sum())
    if n == 0: [st.remove(f"{name}{s}") for s in ("_imu", "_vis", "_ss", "_nodes", "_stems", "_lc")]; return 0, 0, 0, 0
    Pn = P[:n]
    if n > 1:
        st.add(f"{name}_imu", tube(Pn + [0, 0, -0.2], rgb(FULL), 0.065 * th), lit("defaultUnlit")); st.add(f"{name}_vis", tube(Pn, rgb("#FFFFFF"), 0.035 * th), lit("defaultUnlit"))
        arcs = np.concatenate([arc(Pn[i] + [0, 0, 0.2], Pn[i + 1] + [0, 0, 0.2], 0.35, 8) for i in range(n - 1)]); st.add(f"{name}_ss", tube(arcs, rgb(NOIMU), 0.05 * th), lit("defaultUnlit"))
    spheres = None
    for i in range(n):
        age = np.clip((t - g.t_end.values[i]) / 0.5, 0, 1); s_ = ball(Pn[i], (0.12 + 0.3 * (1 - smooth(age))) * (0.6 + 0.4 * th), rgb("#FFFFFF") * (0.7 + 0.3 * (1 - age)) if True else None, 10); spheres = s_ if spheres is None else spheres + s_
    st.add(f"{name}_nodes", spheres, lit("defaultLit")); stems = None
    for i in range(n):
        s_ = tube(np.array([Pn[i], d.gt.pos(0.5 * (g.t_start.values[i] + g.t_end.values[i])) + [0, 0, 0.4]]), rgb("#9aa3b2"), 0.012, 4); stems = s_ if stems is None else stems + s_
    st.add(f"{name}_stems", stems, lit("defaultUnlit", base_color=[1, 1, 1, 0.5]) if False else lit("defaultUnlit"))
    lcs = None; nlc = 0; lc = d.lc
    for r in lc.itertuples():
        if r.applied and r.t_query <= t:
            bq = int(np.searchsorted(g.t_end.values, r.t_query)); bm = int(np.searchsorted(g.t_end.values, r.t_match)); bq = min(bq, len(P) - 1); a_ = np.clip((t - r.t_query) / 0.7, 0, 1) if lc_anim else 1; A_ = arc(P[bm], P[bq], 4.0, 60); A_ = A_[:max(int(len(A_) * smooth(a_)), 2)]
            s_ = tube(A_, rgb(E.LC), 0.09); lcs = s_ if lcs is None else lcs + s_; nlc += 1
    if lcs is not None: st.add(f"{name}_lc", lcs, lit("defaultUnlit"))
    else: st.remove(f"{name}_lc")
    gg = g[done]; return int(gg.n_imu_factors.sum()), int(gg.n_visual_factors.sum()), int(gg.n_scale_scale_factors.sum()), nlc
def hide_graph(name="fg"):
    for s in ("_imu", "_vis", "_ss", "_nodes", "_stems", "_lc"): st.remove(f"{name}{s}")

def marker_at(run, t, name, col, sc=0.6):
    tr = d.runs[run] if run != "gt" else d.gt; T = np.eye(4); T[:3, :3] = tr.rotm(t); T[:3, 3] = tr.pos(t); wd.marker(name, T, col, sc)
    return T
def px(P, cam): return project(np.atleast_2d(P), cam[0], cam[1], cam[2])[0]

# ======================================================================================= DEMO
BATCHES_DEMO = [0, 6, 12]
def load_morph():
    global MB
    MB = np.load(E.CACHE / "batches.npy", allow_pickle=True).item(); mat = lit("defaultLit", point_size=7.0)
    for b in BATCHES_DEMO + [30, 18]:
        z = MB[f"b{b}"]
        for tag, X, dist in (("b", z["before"], z["db"]), ("a", z["after"], z["da"])):
            pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(X.astype(float))); pc.colors = o3d.utility.Vector3dVector(err_rgb(dist, 1.0)); pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(0.4, 20)); pc.orient_normals_towards_camera_location(X.mean(0) + [0, 0, 10]); st.add(f"m{b}{tag}", pc, mat); st.show(f"m{b}{tag}", False)
        s, R, t_ = umeyama(z["before"].astype(float), z["after"].astype(float), True); z["sim"] = (s, R, t_); z["cb"] = z["before"].mean(0).astype(float); z["ca"] = z["after"].mean(0).astype(float)
def morph_T(b, a):
    z = MB[f"b{b}"]; s, R, _ = z["sim"]; lam = s ** a; Ra = Slerp([0, 1], Rot.from_matrix([np.eye(3), R]))(a).as_matrix(); piv = z["cb"] + (z["ca"] - z["cb"]) * a
    T = np.eye(4); T[:3, :3] = lam * Ra; T[:3, 3] = piv - lam * Ra @ z["cb"]; return T, lam
def morph_show(b, a, swap=0.5):
    for bb in BATCHES_DEMO + [30, 18]:
        for tag in "ba": st.show(f"m{bb}{tag}", False)
    T, lam = morph_T(b, a); tag = "b" if a < swap else "a"; st.show(f"m{b}{tag}", True); st.sc.set_geometry_transform(f"m{b}{tag}", T); return lam
bf = lambda: __import__("pandas").read_csv(DEL / "before_after_fusion.csv")

def demo_frame(t):
    T = DUR["demo"]; ch = [(0, 4.5, "Scene"), (4.5, 17.0, "Model units to metres"), (17.0, 35.0, "Fusion over time"), (35.0, 41.0, "The factor graph"), (41.0, T, "Result")]
    ev = [(17 + (54.6 / TS_END) * 18 * 0.9, "loop closure", E.LC)]
    tsim_map = timemap([(17, 0), (28.5, 41.0), (30.5, 52.0), (32.0, 54.2), (33.5, 55.6), (35.0, TS_END)])
    for run in ("slam",): wd.hide_cloud(run)
    for n_ in ["gt", "gt_g", "est_slam", "est_slam_g", "mk", "mk_g", "mg", "mg_g", "imu_rib"]: st.remove(n_)
    hide_graph(); [st.show(f"m{b}{tg}", False) for b in BATCHES_DEMO + [30, 18] for tg in "ba"]; wd.ref_visible(True); chapters = ch; ov_items = []
    info = {}
    # ---- camera + scene per chapter
    if t < 4.5:
        a = t / 4.5; ts_ = TS_END * smooth(a * 1.15); wd.gt_tube(ts_, 0.07); cam = CamPath(orbit([0, 0, 0.6], 30, 38, 200, 250, 0, 4.5, 6))(t)
    elif t < 17.0:
        tt = t - 4.5; idx = min(int(tt / (12.5 / 3)), 2); lt = tt - idx * 12.5 / 3; b = BATCHES_DEMO[idx]; z = MB[f"b{b}"]; seg = (z["ca"] + z["cb"]) / 2
        a = smooth((lt - 0.9) / 1.9); lam = morph_show(b, a); c = ((z["ca"] + z["cb"]) / 2).astype(float); k0 = z["k0"]; wd.gt_tube(k0 / 10 + 1.8, 0.05, t0=max(k0 / 10 - 2.0, 0)); wd.ref_visible(True)
        az_ = np.radians(300 + 50 * lt / 4.17); cam = (c + np.array([15 * np.cos(az_), 15 * np.sin(az_), 7.5]), c + [0, 0, 0.8], 50.0)
        info = dict(b=b, S=z["S_model_per_m"], lam=lam, a=a, db=float(np.median(z["db"])), da=float(np.median(z["da"])), pgc=z["pg"].mean(0))
    elif t < 35.0:
        ts_ = tsim_map(t); k = int(ts_ * 10); wd.cloud_upto("slam", "rgb", k); wd.gt_tube(ts_, 0.06); wd.est_tube("slam", ts_, 0.09); mk = marker_at("slam", ts_, "mk", FULL, 0.7); marker_at("gt", ts_, "mg", E.GT, 0.45); imu_ribbon(ts_, max(ts_ - 6, 0)); nI, nV, nS, nL = draw_graph(ts_, th=0.55)
        c = cam_center(ts_) * 0.7; tl = t - 17; az = 200 + 40 * tl / 18; r_ = 15 + 5 * smooth(tl / 18); cam = (c + np.array([r_ * np.cos(np.radians(az)), r_ * np.sin(np.radians(az)), 9 + 3 * np.sin(tl / 4)]), c + [0, 0, 1.2], 50.0); info = dict(ts=ts_, nI=nI, nV=nV, nS=nS, nL=nL, k=k)
    elif t < 41.0:
        ts_ = TS_END; wd.ref_visible(False); wd.gt_tube(ts_, 0.05, glow=False); nI, nV, nS, nL = draw_graph(ts_ + 1, lc_anim=False); az = 200 + 35 * (t - 35) / 6; c = np.array([0, 0, 2.3]); cam = (c + np.array([21 * np.cos(np.radians(az)), 21 * np.sin(np.radians(az)), 16]), c, 50.0); info = dict(ts=ts_, nI=nI, nV=nV, nS=nS, nL=nL)
        wd.cloud_upto("slam", "rgb", 600); st.show("est_slam", False)
    else:
        ts_ = TS_END; wd.cloud_upto("slam", "rgb", 600); wd.gt_tube(ts_, 0.06); wd.est_tube("slam", ts_, 0.09); draw_graph(ts_ + 1, lc_anim=False); az = 235 + 60 * (t - 41) / 5; c = np.array([0, 0, 1.0]); cam = (c + np.array([26 * np.cos(np.radians(az)), 26 * np.sin(np.radians(az)), 16 + 3 * (t - 41) / 5]), c, 50.0); info = dict(ts=ts_)
    img = st.render(cam[0], cam[1], cam[2]); ov = Ov(img); H_ = d.met
    common_ov(ov, t, T, chapters, [(35.8 - 0.0, "factor graph", PROV["SCHEMATIC"])] if False else [], 0, "demo", [("GT: PROVIDED", "PROVIDED"), ("EST: ESTIMATED", "ESTIMATED"), ("GRAPH: SCHEMATIC from logged factor counts", "SCHEMATIC")], "poses interpolated 5 Hz to 30 fps for display (cubic spline + slerp)")
    # ---- per-chapter overlays
    if t < 4.5:
        aa = smooth(t / 0.8) * (1 - smooth((t - 3.7) / 0.8)); ov.title(t, "FoundationVIO", "metric scale from IMU preintegration + a geometric foundation model  |  TartanGround P0000", aa, y=300, size=64)
        ov.text((W / 2, 400), "monocular RGB 5 Hz (DA3-LARGE + VGGT-Omega priors) + IMU 100 Hz  |  loop closure (SALAD)", 17, "#c9d2e3", False, "mm", True, int(235 * aa))
    elif t < 17.0:
        z = MB[f"b{info['b']}"]; a = info["a"]; lam = info["lam"]; S = info["S"]; ov.card([1180, 120, 1880, 420], 18, alpha=175)
        ov.text((1204, 134), f"batch {info['b']}  (10 images, one factor-graph window)", 17, "#ffffff", True); ov.text((1204, 170), "foundation model predicts geometry in its own units;", 14, "#c9d2e3"); ov.text((1204, 192), "IMU + scale factors give the metres-per-unit.", 14, "#c9d2e3")
        ov.text((1204, 232), "model units per metre S", 14, "#c9d2e3"); ov.text((1860, 228), f"{S:.3f}", 24, E.YEL, True, "ra"); ov.text((1204, 270), "size of the cloud vs model units", 14, "#c9d2e3"); ov.text((1860, 266), f"x{lam:.2f}", 24, E.YEL, True, "ra")
        db, da_ = info["db"], info["da"]; ov.text((1204, 312), "median distance to the reference scan", 14, "#c9d2e3"); cur = lerp(db, da_, smooth((a - 0.35) / 0.4)); ov.text((1860, 308), f"{cur:.2f} m", 24, err_rgb(cur, 1.2) * 255 if False else "#ffffff", True, "ra")
        ov.text((1204, 358), "before (model units, rigid fit to GT positions) -> after (metric, fused)", 12, "#9aa3b2"); ov.text((1204, 378), "colour = distance to the OFFICIAL reference scan", 12, "#9aa3b2")
        cam_ = cam; p = px(morph_T(info["b"], a)[0][:3, 3] + morph_T(info["b"], a)[0][:3, :3] @ z["cb"] + [0, 0, 1.2], cam_)[0]; ov.callout(p, (p[0] - 330, p[1] - 150), [f"{'BEFORE: model units' if a < 0.5 else 'AFTER: metric scale'}", ("(display only: sized by S)" if a < 0.5 else f"median {da_:.2f} m to reference", "#c9d2e3")], E.YEL, 13, title="batch cloud")
        colorbar(ov, [60, 960, 360, 980], 1.0, "distance to reference (m)")
        if info["b"] == BATCHES_DEMO[-1] and t > 14.5: pass
        ba = bf(); ov.card([1180, 440, 1880, 560], 14, alpha=170); ov.text((1204, 450), "all 6 logged batches: median distance to reference (m)", 12, "#c9d2e3", True)
        for i_, r_ in enumerate(ba.itertuples()):
            x_ = 1204 + i_ * 112; ov.text((x_, 476), r_.batch.replace("batch_", "b"), 11, "#9aa3b2"); ov.text((x_, 494), f"{r_.before_median:.2f}", 14, E.LC, True); ov.text((x_, 516), f"{r_.after_median:.2f}", 14, FULL, True)
        ov.text((1840, 530), "before / after", 10, "#9aa3b2", anchor="ra")
    elif t < 35.0:
        ts_ = info["ts"]; tr = d.runs["slam"]; rm, ecur, pr = run_so_far("slam", ts_); ovx = 40
        ov.card([40, 120, 470, 330], 18, alpha=170); ov.text((60, 134), f"t = {ts_:5.1f} s", 22, "#ffffff", True); ov.text((60, 170), "position error now", 14, "#c9d2e3"); ov.text((450, 166), f"{ecur:.2f} m", 20, err_rgb(ecur, 3.0) * 255 if False else E.YEL, True, "ra")
        ov.text((60, 204), "running RMSE (SE(3) fit of full run)", 13, "#c9d2e3"); ov.text((450, 200), f"{rm:.2f} m", 20, "#ffffff", True, "ra"); ov.text((60, 238), "path length est / GT so far", 14, "#c9d2e3"); ov.text((450, 234), f"{pr:.2f}", 20, FULL, True, "ra")
        bt_ = d.bt[d.bt.run == "slam"]; cur = bt_[(bt_.t_end <= ts_)]; sr = float(cur.scale_ratio.iloc[-1]) if len(cur) else float("nan"); ov.text((60, 272), "metric step ratio, latest batch", 14, "#c9d2e3"); ov.text((450, 268), f"{sr:.2f}", 20, E.YEL, True, "ra"); ov.text((60, 302), "(1.00 = metric scale)", 11, "#9aa3b2")
        ov.pip(d.image(ts_), [1560, 110, 1880, 290], label="left camera (PROVIDED)")
        gz = np.abs(d.imu["gyro"][:, 2]); tt = np.arange(len(gz)) / 100.0; spark(ov, [1560, 304, 1880, 410], tt, gaussian_filter1d(gz, 6), ts_, matplotlib.colors.to_hex(matplotlib.colormaps["plasma"](0.7)), (0, 3.2), "IMU |yaw rate| (rad/s)")
        acc = np.linalg.norm(d.imu["acc_nograv_body"], axis=1); spark(ov, [1560, 424, 1880, 530], tt, gaussian_filter1d(acc, 6), ts_, E.NOIMU, (0, 40), "IMU |accel| (m/s^2)", fmt="{:.0f}")
        ov.card([40, 350, 470, 500], 14, alpha=165); ov.text((60, 360), "factor graph so far (schematic)", 13, "#c9d2e3", True)
        ov.text((60, 388), f"{info['nI']} IMU preintegration", 14, FULL, True); ov.text((60, 412), f"{info['nV']} GFM visual scale-pose", 14, "#ffffff", True); ov.text((60, 436), f"{info['nS']} scale-scale", 14, E.NOIMU, True); ov.text((60, 460), f"{info['nL']} loop closures", 14, E.LC, True)
        if abs(t - 17) < 0.1 or True:
            a = px(tr.pos(ts_), cam)[0]; ov.callout(a, (a[0] + 60, a[1] - 130), [f"error {ecur:.2f} m", ("(SE(3)-aligned)", "#c9d2e3")], FULL, 13, title="estimate")
            g_ = px(d.gt.pos(ts_), cam)[0]; ov.dot(g_, 4, "#ffffff", ring="#000000"); ov.text((g_[0] + 8, g_[1] + 4), "GT", 12, "#ffffff", True, shadow=True)
        ov.text((60, 322), "playback: 5 to 13x real time for display" if False else "", 10)
    elif t < 41.0:
        P = graph_nodes(); n = len(P); aa = smooth((t - 35.0) / 0.8); ov.card([40, 120, 600, 420], 18, alpha=175, a=aa)
        ov.text((60, 134), "factor graph, per batch of 10 images", 17, "#ffffff", True, a=int(255 * aa)); ov.text((60, 162), "SCHEMATIC drawn from the logged factor counts,", 12, PROV["SCHEMATIC"], True, a=int(255 * aa)); ov.text((60, 180), "not the GTSAM graph itself", 12, PROV["SCHEMATIC"], True, a=int(255 * aa))
        rows = [(FULL, f"{info['nI']}  IMU preintegration factors", "(9 per batch, between consecutive images)"), ("#ffffff", f"{info['nV']}  GFM visual scale-pose factors", "(relative pose x scale node)"), (E.NOIMU, f"{info['nS']}  scale-scale factors", "(1 per batch: scale stays smooth)"), (E.LC, f"{info['nL']}  loop closures (batches 30, 31)", "(SALAD match to images 102, 100)")]
        for i_, (c_, s1, s2) in enumerate(rows): y_ = 214 + i_ * 48; ov.dot((72, y_ + 9), 7, c_, int(255 * aa)); ov.text((90, y_), s1, 15, c_, True, a=int(255 * aa)); ov.text((90, y_ + 20), s2, 11, "#9aa3b2", a=int(255 * aa))
        for bi in (0, 11, 20, 30, 31):
            if bi < n: p_ = px(P[bi], cam)[0]; ov.text((p_[0], p_[1] - 16), f"b{bi}", 12, "#ffffff", True, "mm", True, int(230 * aa))
        for r in d.lc.itertuples():
            bq = min(int(np.searchsorted(d.graph.t_end.values, r.t_query)), n - 1); bm = int(np.searchsorted(d.graph.t_end.values, r.t_match)); mid = (P[bq] + P[bm]) / 2 + [0, 0, 4.0]; p_ = px(mid, cam)[0]
            if r.batch == 30: ov.callout(p_, (p_[0] - 330, p_[1] - 90), [f"image {r.query_img} matches image {r.match_img}", f"t = {r.t_query:.1f} s vs {r.t_match:.1f} s"], E.LC, 12, title="loop closure")
    else:
        aa = smooth((t - 41.0) / 0.8); m = H_.loc["slam"]; mn = H_.loc["noimu_slam"]; ov.card([1130, 130, 1880, 700], 20, alpha=185, a=aa); ov.text((1160, 148), "result on P0000 (SE(3) alignment, scale not absorbed)", 16, "#ffffff", True, a=int(255 * aa))
        rows = [("ATE (RMSE)", f"{m.ate_se3_rmse:.2f} m", f"{mn.ate_se3_rmse:.2f} m"), ("scale (Sim(3) fit, read only)", f"{m.scale_sim3:.2f}", f"{mn.scale_sim3:.2f}"), ("path length est / GT", f"{m.path_ratio:.2f}", f"{mn.path_ratio:.2f}"), ("orientation error (mean)", f"{m.rot_err_mean:.1f} deg", f"{mn.rot_err_mean:.1f} deg"), ("RPE 1 s", f"{m.rpe_trans_rmse_1s:.2f} m", f"{mn.rpe_trans_rmse_1s:.2f} m"), ("reconstruction median error", f"{m.recon_median_m:.2f} m", f"{mn.recon_median_m:.2f} m")]
        ov.text((1640, 188), "IMU + LC", 14, FULL, True, "ra", a=int(255 * aa)); ov.text((1850, 188), "no IMU + LC", 14, E.NOIMU, True, "ra", a=int(255 * aa))
        for i_, (l_, a_, b_) in enumerate(rows): y_ = 222 + i_ * 44; ov.text((1160, y_), l_, 14, "#c9d2e3", a=int(255 * aa)); ov.text((1640, y_ - 3), a_, 20, "#ffffff", True, "ra", a=int(255 * aa)); ov.text((1850, y_ - 3), b_, 20, "#ffffff", True, "ra", a=int(255 * aa))
        ov.text((1160, 500), "hypothesis H1 (scale error < 5 %, ATE < 2 % of path):", 14, "#ffffff", True, a=int(255 * aa)); ov.text((1160, 524), f"REFUTED: scale error {m.scale_error_pct:.0f} %, ATE {100 * m.ate_se3_rmse / m.path_gt:.1f} % of the 109 m path", 14, E.LC, True, a=int(255 * aa))
        ov.text((1160, 560), "the inertial contribution is real: removing the IMU doubles the", 13, "#c9d2e3", a=int(255 * aa)); ov.text((1160, 580), "scale factor (1.17 to 2.00) and the path ratio falls 0.65 to 0.38.", 13, "#c9d2e3", a=int(255 * aa))
        ov.text((1160, 616), "one trajectory, one run per configuration; IMU is synthetic", 12, "#9aa3b2", a=int(255 * aa)); ov.text((1160, 636), "(noise-free gyro, spiky accelerometer): indicative only.", 12, "#9aa3b2", a=int(255 * aa))
    return ov.done()

# ======================================================================================= GT COMPARISON
def gt_frame(t):
    T = DUR["gt_comparison"]; ch = [(0, 11.0, "SE(3) alignment"), (11.0, 23.0, "Error against ground truth"), (23.0, 32.0, "Reconstruction on the reference"), (32.0, T, "Summary")]; run = "slam"; tr = d.runs[run]; m = d.met.loc[run]
    for n_ in ["gt", "gt_g", "est_slam", "est_slam_g", "mk", "mk_g", "mg", "mg_g", "whisk", "tri_g", "tri_e", "alg", "alg_g"]: st.remove(n_)
    wd.hide_cloud("slam"); wd.ref_mode("rgb"); info = {}
    if t < 11.0:
        a = smooth((t - 2.5) / 5.0); raw = tr.raw_p; Rr = tr.al["R"]; tal = tr.al["t"]; Ra = Slerp([0, 1], Rot.from_matrix([np.eye(3), Rr]))(a).as_matrix(); P = (raw @ Ra.T + a * tal) * D
        ts_ = tr.ts; sp = CubicSpline(ts_, P); tt = np.linspace(0, ts_[-1], 600); col = (1 - smooth((a - 0.6) / 0.4)) * rgb(FULL)[None] + smooth((a - 0.6) / 0.4) * err_rgb(np.interp(tt, tr.ts, tr.err), 3.0)
        st.add("est_slam", tube(sp(tt), col, 0.13), lit("defaultLit")); st.add("est_slam_g", tube(sp(tt), col, 0.4), lit("defaultLitTransparency", base_color=[1, 1, 1, 0.14])); wd.gt_tube(TS_END, 0.07)
        cam = CamPath(orbit([0, 0, 0.5], 28, 66 - 14 * a, 215, 285, 0, 11, 6))(t); info = dict(a=a, Ra=Ra)
    elif t < 23.0:
        ts_ = TS_END * smooth((t - 11.0) / 11.0) * 1.0; ts_ = max(ts_, 0.5); wd.gt_tube(ts_, 0.06); wd.est_tube(run, ts_, 0.09, ehi=3.0); tt = np.arange(0, ts_, 0.6); Pe = tr.pos(tt); Pg = d.gt.pos(tt)
        if len(tt): W_ = [np.array([Pe[i], Pg[i]]) for i in range(len(tt))]; m_ = None; [None for _ in ()]
        wh = None
        for i in range(len(tt)): s_ = tube(np.array([Pe[i], Pg[i]]), err_rgb(tr.e(tt[i]), 3.0), 0.02, 5); wh = s_ if wh is None else wh + s_
        st.add("whisk", wh, lit("defaultUnlit")) if wh is not None else None; marker_at(run, ts_, "mk", FULL, 0.7); marker_at("gt", ts_, "mg", E.GT, 0.55)
        c = cam_center(ts_) * 0.7; az = 220 + 70 * (t - 11) / 12; cam = (c + np.array([13 * np.cos(np.radians(az)), 13 * np.sin(np.radians(az)), 15]), c + [0, 0, 1.0], 50.0); info = dict(ts=ts_)
    elif t < 32.0:
        tl = t - 23.0; k = 600; wd.cloud_upto("slam", "err", k); wd.gt_tube(TS_END, 0.05, glow=False); st.show("est_slam", False); heat = smooth((tl - 3.5) / 1.5)
        wd.ref_mode("slam" if tl > 4.5 else "rgb"); az = 215 + 80 * tl / 9; c = np.array([0, 0, 0.8]); cam = (c + np.array([24 * np.cos(np.radians(az)), 24 * np.sin(np.radians(az)), 17 - 4 * smooth(tl / 9)]), c, 50.0); info = dict(tl=tl)
    else:
        wd.cloud_upto("slam", "err", 600); wd.gt_tube(TS_END, 0.05); wd.est_tube(run, TS_END, 0.09); az = 270 + 50 * (t - 32) / 6; c = np.array([0, 0, 0.8]); cam = (c + np.array([27 * np.cos(np.radians(az)), 27 * np.sin(np.radians(az)), 17]), c, 50.0)
    img = st.render(*cam); ov = Ov(img)
    common_ov(ov, t, T, ch, [], 0, "gt", [("GT pose + reference scan: PROVIDED", "PROVIDED"), ("EST: ESTIMATED", "ESTIMATED"), ("reference subset: DERIVED", "DERIVED")], "poses interpolated 5 Hz to 30 fps for display")
    if t < 11.0:
        aa = info["a"]; ov.card([1160, 120, 1880, 330], 18, alpha=175); ov.text((1184, 134), "estimate in its own world frame -> ground-truth frame", 15, "#ffffff", True)
        ov.text((1184, 168), "rotation (slerp) + translation (lerp), scale fixed to 1", 13, "#c9d2e3"); ov.text((1184, 196), "rotation applied", 14, "#c9d2e3"); ov.text((1860, 192), f"{np.degrees(Rot.from_matrix(info['Ra']).magnitude()):.0f} deg", 22, E.YEL, True, "ra"); ov.text((1184, 236), "Sim(3) is used only to READ the scale factor", 12, "#9aa3b2"); ov.text((1184, 256), f"({m['scale_sim3']:.2f}); it never enters the ATE, because it would hide", 12, "#9aa3b2"); ov.text((1184, 274), "the scale error the method is meant to remove.", 12, "#9aa3b2")
        if aa > 0.95: ov.text((W / 2, 1000), f"ATE after alignment: {m['ate_se3_rmse']:.2f} m  |  max {m['ate_se3_max']:.2f} m", 22, "#ffffff", True, "mm", True)
        p_ = px(tr.al["R"].T[:0].sum() * 0 + (tr.raw_p[0] @ info["Ra"].T + aa * tr.al["t"]) * D, cam)[0]; ov.callout(p_, (p_[0] + 70, p_[1] - 140), [("start of the estimate", "#e8ecf4")], FULL, 13, title="estimate (blue)")
        g0 = px(d.gt.pos(0.0), cam)[0]; ov.callout(g0, (g0[0] - 330, g0[1] - 120), [("provided 6-DoF poses", "#e8ecf4")], "#ffffff", 13, title="ground truth (white)")
    elif t < 23.0:
        ts_ = info["ts"]; ov.card([40, 120, 470, 380], 18, alpha=170); ov.text((60, 134), f"t = {ts_:5.1f} s", 22, "#ffffff", True); ec = tr.e(ts_); rc = tr.e(ts_, "rot"); ov.text((60, 172), "position error", 14, "#c9d2e3"); ov.text((450, 168), f"{ec:.2f} m", 22, E.YEL, True, "ra"); ov.text((60, 210), "orientation error", 14, "#c9d2e3"); ov.text((450, 206), f"{rc:.1f} deg", 22, E.NOIMU, True, "ra")
        ov.text((60, 248), "whiskers join each estimate sample to its GT sample", 11, "#9aa3b2"); ov.text((60, 266), "colour = position error", 11, "#9aa3b2"); colorbar(ov, [60, 336, 300, 348], 3.0, "position error (m)", ticks=(0, 0.5, 1.0))
        ov.pip(d.image(ts_), [1560, 110, 1880, 290], label="left camera (PROVIDED)"); ov.pip(d.depth_img(ts_), [1560, 304, 1880, 484], label="depth (PROVIDED, not used)")
        tt = tr.ts; spark(ov, [40, 710, 520, 830], tt, tr.err, ts_, E.YEL, (0, 5.5), "position error (m)"); spark(ov, [40, 850, 520, 970], tt, tr.rot, ts_, E.NOIMU, (0, 32), "orientation error (deg)", fmt="{:.0f}")
        i_mx = int(np.argmax(tr.err)); tm = tr.ts[i_mx]
        if ts_ >= tm: p_ = px(tr.p[i_mx], cam)[0]; ov.callout(p_, (p_[0] + 70, p_[1] + 60), [f"{tr.err[i_mx]:.2f} m at t = {tm:.1f} s"], E.LC, 13, title="max position error")
        else: p_ = px(tr.pos(ts_), cam)[0]; ov.callout(p_, (p_[0] + 70, p_[1] - 130), [f"{ec:.2f} m / {rc:.1f} deg"], FULL, 13, title="estimate")
    elif t < 32.0:
        tl = info["tl"]; ov.card([40, 120, 560, 380], 18, alpha=175); ov.text((60, 134), "reconstruction error", 18, "#ffffff", True)
        if tl < 4.5: ov.text((60, 170), "estimated cloud, coloured by distance to the", 13, "#c9d2e3"); ov.text((60, 188), "OFFICIAL reference scan (accuracy)", 13, "#c9d2e3"); colorbar(ov, [60, 240, 360, 254], 0.6, "distance (m)", ticks=(0, 0.5, 1.0))
        else: ov.text((60, 170), "reference scan coloured by distance to the nearest", 13, "#c9d2e3"); ov.text((60, 188), "reconstructed point (completeness / coverage)", 13, "#c9d2e3"); colorbar(ov, [60, 240, 360, 254], 1.0, "distance (m)")
        ov.text((60, 292), f"median distance of the cloud to the reference: {m['recon_median_m']:.2f} m", 14, "#ffffff", True); ov.text((60, 316), f"within 10 cm: {100 * m['recon_prec_10cm']:.0f} %   within 5 cm: {100 * m['recon_prec_5cm']:.0f} %", 14, "#ffffff", True); ov.text((60, 346), "(evaluation.md protocol; scale error is NOT removed, so", 11, "#9aa3b2"); ov.text((60, 362), "all runs score low; shown colours use a 12 cm voxel display subsample)", 11, "#9aa3b2")
    else:
        aa = smooth((t - 32) / 0.8); ov.card([1130, 130, 1880, 640], 20, alpha=185, a=aa); ov.text((1160, 148), "estimate vs ground truth (SE(3) fit)", 18, "#ffffff", True, a=int(255 * aa))
        rows = [("ATE RMSE / max", f"{m['ate_se3_rmse']:.2f} m / {m['ate_se3_max']:.2f} m"), ("orientation error mean / max", f"{m['rot_err_mean']:.1f} / {m['rot_err_max']:.1f} deg"), ("RPE over 1 s / 2 s (translation)", f"{m['rpe_trans_rmse_1s']:.2f} m / {m['rpe_trans_rmse_2s']:.2f} m"), ("path length est vs GT", f"{m['path_est']:.1f} m vs {m['path_gt']:.1f} m"), ("scale (Sim(3) fit)", f"{m['scale_sim3']:.2f}"), ("reconstruction median", f"{m['recon_median_m']:.2f} m")]
        for i_, (l_, v_) in enumerate(rows): y_ = 196 + i_ * 52; ov.text((1160, y_), l_, 14, "#c9d2e3", a=int(255 * aa)); ov.text((1850, y_ - 3), v_, 21, "#ffffff", True, "ra", a=int(255 * aa))
        ov.text((1160, 530), "the estimate under-reaches the true path length (65 %):", 13, E.YEL, True, a=int(255 * aa)); ov.text((1160, 552), "this metric-scale error, not rotation, dominates the error.", 13, E.YEL, True, a=int(255 * aa)); ov.text((1160, 590), "289 of 295 frames; the repo drops the last partial batch.", 11, "#9aa3b2", a=int(255 * aa))
    return ov.done()

# ======================================================================================= ABLATION (two stages, same camera, wipe)
st2 = None; wd2 = None
def ab_setup():
    global st2, wd2
    st2 = Stage(); wd2 = World(d, st2, clouds=("noimu_slam",), modes=("rgb", "err"), ref_modes=("rgb",))
def draw_side(stage, w_, run, ts_, mode, k=600):
    w_.gt_tube(ts_, 0.06) if stage is st else None
    for n_ in ("gt", "gt_g", f"est_{run}", f"est_{run}_g", "mk", "mk_g"): stage.remove(n_)
    w_.hide_cloud(run if run != "slam" else "slam"); w_.cloud_upto(run if run in w_.clouds else "slam", mode, int(ts_ * 10)); w_.gt_tube(ts_, 0.06, glow=True); w_.est_tube(run, ts_, 0.09, ehi=3.0)
    tr = d.runs[run]; T = np.eye(4); T[:3, :3] = tr.rotm(ts_); T[:3, 3] = tr.pos(ts_); w_.marker("mk", T, RUNCOL[run], 0.7)
def ab_frame(t):
    T = DUR["ablation"]; ch = [(0, 16.0, "Same images, same model"), (16.0, 25.0, "Where the error lives"), (25.0, 33.0, "Five variants"), (33.0, T, "Scale per batch")]
    tsim = timemap([(0, 0.5), (16, TS_END), (T, TS_END)])(t); ts_ = tsim; mode = "rgb" if t < 16.0 else "err"
    if t < 16.0: ts_ = tsim
    else: ts_ = TS_END
    draw_side(st, wd, "slam", ts_, mode); draw_side(st2, wd2, "noimu_slam", ts_, mode)
    if t < 16.0: c = cam_center(ts_) * 0.7; az = 205 + 45 * t / 16; cam = (c + np.array([12 * np.cos(np.radians(az)), 12 * np.sin(np.radians(az)), 14]), c + [0, 0, 1.2], 50.0)
    elif t < 33.0: az = 250 + 70 * (t - 16) / 17; c = np.array([0, 0, 0.8]); cam = (c + np.array([25 * np.cos(np.radians(az)), 25 * np.sin(np.radians(az)), 15]), c, 50.0)
    else: az = 320 + 30 * (t - 33) / 7; c = np.array([0, 0, 0.8]); cam = (c + np.array([26 * np.cos(np.radians(az)), 26 * np.sin(np.radians(az)), 17]), c, 50.0)
    A_ = st.render(*cam); B_ = st2.render(*cam); xs = 0.5 + 0.0 * t
    xs = 0.5 if t < 3 else 0.5 + 0.18 * np.sin((t - 3) / 13.0 * np.pi * 2) if t < 16 else (0.5 + 0.18 * np.sin((t - 16) * 0.5) if t < 33 else 0.5)
    X = int(round(xs * W * Q)); frame = np.concatenate([A_[:, :X], B_[:, X:]], axis=1)
    ov = Ov(frame); ov.line([(X / Q, 0), (X / Q, H)], "#ffffff", 5, 40); ov.line([(X / Q, 0), (X / Q, H)], "#ffffff", 1.5, 230)
    common_ov(ov, t, T, ch, [], 0, "ab", [("GT: PROVIDED", "PROVIDED"), ("EST: ESTIMATED", "ESTIMATED")], "same camera, same images; display interpolation 5 to 30 fps")
    xm = X / Q; mA, mB = d.runs["slam"].m, d.runs["noimu_slam"].m
    for (x0, x1, run, lab, m_) in ((40, 560, "slam", "IMU + loop closure", mA), (1360, 1880, "noimu_slam", "no IMU + loop closure", mB)):
        rm, ecur, pr = run_so_far(run, ts_); wbox = 520; bx = [x0, 110, x0 + wbox, 300] if run == "slam" else [x1 - wbox, 110, x1, 300]
        ov.card(bx, 16, alpha=170, border=(*[int(255 * v) for v in rgb(RUNCOL[run])], 150)); ov.dot((bx[0] + 22, bx[1] + 24), 7, RUNCOL[run]); ov.text((bx[0] + 38, bx[1] + 12), lab, 14 if wbox > 450 else 12, "#ffffff", True)
        ov.text((bx[0] + 16, bx[1] + 48), "path length est / GT so far", 13, "#c9d2e3"); ov.text((bx[2] - 16, bx[1] + 44), f"{pr:.2f}", 20, RUNCOL[run], True, "ra"); ov.text((bx[0] + 16, bx[1] + 82), "position error now", 13, "#c9d2e3"); ov.text((bx[2] - 16, bx[1] + 78), f"{ecur:.2f} m", 20, "#ffffff", True, "ra")
        ov.text((bx[0] + 16, bx[1] + 116), "full run: ATE | scale | path ratio", 12, "#9aa3b2"); ov.text((bx[2] - 16, bx[1] + 112), f"{m_['ate_se3_rmse']:.2f} m | {m_['scale_sim3']:.2f} | {m_['path_ratio']:.2f}", 16, "#ffffff", True, "ra"); ov.text((bx[0] + 16, bx[1] + 150), "cloud: " + ("true colour" if mode == "rgb" else "colour = distance to reference scan (blue 0 to orange 0.6 m+)"), 11, "#9aa3b2")
    if 16.0 <= t < 25.0: colorbar(ov, [60, 960, 360, 972], 0.6, "cloud distance to reference (m)", ticks=(0, 0.5, 1.0))
    if 25.0 <= t < 33.0:
        aa = smooth((t - 25.0) / 0.8) * (1 - smooth((t - 32.3) / 0.7)); ov.card([480, 350, 1440, 760], 20, alpha=215, a=aa); ov.text((510, 364), "five variants, same trajectory (SE(3) fit)", 17, "#ffffff", True, a=int(255 * aa))
        names = ["slam", "odom", "noimu_slam", "noimu_odom", "consumer_odom"]; mx = max(d.runs[n].m["ate_se3_rmse"] for n in names)
        for i_, n_ in enumerate(names):
            y_ = 408 + i_ * 62; mm = d.runs[n_].m; ov.dot((520, y_ + 14), 7, RUNCOL[n_], int(255 * aa)); ov.text((540, y_), RUNLAB[n_], 14, "#ffffff", True, a=int(255 * aa)); ov.text((540, y_ + 22), f"scale {mm['scale_sim3']:.2f}  path ratio {mm['path_ratio']:.2f}  orientation {mm['rot_err_mean']:.1f} deg", 11, "#c9d2e3", a=int(255 * aa))
            L = 380 * mm["ate_se3_rmse"] / mx * smooth((t - 25.5 - i_ * 0.25) / 1.0); ov.rect([930, y_ + 8, 930 + L, y_ + 28], RUNCOL[n_], int(235 * aa), 4); ov.text((930 + L + 8, y_ + 9), f"{mm['ate_se3_rmse']:.2f} m", 14, "#ffffff", True, a=int(255 * aa))
        ov.text((510, 722), "consumer-grade noise: 3.930 m vs 3.930 m with the clean IMU: no measurable effect. The ablation is UNINFORMATIVE about IMU quality:", 11, E.YEL, a=int(255 * aa)); ov.text((510, 738), "the injected noise is far below the dataset's own accelerometer spikes (p99 36 m/s^2).", 11, E.YEL, a=int(255 * aa))
    if t >= 33.0:
        aa = smooth((t - 33.0) / 0.8); bt_ = d.bt; box = [300, 120, 1620, 700]; ov.card(box, 20, alpha=200, a=aa); ov.text((330, 136), "metric scale per batch: estimated / true step length (1 = metric)", 17, "#ffffff", True, a=int(255 * aa))
        px0, px1, py0, py1 = 380, 1580, 190, 640; ov.line([(px0, py1), (px1, py1)], "#ffffff", 1, 90); Y = lambda v: py1 - (py1 - py0) * v / 2.0; ov.line([(px0, Y(1.0)), (px1, Y(1.0))], "#ffffff", 1.5, 160); ov.text((px0 - 10, Y(1.0)), "1.0 metric", 11, "#ffffff", False, "rm")
        for v in (0.5, 1.5, 2.0): ov.text((px0 - 10, Y(v)), f"{v:.1f}", 11, "#9aa3b2", False, "rm"); ov.line([(px0, Y(v)), (px1, Y(v))], "#ffffff", 1, 25)
        for run, off in (("slam", -7), ("noimu_slam", 7)):
            b = bt_[bt_.run == run]; prog = smooth((t - 33.5) / 3.5); n_ = int(len(b) * prog)
            for i_, r in enumerate(b.itertuples()):
                if i_ >= n_: break
                x_ = px0 + (px1 - px0) * (i_ + 0.5) / len(b) + off; ov.rect([x_ - 6, min(Y(r.scale_ratio), py1), x_ + 6, py1], RUNCOL[run], 235, 3)
        ov.rect([1190, 150, 1204, 164], FULL, 255, 3); ov.text((1212, 148), "IMU + LC", 13, "#ffffff", a=int(255 * aa)); ov.rect([1330, 150, 1344, 164], NOIMU, 255, 3); ov.text((1352, 148), "no IMU + LC", 13, "#ffffff", a=int(255 * aa))
        ov.text((330, 664), f"median ratio: IMU {d.bt[d.bt.run == 'slam'].scale_ratio.median():.2f}, no IMU {d.bt[d.bt.run == 'noimu_slam'].scale_ratio.median():.2f}.  The IMU raises the scale about 1.7x everywhere but does not reach metric; the shape over time is shared.", 12, "#c9d2e3", a=int(255 * aa))
    return ov.done()

# ======================================================================================= FAILURE CASES
CASES = [dict(b=[0], title="Start-up: scale under-estimated", why=["batch 0 is the first window: VI initialisation + the first foundation-model scale", "true speed 2.2 m/s = 0.44 m per 5 Hz step, a fast omnidirectional start", "candidate causes (not isolated, U): start-up accelerometer transient in VI-init,", "large inter-frame motion, 90 deg FOV resize 640 -> 504"]),
         dict(b=[11], title="Slow turn at the loop-closure match: under-estimated", why=["batch 11 (t = 19.8-21.6 s): the robot slows to 0.53 m/s and turns (yaw rate 0.49 rad/s)", "IMU |a| std 7.8 m/s^2 is HIGH: the spiky synthetic accelerometer dominates", "the loop-closure match for t = 20 s lies in this batch (images 100, 102)", "ratio 0.34: three times too short (U: cause not isolated)"]),
         dict(b=[30, 31], title="Loop-closure batches: scale over-estimated", why=["the two batches where loop closures were applied (273-102, 280-100)", "step length is OVER-estimated: 1.46 and 1.65 instead of 1.0", "(my inference) the closure ties the end to the early, under-scaled region", "so the scale node is pulled up; loop closure helps ATE (3.93 to 2.91 m) but not scale"])]
def case_for(t):
    t0 = 5.0; seg = 10.0
    if t < t0: return -1, 0.0
    i = int((t - t0) // seg)
    return (i, (t - t0) - i * seg) if i < 3 else (3, t - t0 - 3 * seg)
def fc_frame(t):
    T = DUR["failure_cases"]; ch = [(0, 5, "What fails"), (5, 15, "Case 1"), (15, 25, "Case 2"), (25, 35, "Case 3"), (35, T, "Pattern")]
    bt_ = d.bt[d.bt.run == "slam"].set_index("batch"); [st.remove(n_) for n_ in ("gt", "gt_g", "est_slam", "est_slam_g", "mk", "mk_g", "mg", "mg_g", "bgt", "bgt_g", "best", "best_g", "imu_rib", "arrT", "arrE")]; wd.hide_cloud("slam"); hide_graph(); ci, lt = case_for(t); info = {}
    tr = d.runs["slam"]
    if ci < 0:
        a = smooth(t / 5.0); wd.gt_tube(TS_END * smooth(t / 2.0), 0.06); wd.cloud_upto("slam", "rgb", int(TS_END * 10 * smooth(t / 3.0))); wd.est_tube("slam", TS_END * smooth(t / 3.0), 0.09); cam = CamPath(orbit([0, 0, 0.6], 29, 42, 230, 290, 0, 5, 5))(t)
    elif ci < 3:
        C = CASES[ci]; b0, b1 = C["b"][0], C["b"][-1]; ta, tb = bt_.loc[b0, "t_start"], bt_.loc[b1, "t_end"]; fly = smooth(lt / 1.8); play = smooth((lt - 1.5) / 6.0); ts_ = ta + (tb - ta) * play
        wd.gt_tube(TS_END, 0.04, glow=False); st.add("bgt", tube(d.gt.dense(tb, 20)[1][d.gt.dense(tb, 20)[0] >= ta], rgb("#FFFFFF"), 0.1), lit("defaultLit")); st.add("bgt_g", tube(d.gt.dense(tb, 20)[1][d.gt.dense(tb, 20)[0] >= ta], rgb("#FFFFFF"), 0.3), lit("defaultLitTransparency", base_color=[1, 1, 1, 0.14]))
        wd.est_tube("slam", min(tb, ts_ + 0.0) if False else tb, 0.11, name="best", ehi=3.0, t0=ta); st.remove("best_g"); wd.cloud_upto("slam", "rgb", int(tb * 10)); imu_ribbon(tb, ta, 20, scale=0.5)
        c = (d.gt.pos(ta) + d.gt.pos(tb)) / 2; wide = (np.array([0, 0, 0.8]) + 0) ; wcam = (np.array([20, -22, 15.0]), np.array([0, 0, 0.8])); az = 240 + 22 * lt / 10; r_ = 8.5 + 2.5 * np.linalg.norm(d.gt.pos(tb) - d.gt.pos(ta)) / 4
        ncam = (c + np.array([r_ * np.cos(np.radians(az)), r_ * np.sin(np.radians(az)), 9.0]), c + [0, 0, 0.7]); prev = (np.array([20 * np.cos(np.radians(230 + 60 * (ci) / 2)), 20 * np.sin(np.radians(230 + 60 * (ci) / 2)), 16.0]), np.array([0, 0, 0.8]))
        if ci == 0 or lt > 1.8: cam = (ncam[0] * fly + prev[0] * (1 - fly), ncam[1] * fly + prev[1] * (1 - fly), 50.0) if lt < 1.8 else (ncam[0], ncam[1], 50.0)
        else: cam = (ncam[0], ncam[1], 50.0)
        if ci > 0 and lt < 1.8: cam = (ncam[0] * fly + prev[0] * (1 - fly), ncam[1] * fly + prev[1] * (1 - fly), 50.0)
        marker_at("slam", ts_, "mk", FULL, 0.6); marker_at("gt", ts_, "mg", E.GT, 0.45); info = dict(ta=ta, tb=tb, ts=ts_, play=play, b0=b0, b1=b1, C=C)
    else:
        wd.gt_tube(TS_END, 0.05, glow=False); wd.cloud_upto("slam", "rgb", 600); wd.est_tube("slam", TS_END, 0.09); az = 270 + 40 * (t - 35) / 7; c = np.array([0, 0, 0.8]); cam = (c + np.array([27 * np.cos(np.radians(az)), 27 * np.sin(np.radians(az)), 17]), c, 50.0)
    img = st.render(*cam); ov = Ov(img)
    common_ov(ov, t, T, ch, [], 0, "fc", [("GT: PROVIDED", "PROVIDED"), ("EST: ESTIMATED", "ESTIMATED"), ("IMU: PROVIDED (synthetic)", "PROVIDED")], "slow motion x0.3 inside each case; poses interpolated for display")
    if ci < 0:
        aa = smooth(t / 0.7) * (1 - smooth((t - 4.2) / 0.8)); ov.title(t, "Where the metric scale fails", "worst batches of the full run (estimated / true step length per 10-image batch)", aa, y=330, size=46)
        ov.text((W / 2, 440), "H1 refuted: scale error 17 %, ATE 2.91 m, path ratio 0.65", 18, E.YEL, True, "mm", True, int(235 * aa))
    elif ci < 3:
        C = info["C"]; aa = smooth(lt / 0.7); b0, b1 = info["b0"], info["b1"]; rows = bt_.loc[b0:b1]; true_m = rows.gt_m.sum(); est_m = rows.fused_m.sum(); ratio = est_m / true_m
        ov.card([40, 110, 700, 352], 18, alpha=180, a=aa); ov.text((62, 124), f"case {ci + 1}/3:  {C['title']}", 18, "#ffffff", True, a=int(255 * aa)); ov.text((62, 158), f"batch{'es' if len(C['b']) > 1 else ''} {', '.join(str(x) for x in C['b'])}  (t = {info['ta']:.1f}-{info['tb']:.1f} s)", 13, "#c9d2e3", a=int(255 * aa))
        for i_, s_ in enumerate(C["why"]): ov.text((62, 190 + i_ * 22), s_, 12.5, "#e8ecf4" if i_ < len(C["why"]) - (1 if ci < 2 else 0) or True else "#9aa3b2", a=int(255 * aa))
        ov.text((62, 290), f"IMU |a| std {rows.acc_std.mean():.1f} m/s^2 (batch median {bt_.acc_std.median():.1f}) | true speed {rows.speed_gt.mean():.2f} m/s | yaw rate {rows.gyro_mean.mean():.2f} rad/s", 11, "#9aa3b2", a=int(255 * aa)); ov.text((62, 312), "ribbon above the path: IMU excitation (height = |yaw rate|, colour = |accel|)", 11, "#9aa3b2", a=int(255 * aa))
        ov.card([1180, 110, 1880, 350], 18, alpha=180, a=aa); ov.text((1204, 124), "metric path length over the batch", 15, "#ffffff", True, a=int(255 * aa)); mx = max(true_m, est_m) * 1.1; L = 560; prog = smooth((lt - 0.8) / 1.4)
        ov.text((1204, 160), "true (ground truth)", 12, "#c9d2e3", a=int(255 * aa)); ov.rect([1204, 180, 1204 + L * true_m / mx * prog, 204], "#FFFFFF", int(240 * aa), 5); ov.text((1204 + L * true_m / mx * prog + 8, 182), f"{true_m * prog:.2f} m", 15, "#ffffff", True, a=int(255 * aa))
        ov.text((1204, 220), "estimated (fused, metric)", 12, "#c9d2e3", a=int(255 * aa)); ov.rect([1204, 240, 1204 + L * est_m / mx * prog, 264], RUNCOL["slam"], int(240 * aa), 5); ov.text((1204 + L * est_m / mx * prog + 8, 242), f"{est_m * prog:.2f} m", 15, RUNCOL["slam"], True, a=int(255 * aa))
        ov.text((1204, 290), "ratio estimated / true", 13, "#c9d2e3", a=int(255 * aa)); ov.text((1860, 284), f"{ratio:.2f}", 30, E.LC if abs(ratio - 1) > 0.25 else E.YEL, True, "ra", a=int(255 * aa)); ov.text((1204, 322), "(1.00 = metric scale)", 11, "#9aa3b2", a=int(255 * aa))
        k0 = int(2 * bt_.loc[b0, "t_start"] * 5); ims = [d.image(info["ta"] + (info["tb"] - info["ta"]) * q) for q in (0, 0.25, 0.5, 0.75, 1.0)]
        for i_, im in enumerate(ims): ov.pip(im, [40 + i_ * 208, 800 + 0, 40 + i_ * 208 + 196, 800 + 196 - 62], 12, a=aa)
        ov.text((40, 770), "input frames across the batch (PROVIDED)", 12, "#c9d2e3", True, a=int(255 * aa))
        pe = px(tr.pos(info["tb"]), cam)[0]; pg = px(d.gt.pos(info["tb"]), cam)[0]; ov.callout(pe, (pe[0] - 270, pe[1] - 110), [("estimate ends short" if ratio < 1 else "estimate overshoots", "#e8ecf4")], FULL, 13, title="estimate"); ov.dot(pg, 4.5, "#ffffff", ring="#000"); ov.text((pg[0] + 8, pg[1] - 18), "GT end", 12, "#ffffff", True, shadow=True)
    else:
        aa = smooth((t - 35) / 0.8); b = bt_; ov.card([60, 110, 1000, 640], 20, alpha=195, a=aa); ov.text((90, 128), "estimated / true step length, every batch of the full run", 17, "#ffffff", True, a=int(255 * aa))
        px0, px1, py0, py1 = 140, 960, 190, 590; Y = lambda v: py1 - (py1 - py0) * v / 2.0; ov.line([(px0, Y(1.0)), (px1, Y(1.0))], "#ffffff", 1.5, 170); ov.text((px0 - 8, Y(1.0)), "1.0", 11, "#ffffff", False, "rm"); prog = smooth((t - 35.4) / 2.5); n_ = int(len(b) * prog)
        for i_, r in enumerate(b.reset_index().itertuples()):
            if i_ >= n_: break
            x_ = px0 + (px1 - px0) * (i_ + 0.5) / len(b); col = E.LC if r.scale_ratio < 0.5 or r.scale_ratio > 1.3 else FULL; ov.rect([x_ - 9, min(Y(r.scale_ratio), py1), x_ + 9, py1], col, 235, 3)
            if i_ % 4 == 0: ov.text((x_, py1 + 6), str(r.batch), 10, "#9aa3b2", anchor="ma")
        ov.text((90, 612), "batch index", 11, "#9aa3b2"); ov.card([1060, 110, 1860, 520], 20, alpha=195, a=aa); ov.text((1090, 128), "what the data say (one run, 32 batches)", 17, "#ffffff", True, a=int(255 * aa))
        for i_, s_ in enumerate(["median ratio 0.63 (IMU) vs 0.36 (no IMU): the IMU helps but does not reach metric", "under-estimated early: ratios 0.30-0.40 in batches 0, 2, 4, 5, 11", "over-estimated in the loop-closure batches 30, 31 (1.46, 1.65)", "|scale error| vs yaw rate: Spearman rho = +0.63 on 32 batches (indicative)", "vs IMU |a| std: rho = +0.07 (p = 0.70): no relation; vs true speed rho = +0.23", "consumer-grade IMU noise: no effect (3.930 m vs 3.930 m): uninformative test", "H1 refuted (scale error 17 %); H2 refuted at the tested noise level"]):
            ov.text((1090, 172 + i_ * 44), s_, 13, "#e8ecf4" if i_ < 5 else E.YEL, a=int(255 * aa))
    return ov.done()

# ======================================================================================= driver
FRAME = dict(demo=demo_frame, gt_comparison=gt_frame, ablation=ab_frame, failure_cases=fc_frame)
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("--workers", type=int, default=3); ap.add_argument("--stills"); ap.add_argument("--out", default="/tmp/fvio_v2_stills"); ap.add_argument("--chunk", nargs=2, type=int); ap.add_argument("--part"); a = ap.parse_args()
    name = a.name; T = DUR[name]; n = int(round(T * FPS))
    if a.stills or a.chunk:
        setup(name)
        if name == "demo": load_morph()
        if name == "ablation": ab_setup()
        if name == "failure_cases": pass
        if a.stills:
            Path(a.out).mkdir(parents=True, exist_ok=True)
            for s in a.stills.split(","): t0 = time.time(); im = FRAME[name](float(s)); cv2.imwrite(f"{a.out}/{name}_{float(s):06.2f}.png", im); print("still", s, f"{time.time() - t0:.1f}s", flush=True)
            return
        i, k = a.chunk; lo, hi = i * n // k, (i + 1) * n // k; enc = Encoder(a.part); t0 = time.time()
        for f in range(lo, hi):
            enc.write(FRAME[name](f / FPS))
            if (f - lo) % 20 == 0: print(f"{name} chunk {i} frame {f - lo}/{hi - lo} {time.time() - t0:.0f}s", flush=True)
        enc.close(); return
    V2.mkdir(parents=True, exist_ok=True); tmp = Path(a.out); tmp.mkdir(parents=True, exist_ok=True); procs = []
    for i in range(a.workers): procs.append(subprocess.Popen([sys.executable, __file__, name, "--chunk", str(i), str(a.workers), "--part", str(tmp / f"{name}_part{i}.mp4")]))
    for p in procs: p.wait()
    lst = tmp / f"{name}_list.txt"; lst.write_text("".join(f"file '{tmp / f'{name}_part{i}.mp4'}'\n" for i in range(a.workers))); out = V2 / f"cinematic_{name}.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(out)], check=True); print("wrote", out)
if __name__ == "__main__": main()
