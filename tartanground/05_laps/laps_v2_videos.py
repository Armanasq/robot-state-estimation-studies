"""LAPS v2 cinematic videos.  python3 laps_v2_videos.py <demo|gt_comparison|ablation|failure_cases> [part nparts] [--stills t1,t2,..]
Each video is a pure function frame(t) -> BGR; parts are rendered in separate processes and concatenated by laps_v2_make.sh.
Display conventions (stated on screen): 10 Hz poses are interpolated (cubic spline / slerp) to 30 fps; meshes and pools are the 15-frame snapshots of the run (no morphing between them, except the white flash of newly mapped geometry);
mesh = 100k-triangle decimation of the snapshot, cropped to 13 m around the trajectory; the pool cloud is a random subset of the pool dump."""
import sys, os
from laps_v2_world import *

args = [a for a in sys.argv[1:] if not a.startswith("--")]; NAME = args[0] if args else "demo"; PART = int(args[1]) if len(args) > 1 else 0; NPARTS = int(args[2]) if len(args) > 2 else 1
STILLS = [float(x) for x in next((a.split("=")[1] for a in sys.argv if a.startswith("--stills=")), "").split(",") if x]; SS = float(os.environ.get("SS", 1.5))
V2.mkdir(parents=True, exist_ok=True)
FM = pd.read_csv(V2.parent / "metrics.csv").set_index("run")
CAP = "30 fps display: 10 Hz poses interpolated (spline/slerp) · meshes and pools are the 15-frame snapshots · mesh decimated to 100k triangles · pool = random 300k subset (70k drawn)"

class FB:
    """frame builder: graded 3D frame + glass cards + 2x overlay"""
    def __init__(s, img): s.base = grade(img); s.ov = Overlay()
    def card(s, x, y, w, h, title=None, r=16):
        glass(s.base, x, y, w, h, r); s.ov.rim(x, y, w, h, r)
        if title: s.ov.text(x + 16, y + 11, title, 15, "#ffffff", bold=True)
    def done(s): return s.ov.apply(s.base)
def kv(ov, x, y, rows, w=500, sz=17, gap=27):
    for i, (k, v, c) in enumerate(rows):
        ov.text(x, y + i * gap, k, sz, "#aab2c5"); ov.text(x + w, y + i * gap, v, sz, c, bold=True, anchor="ra")
def prov(ov, x, y, items): return stamps(ov, x, y, items)
def fmt_k(v): return f"{v / 1e3:.0f} k" if v < 1e6 else f"{v / 1e6:.2f} M"
def cbar_h(ov, x, y, w, h, cmap, labels, lo=0, hi=1):
    img = (cmap(np.linspace(lo, hi, w * 2))[None, :, :3].repeat(h * 2, 0) * 255).astype(np.uint8); ov.paste(np.dstack([img, np.full(img.shape[:2], 255, np.uint8)]), x, y)
    for fx, t in labels: ov.text(x + fx * w, y + h + 4, t, 12, "#c9d0df", anchor="ma")

class Show:
    def __init__(s, name, T, chapters, events):
        s.name, s.T, s.chapters, s.events = name, T, chapters, events; s.W = World(ss=SS)
    def run(s):
        nf = int(round(s.T * FPS)); idx = list(range(nf))
        if STILLS: idx = [int(round(t * FPS)) for t in STILLS]
        else: idx = idx[PART * nf // NPARTS:(PART + 1) * nf // NPARTS]
        out = None
        if not STILLS: out = Writer(V2 / (f"cinematic_{s.name}.mp4" if NPARTS == 1 else f"_part_{s.name}_{PART}.mp4"))
        t0 = time.time()
        for n, i in enumerate(idx):
            im = s.frame(i / FPS)
            if STILLS: cv2.imwrite(str(V2 / f"_still_{s.name}_{i / FPS:05.1f}.png"), np.clip(im, 0, 255).astype(np.uint8))
            else:
                out.write(im)
                if n % 30 == 0: print(f"{s.name} part {PART}: {n}/{len(idx)} {time.time() - t0:.0f}s", flush=True)
        if out: out.close()
    def chrome(s, fb, t, extra_caption=True):
        """timeline, caption, chapter card (shared by all shots)"""
        timeline(fb.ov, t, s.T, s.chapters, s.events)
        if extra_caption: fb.ov.text(40, 996, CAP, 11.5, "#7d869b")
        for k, (a, b, nm) in enumerate(s.chapters):
            if hasattr(s, "ch_titles") and k in s.ch_titles: chapter_card(fb.ov, t, a, k + 1 if s.ch_numbered else k, *s.ch_titles[k])
    ch_numbered = False

# ====================================================================================================================== 1. demo
class Demo(Show):
    def __init__(s):
        super().__init__("demo", 76.0, [(0, 3.8, "title"), (3.8, 22.0, "map grows"), (22.0, 36.0, "SDF"), (36.0, 52.0, "replay pool"), (52.0, 64.0, "uncertainty"), (64.0, 76.0, "result")], [(9.4, "frame 104: early region mapped"), (29.0, "slices"), (44.0, "pool 12.4 M"), (58.0, "dead code")])
        s.ch_titles = {1: ("The neural SDF grows from LiDAR scans", "589 scans, GT poses; one mesh snapshot every 15 frames (1.5 s)"), 2: ("What the network knows: the signed distance field", "two slices through the field; the zero level set is the surface"),
                       3: ("The replay pool: what the map remembers", "per-voxel cap of 256 samples, ranked by the reliability weight; colour = insertion age"), 4: ("Uncertainty-driven sampling: the score never reaches its threshold", "the score of the pool against the shipped threshold of 980"), 5: ("Result against the official reference", "final map, 0.1 m marching cubes, seed 42")}
        s.ch_numbered = False; W_ = s.W; D = W_.D; s.sm = D.sm.loc["laps"]; s.fx = np.array(sorted(s.sm.index)); s.pst = D.ps.loc["laps"]
        s.plF = Plot2D(500, 200, (0, 590), (0, 1.0), "frame", "", "quality of the map vs the official reference, 10 cm").add(lambda ax: [ax.plot(s.fx, s.sm[c], color=COL["dim"], lw=0.8, alpha=0.5) for c in ("precision_10cm", "recall_10cm", "fscore_10cm")]).finish()
        h584 = D.dump("laps", 584)["pool_frame_hist"].astype(float); s.h584 = h584; s.plH = Plot2D(500, 190, (0, 585), (0, h584.max() * 1.05 / 1e3), "frame at which the sample entered the pool", "k samples", "what is in the pool at the end (full pool, 12.4 M)")
        s.plH.add(lambda ax: (ax.bar(np.arange(585), h584 / 1e3, width=1.0, color=age_rgb(np.arange(585)), linewidth=0), ax.axvspan(0, 100, color="#ffffff", alpha=0.10))).finish()
        d = D.dump("laps", 584); s.unc = d["pool_unc"]; cnt, edges = np.histogram(s.unc, bins=np.linspace(0, 1050, 106)); s.uc = (cnt, edges)
        s.plU = Plot2D(500, 230, (0, 1050), (1, cnt.max() * 3), "uncertainty score of the pool samples", "samples", "the score has a hard ceiling of 100", logy=True)
        s.plU.add(lambda ax: ax.bar(edges[:-1], cnt, width=np.diff(edges), align="edge", color="#8aa0c8", linewidth=0)).finish()
        s.d104 = float(D.dump("laps", 104)["pool_frame_hist"][:100].sum())
    # -------------------------------------------------------------
    def f_of_t(s, t):
        if t < 3.8: return 588.0
        if t < 22.0: u = (t - 3.8) / 18.2; return 588 * (0.85 * u + 0.15 * smooth(u))
        if t < 36.0: return lerp(299, 584, smooth((t - 22) / 14.0))
        if t < 52.0: return 584.0
        return 588.0
    def cam_for(s, t):
        W_ = s.W; ctr = W_.ctr
        if t < 3.8: return CamPath(orbit(ctr, 44, -60, -20, 30, 4, 0, 3.8)).at(t)
        if t < 22.0:
            f = s.f_of_t(t); p = W_.D.cs(f); h = W_.heading(f); fol = (p - 15.0 * h + np.array([0, 0, 15.0]), p + 5 * h, 50.0)
            u = (t - 3.8) / 18.2; ang = np.radians(-35 + 90 * u); r = 36; wide = (ctr + np.array([r * np.sin(ang) * np.cos(0.66), -r * np.cos(ang) * np.cos(0.66), r * np.sin(0.66)]), ctr, 45.0); b = smooth((t - 9.0) / 5.5)
            return tuple(lerp(np.asarray(a, float), np.asarray(c, float), b) for a, c in zip(fol, wide))
        if t < 36.0:
            f = s.f_of_t(t); p = W_.D.cs(f); ang = np.radians(-38 + 70 * (t - 22) / 14.0); r = 24.0; c = 0.35 * p + 0.65 * ctr + np.array([0.0, 0.0, -0.3])
            return c + np.array([r * np.sin(ang) * 0.55, -r * np.cos(ang) * 0.55, r * 0.85]), c, 48.0
        if t < 52.0: return CamPath(orbit(ctr, 31, 15, 150, 36, 7, 36, 52)).at(t)
        if t < 64.0: return CamPath(orbit(ctr, 28, 150, 215, 26, 5, 52, 64)).at(t)
        return CamPath(orbit(ctr, 38, 215, 330, 32, 7, 64, 76)).at(t)
    def frame(s, t):
        W_ = s.W; st = W_.st; D = W_.D; f = s.f_of_t(t); eye, tgt, fov = s.cam_for(t); sf = D.snap_frame(f) if f < 588 else 588; sfd = min(sf, 584)
        chap = next(k for k, (a, b, _) in enumerate(s.chapters) if a <= t < b) if t < s.T else len(s.chapters) - 1
        # ---- scene content
        if chap == 0: W_.mesh("laps", 588, "err"); W_.hide("traj", "trajg", "pool", "dens", "slh", "slv"); W_._sl = None; W_.robot(f, False); st.show("ground", True)
        elif chap == 1:
            new = W_.new_mask("laps", sf) if sf < 588 else None; ts = (f - sf) / 10.0; fl = np.exp(-ts / 0.35); W_.mesh("laps", sf, "err", flash=(new, fl) if new is not None else None); W_.tube(f); W_.robot(f); W_.hide("pool", "dens", "slh", "slv"); W_._sl = None
        elif chap == 2:
            W_.hide("pool", "dens"); W_.mesh("laps", sf, "plain", dim=0.42, cut_z=0.02); W_.tube(f, 0.10, False); W_.robot(f); W_.slices(sfd)
        elif chap == 3:
            W_.hide("slh", "slv", "traj", "trajg"); W_._sl = None; W_.robot(588, False); pv = W_.pool_view("laps", sfd); sw = np.clip((t - 36.5) / 11.0, 0, 1); fp = lerp(14, 584, smooth(sw)); sfd = D.snap_frame(fp); sf = sfd; pv = W_.pool_view("laps", sfd)
            early = pv["fr"] < 100; emph = smooth((t - 47.0) / 2.0); C = age_rgb(pv["fr"]); C = np.where(early[:, None], C, C * (1 - 0.6 * emph)); st.s.set_sun_light(list(SUN), [1, 0.96, 0.9], 25000)
            W_.mesh("laps", sf, "plain", dim=0.30, cut_z=None); W_.pool("laps", sfd, C, eye, 3.2); W_.density(pv["P"], gain=1.0)
        elif chap == 4:
            W_.hide("traj", "trajg", "slh", "slv", "dens"); pv = W_.pool_view("laps", 584); u = pv["unc"]; hot = u > 50; v = np.clip(np.log10(u + 1e-2) / 2.0 + 1.0, 0, 1)
            base_c = matplotlib.colormaps["Blues"](0.25 + 0.45 * np.clip(np.log10(u + 1e-2) / 2 + 0.9, 0, 1))[:, :3] * 0.55; C = np.where(hot[:, None], np.array([0.85, 0.55, 0.78]), base_c); sz = 3.2
            W_.mesh("laps", 584, "plain", dim=0.28); W_.pool("laps", 584, C, eye, sz)
        else:
            W_.hide("pool", "dens", "slh", "slv"); W_.mesh("laps", 588, "err"); W_.tube(588.0, 0.12); W_.robot(588, False); st.s.set_sun_light(list(SUN), [1, 0.96, 0.9], 60000)
        if chap == 3 and t >= 36.0: pass
        if chap != 3: st.s.set_sun_light(list(SUN), [1, 0.96, 0.9], 60000)
        st.cam(eye, tgt, fov); fb = FB(st.render()); ov = fb.ov
        # ---- overlays
        if chap == 0: fb.base = title_card(ov, fb.base, t, 0.0, 3.8, "LAPS: what does an incremental neural map remember?", "TartanGround P0000, 589 LiDAR scans, GT poses · replay pool, uncertainty sampling, SDF", "released LAPS, unchanged, probed by our wrapper")
        if chap == 1: s.ch1(fb, t, f, sf, st)
        if chap == 2: s.ch2(fb, t, f, sfd, st, W_)
        if chap == 3: s.ch3(fb, t, st, W_, sfd, pv)
        if chap == 4: s.ch4(fb, t, st, W_, pv)
        if chap == 5: s.ch5(fb, t, st)
        s.chrome(fb, t); return fb.done()
    # ------------------------------------------------------------- chapters
    def metrics_rows(s, sf):
        r = s.sm.loc[min(sf, 588)]; return r
    def ch1(s, fb, t, f, sf, st):
        ov = fb.ov; r = s.sm.loc[sf]; p = s.pst.loc[min(sf, 584)]; fb.card(1340, 40, 540, 250, None); pl = s.plF; ov.paste(pl.rgba, 1350, 50); fx = s.fx[s.fx <= sf]
        for c, col, ls in (("precision_10cm", "#7aa7ff", 1.6), ("recall_10cm", "#ffb347", 1.6), ("fscore_10cm", "#ffffff", 2.4)):
            x, y = pl.map(fx, s.sm.loc[fx, c].values); ov.line([(1350 + a, 50 + b) for a, b in zip(x, y)], col, ls)
            ov.dot(1350 + x[-1], 50 + y[-1], 4.5, col)
        lx = 1366
        for nm, col in (("precision", "#7aa7ff"), ("recall", "#ffb347"), ("F-score", "#ffffff")): ov.rect(lx, 272, 14, 4, col, 1.0, 2); ov.text(lx + 19, 264, nm, 12, "#d5dbe8"); lx += ov.tw(nm, 12) + 42
        fb.card(1340, 310, 540, 232, "now"); rows = [("frame / time", f"{min(int(f), 588) + 1} / 589   {f / 10:.1f} s", "#eef1f7"), ("snapshot mesh", f"{int(r.n_tri) // 1000} k triangles   {r.area_m2:.0f} m2", "#eef1f7"), ("F-score @10 cm", f"{r.fscore_10cm:.3f}", "#ffffff"), ("precision / recall @10 cm", f"{r.precision_10cm:.3f} / {r.recall_10cm:.3f}", "#eef1f7"),
                                                                       ("accuracy, median", f"{100 * r.accuracy_median_m:.1f} cm", "#eef1f7"), ("replay pool", f"{p.pool_total / 1e6:.2f} M samples", "#eef1f7")]
        kv(ov, 1356, 346, rows, 508)
        xx = prov(ov, 1356, 512, ["PROVIDED", "ESTIMATED"]); ov.text(xx + 4, 513, "scans, poses | mesh, pool", 11, "#8f98ad")
        p0 = D_path = s.W.D.cs(f); h = s.W.heading(f); callout(ov, st, p0 + np.array([0, 0, 0.9]), [f"robot  t = {f / 10:.1f} s", f"frame {min(int(f), 588) + 1}"], (70, -90), "#ffd166", 16)
        ov.text(48, 892, "colour = distance of the mesh to the official reference (teal 0 cm, yellow 7 cm, vermillion >= 15 cm)", 14, "#c9d0df"); cbar_h(ov, 48, 920, 300, 10, ERRMAP, [(0, "0"), (0.33, "5"), (0.67, "10"), (1.0, ">=15 cm")])
        ov.text(380, 918, "trajectory tube: colour = time (violet early, yellow late)", 13, "#aab2c5")
    def ch2(s, fb, t, f, sfd, st, W_):
        ov = fb.ov; d = W_.D.dump("laps", sfd)
        fb.card(1340, 40, 540, 210, "signed distance field of the network"); cbar_h(ov, 1366, 100, 488, 18, SDFMAP, [(0, "-0.3 m"), (0.5, "0 (surface)"), (1.0, "+0.3 m")]); ov.text(1366, 82, "inside (negative)", 13, "#f2994a"); ov.text(1854, 82, "outside / free (positive)", 13, "#56b4e9", anchor="ra")
        ov.text(1366, 160, "white line = zero level set = the surface the mesh is extracted from", 14, "#eef1f7"); ov.text(1366, 186, "transparent = not mapped (fewer than 8 hash-grid corners)", 14, "#aab2c5"); ov.text(1366, 212, f"mapped share of the horizontal slice: {100 * (1 - np.isnan(d['slice_h_sdf']).mean()):.0f} %", 14, "#aab2c5")
        fb.card(1340, 270, 540, 170, "snapshot"); r = s.sm.loc[sfd]; kv(ov, 1356, 306, [("frame / time", f"{sfd + 1} / 589   {sfd / 10:.1f} s", "#eef1f7"), ("slices", "301 x 301 at 0.1 m", "#eef1f7"), ("F-score @10 cm of the mesh", f"{r.fscore_10cm:.3f}", "#ffffff")], 508)
        xx = prov(ov, 1356, 408, ["ESTIMATED"]); ov.text(xx + 4, 409, "network output sampled on a grid", 11, "#8f98ad")
        a = W_.zero_anchor(sfd); callout(ov, st, a, ["zero level set", "SDF = 0: the surface"], (110, 60), "#ffffff", 16)
        hd = d["heading"]; pv_top = np.array([d["robot_pos"][0] + 3.0 * hd[0], d["robot_pos"][1] + 3.0 * hd[1], 5.0]); callout(ov, st, pv_top, ["vertical slice", "along the heading, +-7.5 m"], (-260, -60), "#56b4e9", 15)
        callout(ov, st, np.array([d["robot_pos"][0] - 2.5 * hd[1], d["robot_pos"][1] + 2.5 * hd[0], 0.0]), ["horizontal slice", "sensor height, z = 0"], (-250, 110), "#f2994a", 15)
    def ch3(s, fb, t, st, W_, sfd, pv):
        ov = fb.ov; D = W_.D; d = pv["d"]; p = s.pst.loc[sfd]; h = d["pool_frame_hist"].astype(float); n = len(h)
        fb.card(1340, 40, 540, 212, None); ov.paste(s.plH.rgba, 1350, 46)
        # live composition at this snapshot, drawn over the final histogram as a bright line
        x, y = s.plH.map(np.arange(n), h / 1e3); ov.line([(1350 + a, 46 + b) for a, b in zip(x[::3], y[::3])], "#ffffff", 1.4, 0.9); ov.text(1350 + s.plH.map(300, 0)[0][0] - 40, 46 + 36, "white: composition now", 11, "#ffffff")
        xe = s.plH.map(100, 0)[0][0]; ov.text(1350 + xe + 4, 46 + 24, "frames 1-100 (early)", 11, "#ffffff")
        fb.card(1340, 270, 540, 262, "replay pool at this snapshot"); tot = d["pool_total"]; surv = h[:100].sum() / float(s.d104)
        rows = [("map frame", f"{sfd + 1} / 589", "#eef1f7"), ("pool size", f"{tot / 1e6:.2f} M samples", "#ffffff"), ("drawn here", f"{len(pv['P']) // 1000} k of a random 300 k subset", "#aab2c5"), ("from frames 1-100", f"{100 * p.frac_pool_from_first100:.1f} % of the pool", "#eef1f7"), ("early samples still in the pool", f"{100 * surv:.1f} %", "#ffd166"), ("mean sample age", f"{p.mean_age_frames:.0f} frames", "#eef1f7")]
        kv(ov, 1356, 306, rows, 508); xx = prov(ov, 1356, 484, ["ESTIMATED"]); ov.text(xx + 4, 485, "pool: LAPS internal, dumped by our wrapper", 11, "#8f98ad")
        emph = smooth((t - 47.0) / 2.0)
        if emph > 0.05: callout(ov, st, W_.ctr + np.array([0, 0, 2.5]), ["early samples (frames 1-100)", "bright; later samples dimmed"], (140, -120), "#ffffff", 16, a=emph)
        ov.text(48, 892, "colour = frame at which the sample entered the pool (violet early, yellow late)", 14, "#c9d0df"); cbar_h(ov, 48, 920, 300, 10, AGEMAP, [(0, "1"), (0.5, "295"), (1.0, "589")]); ov.text(380, 918, "floor glow = pool density (top view)", 13, "#aab2c5")
    def ch4(s, fb, t, st, W_, pv):
        ov = fb.ov; u = np.clip((t - 52.8) / 3.0, 0, 1); cnt, edges = s.uc
        fb.card(1300, 40, 580, 330, None); ov.paste(s.plU.rgba, 1320, 52)
        # bars grow in (log scale: grow the exponent)
        xs, ys = s.plU.map(edges[:-1] + np.diff(edges) / 2, np.maximum(cnt * smooth(u) ** 3, 1)); ov.text(1330, 56, "", 1)
        # threshold lines
        xt, yb = s.plU.map(980, 1); _, ytop = s.plU.map(980, s.plU.ylim[1]); x100 = s.plU.map(100, 1)[0][0]; x50 = s.plU.map(50, 1)[0][0]; sl = smooth((t - 55.5) / 2.0)
        ov.line([(1320 + x100, 52 + yb[0]), (1320 + x100, 52 + ytop[0])], "#ffffff", 1.6, 0.9 * sl); ov.text(1320 + x100 + 5, 52 + ytop[0] + 22, "ceiling: 100", 12, "#ffffff", sl)
        ov.line([(1320 + xt[0], 52 + yb[0]), (1320 + xt[0], 52 + ytop[0])], "#ff6b5a", 3.0, sl); ov.text(1320 + xt[0] - 6, 52 + ytop[0] + 6, "shipped T = 980", 13, "#ff6b5a", sl, bold=True, anchor="ra")
        ov.line([(1320 + x50, 52 + yb[0]), (1320 + x50, 52 + ytop[0] + 50)], "#d98bc0", 2.0, 0.9 * sl); ov.text(1320 + x50 + 6, 52 + ytop[0] + 44, "T = 50 (our extra run)", 12, "#d98bc0", sl)
        fb.card(1300, 390, 580, 270, "measured on the pool dumps"); p = s.pst.loc[584]; q = 0.9 + 0.1 * smooth((t - 56) / 2)
        rows = [("max score (all 39 dumps)", "100.0", "#ffffff"), ("pool above T = 980", "0.000 %", "#ff6b5a"), ("pool above T = 50", f"{100 * p.frac_unc_above_50:.1f} %", "#d98bc0"), ("median / 99th percentile", f"{p.unc_p50:.2f} / {p.unc_p99:.0f}", "#eef1f7"), ("meshes with sampling off vs on", "40 / 40 byte-identical", "#ffd166")]
        kv(ov, 1316, 426, rows, 548); ov.text(1316, 570, "get_batch needs score > 980, the score is bounded by 1 / 0.01 = 100:", 13, "#c9d0df"); ov.text(1316, 590, "the branch never fires; the run is plain uniform sampling.", 13, "#c9d0df"); xx = prov(ov, 1316, 622, ["ESTIMATED"]); ov.text(xx + 4, 623, "score evaluated by our wrapper (not exported by LAPS)", 11, "#8f98ad")
        ov.text(48, 940, "pool samples (70 k drawn): score above 50 in purple, the rest blue by log score; at the shipped threshold 980 no sample would glow", 14, "#c9d0df")
        callout(ov, st, W_.ctr + np.array([0, 0, 1.2]), ["0 samples above T = 980", "3.6 % above 50 (purple)"], (150, -130), "#d98bc0", 16, a=sl)
    def ch5(s, fb, t, st):
        ov = fb.ov; a = smooth((t - 64.6) / 1.2); r = FM.loc["laps"]; fb.card(60, 660, 1220, 300, None); ov.rect(60, 660, 6, 300, "#56b4e9", 0.9, 3)
        ov.text(100, 684, "Findings", 26, "#ffffff", bold=True); items = [("F-score @10 cm", f"{r.fscore_10cm:.3f}"), ("precision @10 cm", f"{r.precision_10cm:.3f}"), ("recall @10 cm", f"{r.recall_10cm:.3f}"), ("accuracy median", f"{100 * r.accuracy_median_m:.1f} cm")]
        for i, (k, v) in enumerate(items): x = 100 + i * 290; ov.text(x, 730, v, 46, "#ffffff", bold=True); ov.text(x, 790, k, 16, "#aab2c5")
        ov.text(100, 830, "Uncertainty-driven sampling is dead code in the shipped configuration (score <= 100 < 980): 40 / 40 meshes identical with it off.", 17, "#eef1f7")
        ov.text(100, 862, "Reliability retention vs random: F@10 0.664 vs 0.665, inside the LAPS seed spread 0.650-0.680.  Finer 0.05 m mesh: F@10 0.810.", 17, "#eef1f7")
        ov.text(100, 894, "One short sequence (111 m, 589 scans): catastrophic forgetting may not occur here, so the retention rule is untested in its strong form.", 15, "#aab2c5"); prov(ov, 100, 925, ["PROVIDED", "DERIVED", "ESTIMATED"])
        cbar_h(ov, 1400, 920, 300, 10, ERRMAP, [(0, "0"), (0.33, "5"), (0.67, "10"), (1.0, ">=15 cm")]); ov.text(1400, 892, "distance to the official reference", 14, "#c9d0df")


# ====================================================================================================================== 2. gt_comparison
class GT(Show):
    def __init__(s):
        super().__init__("gt_comparison", 56.0, [(0, 3.5, "title"), (3.5, 19.0, "accuracy"), (19.0, 34.0, "completeness"), (34.0, 47.0, "LAPS vs baseline"), (47.0, 56.0, "caveats")], [(12.0, "worst region"), (27.0, "unmapped range"), (40.5, "F@10 0.664 vs 0.665")])
        s.ch_titles = {1: ("Accuracy: is what was mapped right?", "mesh vertices coloured by distance to the official reference"), 2: ("Completeness: what is still missing?", "official reference points coloured by distance to the mesh"), 3: ("LAPS against the random-retention baseline", "same camera, final meshes, one seed (42)"), 4: ("Reading the numbers", "")}
        D = s.W.D; z = D.snap("laps", 588); s.z = z; s.dr = z["dr"].astype(np.float32); s.dv = z["dv"]; rng = np.random.default_rng(1); s.ridx = np.sort(rng.choice(len(D.ref), 380_000, replace=False)); s.drs = s.dr[s.ridx]
        s.zr = D.snap("randret", 588); s.drr = s.zr["dr"].astype(np.float32)
        near = D.tp.query(z["V"])[0] < 12.0; s.dvn = np.sort(s.dv[near].astype(float)) * 100; s.drn = np.sort(s.dr.astype(float)) * 100
        s.cdf = Plot2D(500, 215, (0.5, 300), (0, 1), "distance (cm)", "cumulative share", "error distribution of the final map", ticks=None).add(lambda ax: (ax.set_xscale("log"), ax.set_xlim(0.5, 300), ax.plot(s.dvn[::40], np.linspace(0, 1, len(s.dvn))[::40], color="#56b4e9", lw=1.8), ax.plot(s.drn[::800], np.linspace(0, 1, len(s.drn))[::800], color="#f2994a", lw=1.8), ax.axvline(5, color="w", ls=":", lw=0.8), ax.axvline(10, color="w", ls=":", lw=0.8))).finish()
        w = s.z["V"][np.argsort(-s.dv)]; ok = (s.dv < 0.35) & (D.tp.query(s.z["V"])[0] < 8.0); iw = np.where(ok)[0][np.argsort(-s.dv[ok])[40]]; s.worst = (s.z["V"][iw], float(s.dv[iw]))
        okb = (s.dv < 0.006) & (D.tp.query(s.z["V"])[0] < 6.0) & (s.z["V"][:, 2] > 0.0); ib = np.where(okb)[0]; ib = ib[len(ib) // 2] if len(ib) else int(np.argmin(s.dv)); s.best = (s.z["V"][ib], float(s.dv[ib]))
        mis = (s.dr > 0.3); rr_ = D.tp.query(D.ref)[0]; sel = np.where(mis & (rr_ > 6) & (rr_ < 10))[0]; s.miss = np.median(D.ref[sel], axis=0) if len(sel) else D.ref[np.argmax(s.dr)]; s.ctrl = D.ref[np.where(rr_ < 12)[0][::50]]
    def cam_for(s, t):
        c = s.W.ctr
        if t < 3.5: return CamPath(orbit(c, 42, -50, -20, 28, 4, 0, 3.5)).at(t)
        if t < 19.0:
            w, b = s.worst[0], s.best[0]
            keys = [(3.5, c + [-26, -30, 24], c, 45), (8.0, c + [-6, -26, 14], c + [2, 0, 1], 45), (11.5, w + [-4.5, -7.5, 3.5], w, 40), (15.0, b + [4, -8, 2.5], b, 40), (19.0, c + [24, -28, 22], c, 45)]
            return CamPath(keys).at(t)
        if t < 34.0: return CamPath(orbit(c, 40, 70, 190, 34, 6, 19, 34)).at(t)
        if t < 47.0: return CamPath([(34.0, c + [-6, -30, 17], c + [0, 2, 0], 44), (47.0, c + [8, -32, 20], c + [0, 2, 0], 44)]).at(t)
        return CamPath(orbit(c, 38, -10, 60, 30, 4, 47, 56)).at(t)
    def frame(s, t):
        W_ = s.W; st = W_.st; eye, tgt, fov = s.cam_for(t); chap = next(k for k, (a, b, _) in enumerate(s.chapters) if a <= t < b) if t < s.T else 4; st.cam(eye, tgt, fov); wipe_x = None
        if chap == 0: W_.mesh("laps", 588, "err"); W_.hide("ref")
        elif chap == 1: W_.mesh("laps", 588, "err"); W_.hide("ref")
        elif chap == 2:
            u = smooth((t - 19.5) / 5.0); W_.mesh("laps", 588, "plain", dim=0.30 + 0.0 * u)
            d = norm(np.array([1.0, 0.4, 0])); proj = (W_.D.ref[s.ridx] - W_.ctr) @ d; lim = lerp(-30, 30, u); keep = proj < lim; col = err_rgb(s.drs, 0.15)
            if keep.sum() > 10: W_.ref_pts(col[keep], s.ridx[keep], 1.7)
        elif chap == 3: W_.hide("ref"); W_.mesh("laps", 588, "err")
        else: W_.hide("ref"); W_.mesh("laps", 588, "err")
        W_.tube(588.0, 0.10, False); img = st.render()
        if chap == 3:
            W_.mesh("randret", 588, "err"); img2 = st.render(); xs = int(W * (0.5 + 0.38 * np.sin((t - 34.0) / 13.0 * 2 * np.pi * 0.9 - 0.3))) if t > 36 else int(W * 0.5); img = np.concatenate([img[:, :xs], img2[:, xs:]], 1); wipe_x = xs
        fb = FB(img); ov = fb.ov; r = FM.loc["laps"]
        if chap == 0: fb.base = title_card(ov, fb.base, t, 0.0, 3.5, "LAPS against the official reference", "accuracy, completeness and the random-retention baseline", "TartanGround P0000 · reference = official global cloud within 12 m of the trajectory (PROVIDED, subset DERIVED)")
        if chap == 1:
            fb.card(1340, 40, 540, 250, None); ov.paste(s.cdf.rgba, 1350, 50); u = smooth((t - 4.5) / 3.0)
            ov.text(1366, 268, "blue: accuracy (vertices within 12 m of the path)", 12, "#56b4e9")
            fb.card(1340, 310, 540, 250, "accuracy of the final mesh"); kv(ov, 1356, 346, [("precision @5 cm / @10 cm", f"{r.precision_5cm:.3f} / {r.precision_10cm:.3f}", "#ffffff"), ("accuracy median", f"{100 * r.accuracy_median_m:.1f} cm", "#ffffff"), ("accuracy mean", f"{100 * r.accuracy_mean_m:.1f} cm", "#eef1f7"), ("accuracy RMSE", f"{100 * r.accuracy_rmse_m:.1f} cm", "#eef1f7")], 508)
            ov.text(1356, 470, "median 3.2 cm, mean 6.9 cm: a few edge and thin-structure", 13, "#aab2c5"); ov.text(1356, 490, "regions carry most of the error (vermillion).", 13, "#aab2c5"); xx = prov(ov, 1356, 522, ["ESTIMATED", "PROVIDED"]); ov.text(xx + 4, 523, "mesh | reference", 11, "#8f98ad")
            a = smooth((t - 9.5) / 1.5) * (1 - smooth((t - 13.5) / 1.5)); callout(ov, st, s.worst[0], [f"worst region: {100 * s.worst[1]:.0f} cm", "mesh edge / thin structure"], (110, -100), "#ff6b5a", 17, a=a)
            a = smooth((t - 13.8) / 1.2) * (1 - smooth((t - 17.5) / 1.2)); callout(ov, st, s.best[0], [f"flat wall: {100 * s.best[1]:.1f} cm", "within the reference noise"], (110, -90), "#4cd6a0", 17, a=a)
            ov.text(48, 892, "mesh colour = distance to the official reference", 14, "#c9d0df"); cbar_h(ov, 48, 920, 300, 10, ERRMAP, [(0, "0"), (0.33, "5"), (0.67, "10"), (1.0, ">=15 cm")])
        if chap == 2:
            fb.card(1340, 40, 540, 250, None); ov.paste(s.cdf.rgba, 1350, 50); ov.text(1366, 268, "orange: completeness (every reference point, distance to the mesh)", 12, "#f2994a")
            fb.card(1340, 310, 540, 190, "completeness of the final mesh"); kv(ov, 1356, 346, [("recall @5 cm / @10 cm", f"{r.recall_5cm:.3f} / {r.recall_10cm:.3f}", "#ffffff"), ("completeness median", f"{100 * r.completeness_median_m:.1f} cm", "#ffffff"), ("completeness mean", f"{100 * r.completeness_mean_m:.0f} cm", "#eef1f7"), ("F-score @10 cm", f"{r.fscore_10cm:.3f}", "#eef1f7")], 508)
            fb.card(1340, 520, 540, 210, "recall @10 cm by distance to the nearest pose"); rec = [("0-2", 68), ("2-4", 69), ("4-6", 41), ("6-8", 19), ("8-10", 22), ("10-12", 14)]; uu = smooth((t - 22.0) / 3.0)
            for i, (k, v) in enumerate(rec): x = 1366 + i * 86; hh = 110 * v / 100 * uu; ov.rect(x, 700 - hh, 66, hh, "#f2994a" if v < 45 else "#56b4e9", 0.9, 4); ov.text(x + 33, 700 - hh - 20, f"{v} %", 13, "#ffffff", bold=True, anchor="ma"); ov.text(x + 33, 704, k + " m", 12, "#aab2c5", anchor="ma")
            ov.text(48, 892, "reference colour = distance to the mesh (teal near, vermillion not mapped); mesh dimmed", 14, "#c9d0df"); cbar_h(ov, 48, 920, 300, 10, ERRMAP, [(0, "0"), (0.33, "5"), (0.67, "10"), (1.0, ">=15 cm")])
            a = smooth((t - 26.0) / 1.5); callout(ov, st, s.miss, ["6-10 m from the path", "recall only 19-22 %"], (-330, -120), "#ff6b5a", 17, a=a); ov.text(380, 918, "380 k of 2.49 M reference points drawn", 13, "#aab2c5")
        if chap == 3:
            for x0, lab, col, rr2 in ((0, "LAPS (reliability retention)", COL["laps"], FM.loc["laps"]), (xs, "random retention (baseline)", COL["randret"], FM.loc["randret"])):
                pass
            fb.card(40, 190, 520, 200, None, ) if False else None
            lx = 40; fb.card(lx, 170, 470, 215, None); ov.rect(lx, 170, 6, 215, COL["laps"], 0.9, 3); ov.text(lx + 22, 184, "LAPS (reliability retention)", 20, COL["laps"], bold=True)
            kv(ov, lx + 22, 224, [("F-score @10 cm", f"{FM.loc['laps'].fscore_10cm:.3f}", "#ffffff"), ("precision / recall @10", f"{FM.loc['laps'].precision_10cm:.3f} / {FM.loc['laps'].recall_10cm:.3f}", "#eef1f7"), ("accuracy median", f"{100 * FM.loc['laps'].accuracy_median_m:.1f} cm", "#eef1f7"), ("Chamfer L1", f"{FM.loc['laps'].chamfer_l1_m:.3f} m", "#eef1f7")], 430)
            rx = 1410; fb.card(rx, 170, 470, 215, None); ov.rect(rx + 464, 170, 6, 215, COL["randret"], 0.9, 3); ov.text(rx + 22, 184, "random retention (baseline)", 20, COL["randret"], bold=True)
            kv(ov, rx + 22, 224, [("F-score @10 cm", f"{FM.loc['randret'].fscore_10cm:.3f}", "#ffffff"), ("precision / recall @10", f"{FM.loc['randret'].precision_10cm:.3f} / {FM.loc['randret'].recall_10cm:.3f}", "#eef1f7"), ("accuracy median", f"{100 * FM.loc['randret'].accuracy_median_m:.1f} cm", "#eef1f7"), ("Chamfer L1", f"{FM.loc['randret'].chamfer_l1_m:.3f} m", "#eef1f7")], 430)
            ov.line([(wipe_x, 400), (wipe_x, 850)], "#ffffff", 2.0, 0.85); ov.dot(wipe_x, 540, 17, "#ffffff", 0.95, ring="#10131c"); ov.text(wipe_x, 531, "<>", 15, "#10131c", bold=True, anchor="ma")
            fb.card(520, 860, 880, 120, None); ov.text(960, 874, "difference in F@10 cm: -0.001   |   LAPS seed spread: 0.650 - 0.680 (3 seeds)", 20, "#ffffff", bold=True, anchor="ma"); ov.text(960, 912, "reliability retention is not distinguishable from random retention on this sequence", 17, "#eef1f7", anchor="ma")
            ov.text(960, 942, "early-region persistence difference +1.08 points, 95 % CI [-1.65, +4.04]", 15, "#aab2c5", anchor="ma")
        if chap == 4:
            fb.card(60, 640, 1220, 300, None); ov.rect(60, 640, 6, 300, "#56b4e9", 0.9, 3); ov.text(100, 664, "Why absolute scores are low (and what that is not)", 24, "#ffffff", bold=True)
            for i, (k, v) in enumerate([("F@10 cm, 0.1 m mesh", "0.664"), ("F@10 cm, 0.05 m mesh", "0.810"), ("recall @10 cm, 0.05 m mesh", "0.772"), ("recall within 10 cm of a LiDAR return", "0.764")]): x = 100 + i * 290; ov.text(x, 708, v, 40, "#ffffff", bold=True); ov.text(x, 760, k, 14, "#aab2c5")
            ov.text(100, 800, "The 0.1 m marching-cubes resolution and LiDAR coverage, not the memory mechanism, dominate the absolute score.", 16, "#eef1f7"); ov.text(100, 828, "The map is accurate where it exists (median 3.2 cm) but incomplete: 76 % of the reference lies within 10 cm of any LiDAR return.", 16, "#eef1f7")
            ov.text(100, 856, "Precision counts mesh samples within 12 m of a pose; recall counts the whole 12 m reference, including surfaces the sensor cannot see.", 14, "#aab2c5"); ov.text(100, 880, "0.05 m run: earlier run, metrics_res005.json, seed 42 (V).", 13, "#8f98ad"); prov(ov, 100, 905, ["PROVIDED", "DERIVED", "ESTIMATED"])
        s.chrome(fb, t); return fb.done()

# ====================================================================================================================== 3. ablation
ARMS = ["laps", "randret", "sampoff", "t50"]; OFF = {"laps": (-25, -23, 0), "randret": (25, -23, 0), "sampoff": (-25, 23, 0), "t50": (25, 23, 0)}
class Ablation(Show):
    def __init__(s):
        super().__init__("ablation", 62.0, [(0, 4.0, "title"), (4.0, 13.0, "early region"), (13.0, 36.0, "does it survive?"), (36.0, 48.0, "seeds"), (48.0, 62.0, "cost")], [(13.0, "frame 104"), (36.0, "seed spread"), (48.0, "GPU memory")])
        s.ch_titles = {1: ("Four arms, same data, same camera", "early region (frames 1-100) bright, later regions dim; colour = distance to the reference"), 2: ("Does the early region survive?", "reference points that were within 10 cm at frame 104 and are not any more glow vermillion"), 3: ("Is any difference larger than the seed noise?", "F-score @10 cm of every final map"), 4: ("The dead branch is not free", "GPU memory, final maps are byte-identical")}
        D = s.W.D; s.early = D.tp.query(D.ref)[1] < EARLY_N; s.eidx = np.where(s.early)[0]; s.dr = {}
        s.dr104 = {k: D.snap(k, 104)["dr"][s.eidx].astype(np.float32) for k in ARMS}; s.lostcache = {}
        s.fgs = {k: D.fg.loc[k] for k in ARMS}; fx = np.arange(104, 589)
        def base(ax):
            for k in ARMS:
                f = s.fgs[k]; ax.plot(f.index, 100 * f.persist10, color=COL[k], lw=0.9, alpha=0.35)
        s.plP = Plot2D(500, 215, (104, 588), (88, 100.5), "frame", "%", "early-region persistence @10 cm").add(base).finish()
        s.sm = D.sm
    def lost(s, k, fr):
        key = (k, fr)
        if key not in s.lostcache:
            dr = s.W.D.snap(k, fr)["dr"][s.eidx].astype(np.float32); s.lostcache[key] = s.eidx[(s.dr104[k] < 0.10) & (dr >= 0.10)]
            if len(s.lostcache) > 12: s.lostcache.pop(next(iter(s.lostcache)))
        return s.lostcache[key]
    def f_of_t(s, t):
        if t < 13: return 104.0
        if t < 36: return lerp(104, 588, smooth((t - 13) / 23.0) * 0.4 + 0.6 * (t - 13) / 23.0)
        return 588.0
    def cam_for(s, t):
        c = s.W.ctr + np.array([-4, 0, 0]); o = lambda k: c + np.array(OFF[k]) + [4, 0, 0]
        if t < 4: return CamPath([(0, c + [-30, -95, 100], c, 40), (4, c + [-5, -78, 88], c, 40)]).at(t)
        if t < 13: return CamPath([(4, c + [-5, -78, 88], c, 40), (13, c + [0, -70, 92], c, 40)]).at(t)
        if t < 36: return CamPath([(13, c + [0, -70, 92], c, 40), (20, o("laps") + [-4, -34, 38], o("laps"), 42), (27, o("randret") + [4, -34, 38], o("randret"), 42), (32, o("t50") + [6, -36, 40], o("t50"), 42), (36, c + [0, -76, 92], c, 40)]).at(t)
        if t < 48: return CamPath(orbit(c, 100, -10, 25, 52, 4, 36, 48, 40)).at(t)
        return CamPath(orbit(c, 102, 25, 95, 50, 4, 48, 62, 40)).at(t)
    def frame(s, t):
        W_ = s.W; st = W_.st; D = W_.D; f = s.f_of_t(t); fr = 588 if f >= 588 else D.snap_frame(f); eye, tgt, fov = s.cam_for(t); chap = next(k for k, (a, b, _) in enumerate(s.chapters) if a <= t < b) if t < s.T else 4
        W_.st.ground(W_.c, half=140.0) if not hasattr(s, "_g") else None; s._g = True
        for k in ARMS:
            W_.mesh(k, fr if chap > 0 else 104, "early", name="mesh_" + k, off=OFF[k]); W_.tube(min(f, 104.0) if chap < 2 else min(f, 588.0), 0.12, False, "traj_" + k, OFF[k])
        W_.hide("mesh", "traj", "trajg")
        for k in ARMS:
            if 12.0 < t < 48.0 and fr >= 119:
                L = s.lost(k, fr); W_.ref_pts(np.tile([1.0, 0.35, 0.18], (len(L), 1)), L, 3.0, "lost_" + k, OFF[k])
            else: W_.hide("lost_" + k)
        st.cam(eye, tgt, fov); fb = FB(st.render()); ov = fb.ov
        if chap == 0: fb.base = title_card(ov, fb.base, t, 0.0, 4.0, "Ablation: retention rule and uncertainty sampling", "LAPS | random retention | sampling off | threshold 50", "TartanGround P0000 · four final maps on one stage, one seed (42), early region bright")
        # island labels (always)
        names = {"laps": "LAPS (shipped)", "randret": "random retention", "sampoff": "sampling off  (byte-identical to LAPS)", "t50": "threshold 50  (sampling active)"}
        for k in ARMS:
            p = W_.ctr + np.array(OFF[k]) + np.array([0, 0, 9.0]); x, y, z = st.project(p)[0]
            if chap in (1, 2) and z > 1 and 20 < x < W - 20 and 70 < y < H - 120:
                r = s.sm.loc[(k, fr if chap > 0 else 104)]; pf = D.fg.loc[(k, fr)].persist10 if (k, max(fr, 104)) in D.fg.index else 1.0; w = 330
                x = float(np.clip(x, w / 2 + 12, (1320 if chap == 2 else W) - w / 2 - 12)); fb.card(int(x - w / 2), int(y - 44), w, 84, None, 12); ov.rect(x - w / 2, y - 44, 5, 84, COL[k], 1.0, 2); ov.text(x - w / 2 + 16, y - 38, names[k], 15, COL[k], bold=True)
                ov.text(x - w / 2 + 16, y - 14, f"F@10 {r.fscore_10cm:.3f}   early recall {r.early_recall_10cm:.2f}", 14, "#eef1f7"); ov.text(x - w / 2 + 16, y + 8, f"persistence {100 * pf:.1f} %" + (f"   lost points {len(s.lost(k, fr)) / 1e3:.1f} k" if (fr >= 119) else ""), 14, "#ffd166")
        if chap == 1: ov.text(48, 892, "colour = distance to the reference (teal 0 cm ... vermillion >= 15 cm); bright = early region", 14, "#c9d0df"); cbar_h(ov, 48, 920, 300, 10, ERRMAP, [(0, "0"), (0.33, "5"), (0.67, "10"), (1.0, ">=15 cm")])
        if chap == 2:
            fb.card(1340, 40, 540, 250, None); ov.paste(s.plP.rgba, 1350, 50); lx = 1366
            for k in ARMS:
                f_ = s.fgs[k]; f_ = f_[f_.index <= fr]; x, y = s.plP.map(f_.index.values, 100 * f_.persist10.values); ov.line([(1350 + a, 50 + b) for a, b in zip(x, y)], COL[k], 2.0); ov.dot(1350 + x[-1], 50 + y[-1], 4, COL[k])
            for k, nm in (("laps", "LAPS"), ("randret", "random"), ("sampoff", "off"), ("t50", "T=50")): ov.rect(lx, 272, 14, 4, COL[k], 1, 2); ov.text(lx + 19, 264, nm, 12, "#d5dbe8"); lx += ov.tw(nm, 12) + 42
            fb.card(1340, 310, 540, 235, "early region, final snapshot vs frame 104"); kv(ov, 1356, 346, [("LAPS persistence @10 cm", "95.5 % [92.0, 97.6]", COL["laps"]), ("random retention", "94.5 % [91.8, 96.5]", COL["randret"]), ("T = 50", "92.6 % [88.4, 95.0]", COL["t50"]), ("paired LAPS - random", "+1.08 pts [-1.65, +4.04]", "#ffd166")], 508)
            ov.text(1356, 470, "lost points are net surface changes (later scans re-observe", 12.5, "#aab2c5"); ov.text(1356, 488, "the area), not proof that the pool forgot.", 12.5, "#aab2c5"); xx = prov(ov, 1356, 512, ["DERIVED"]); ov.text(xx + 4, 513, "from cached per-point errors, CI = 2 m block bootstrap", 11, "#8f98ad")
        if chap == 3:
            fb.card(500, 190, 920, 550, None); ov.text(530, 206, "F-score @10 cm of the final map, every run", 20, "#ffffff", bold=True); ov.text(530, 238, "dots = seeds / arms; band = LAPS seed range 0.650-0.680", 14, "#aab2c5")
            rows = [("LAPS", "laps", ["laps", "seed_laps_s1", "seed_laps_s2"]), ("threshold 50", "t50", ["t50", "seed_T50_s1", "seed_T50_s2"]), ("random retention", "randret", ["randret"]), ("sampling off", "sampoff", ["sampoff"]), ("random + off", "randboth", ["randboth"])]
            x0, x1, lo, hi = 800, 1380, 0.60, 0.80; mp = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0); u = smooth((t - 37.0) / 4.0)
            ov.rect(mp(0.650), 270, mp(0.680) - mp(0.650), 380, COL["laps"], 0.16, 4)
            for v in (0.6, 0.65, 0.7, 0.75, 0.8): ov.line([(mp(v), 660), (mp(v), 668)], "#8f98ad", 1.5); ov.text(mp(v), 672, f"{v:.2f}", 13, "#aab2c5", anchor="ma")
            for i, (lab, k, runs) in enumerate(rows):
                y = 300 + i * 72; ov.text(780, y - 10, lab, 17, COL[k], anchor="ra", bold=True)
                for j, rn in enumerate(runs):
                    v = FM.loc[rn].fscore_10cm; a = np.clip(u * (len(rows) * 1.0) - i * 0.4 - j * 0.15, 0, 1); ov.dot(mp(v), y, 9, COL[k], a, ring="#10131c"); ov.text(mp(v), y + (14 if j % 2 == 0 else -28), f"{v:.3f}", 12, "#dfe4ee", a, anchor="ma")
            ov.text(530, 706, "T = 50: 0.679 - 0.765, itself spread 0.086; LAPS 0.650 - 0.680; byte-identical arms land on one dot.", 14, "#eef1f7"); ov.text(530, 674 + 0, "", 1)
        if chap == 4:
            fb.card(520, 150, 880, 360, None); ov.text(550, 166, "GPU memory, torch allocated (GiB)", 20, "#ffffff", bold=True); u = smooth((t - 49.0) / 3.0)
            for i, (lab, key, k) in enumerate([("peak, sampling on (LAPS, T50)", "peak_gpu_alloc_MB", "laps"), ("peak, sampling off", "peak_gpu_alloc_MB", "sampoff"), ("end, sampling on", "end_gpu_alloc_MB", "laps"), ("end, sampling off", "end_gpu_alloc_MB", "sampoff")]):
                v = FM.loc[k][key] / 1024.0; y = 230 + i * 62; ov.text(840, y + 2, lab, 16, "#dfe4ee", anchor="ra"); ov.rect(860, y, 480 * v / 3.2 * u, 30, COL[k], 0.9, 6); ov.text(860 + 480 * v / 3.2 * u + 8, y + 3, f"{v * u:.2f}", 17, "#ffffff", bold=True)
            ov.text(550, 490, "Dead branch: deep-copies the hash grid and decoder for a score that never triggers.", 14, "#aab2c5")
            fb.card(520, 560, 880, 140, None); ov.text(960, 578, "No measurable benefit of the retention rule here; sampling not testable as shipped", 21, "#ffffff", bold=True, anchor="ma"); ov.text(960, 616, "short sequence (589 scans, 111 m): catastrophic forgetting may not occur; single seed for the ablation arms", 16, "#eef1f7", anchor="ma"); ov.text(960, 646, "run times are not comparable (shared machine); memory is deterministic", 14, "#aab2c5", anchor="ma")
        s.chrome(fb, t); return fb.done()

# ====================================================================================================================== 4. failure cases
class Fail(Show):
    def __init__(s):
        super().__init__("failure_cases", 78.0, [(0, 3.5, "title"), (3.5, 17.0, "1 dead code"), (17.0, 31.0, "2 sparse rings"), (31.0, 43.0, "3 height"), (43.0, 56.0, "4 retention"), (56.0, 68.0, "5 forgotten"), (68.0, 78.0, "summary")], [(10.0, "T=980 never fires"), (24.0, "recall collapses > 4 m"), (37.0, "blind above 3.5 m"), (50.0, "no spatial pattern"), (62.0, "lost points")])
        s.ch_titles = {1: ("1  Uncertainty-driven sampling never fires", "score <= 100 by construction, threshold 980"), 2: ("2  Sparse rings: recall collapses beyond 4 m", "16 rings 2 deg apart: 10 cm spacing at 2.9 m, 17 cm at 5 m"), 3: ("3  The beam never sees the floor or the ceiling", "+-15 deg, sensor 1.19 m above the floor"), 4: ("4  Reliability retention vs random: who recalls what?", "no spatial pattern where one wins consistently"), 5: ("5  Early-region points that were lost", "reference within 10 cm at frame 104, not at the end (LAPS)")}
        D = s.W.D; s.rr = D.tp.query(D.ref)[0]; s.rng = np.random.default_rng(2); s.drL = D.snap("laps", 588)["dr"].astype(np.float32); s.drR = D.snap("randret", 588)["dr"].astype(np.float32); s.dr104 = D.snap("laps", 104)["dr"].astype(np.float32)
        s.early = D.tp.query(D.ref)[1] < EARLY_N; s.near = np.where(s.rr < 12)[0]; s.ridx = np.sort(s.rng.choice(s.near, 300_000, replace=False))
        d = D.dump("laps", 584); s.unc = d["pool_unc"]; cnt, edges = np.histogram(s.unc, bins=np.linspace(0, 1050, 106)); s.uc = (cnt, edges)
        s.plU = Plot2D(520, 250, (0, 1050), (1, cnt.max() * 3), "uncertainty score of the pool samples (300 k subset, frame 584)", "samples", "score distribution vs threshold", logy=True).add(lambda ax: ax.bar(edges[:-1], cnt, width=np.diff(edges), align="edge", color="#8aa0c8", linewidth=0)).finish()
        both = (s.drL < .1) & (s.drR < .1); oL = (s.drL < .1) & ~(s.drR < .1); oR = ~(s.drL < .1) & (s.drR < .1); s.cnt4 = (both.sum(), oL.sum(), oR.sum(), (~(s.drL < .1) & ~(s.drR < .1)).sum())
        s.lost = np.where(s.early & (s.dr104 < .1) & (s.drL >= .1))[0]; s.keep5 = np.where(s.early & (s.dr104 < .1) & (s.drL < .1))[0]; s.f_rob = 300.0
    def cam_for(s, t):
        W_ = s.W; c = W_.ctr; p = W_.D.cs(s.f_rob)
        if t < 3.5: return CamPath(orbit(c, 40, -40, -10, 30, 3, 0, 3.5)).at(t)
        if t < 17: return CamPath(orbit(c, 30, 10, 70, 32, 4, 3.5, 17)).at(t)
        if t < 31: return CamPath([(17, p + [-8, -17, 12], p, 50), (24, p + [12, -15, 9], p + [0, 3, 0], 52), (31, p + [13, 10, 17], p, 50)]).at(t)
        if t < 43: return CamPath([(31, p + [-22, -22, 4], p + [0, 0, 1.0], 46), (43, p + [-24, 20, 5], p + [0, 0, 1.0], 46)]).at(t)
        if t < 56: return CamPath(orbit(c, 36, 190, 260, 40, 4, 43, 56)).at(t)
        if t < 68: return CamPath(orbit(c, 33, 260, 330, 36, 4, 56, 68)).at(t)
        return CamPath(orbit(c, 40, 330, 400, 32, 4, 68, 78)).at(t)
    def frame(s, t):
        W_ = s.W; st = W_.st; D = W_.D; eye, tgt, fov = s.cam_for(t); chap = next(k for k, (a, b, _) in enumerate(s.chapters) if a <= t < b) if t < s.T else 6; p = D.cs(s.f_rob)
        for n in ("pool", "ref", "scan", "rr0", "rr1", "rr2", "rr3", "rr4", "rr5", "cone", "slabs"): W_.hide(n)
        if chap in (0, 6): W_.mesh("laps", 588, "err"); W_.tube(588.0, 0.10, False)
        if chap == 1:
            pv = W_.pool_view("laps", 584); u = pv["unc"]; hot = u > 50; base = matplotlib.colormaps["Blues"](0.25 + 0.45 * np.clip(np.log10(u + 1e-2) / 2 + 0.9, 0, 1))[:, :3] * 0.6; C = np.where(hot[:, None], np.array([0.85, 0.55, 0.78]), base); W_.mesh("laps", 584, "plain", dim=0.25); W_.pool("laps", 584, C, eye, 3.0); W_.hide("traj", "trajg")
        elif chap == 2:
            W_.mesh("laps", 588, "plain", dim=0.30, cut_z=-0.95); W_.hide("traj", "trajg"); W_.scan_rings(s.f_rob); keep = s.ridx[s.rr[s.ridx] < 12]; W_.ref_pts(err_rgb(s.drL[keep], 0.15) * 0.8, keep, 1.6)
            for i, rm in enumerate((4, 6, 8, 10, 12)): ring_line(W_, p, rm, p[2] - 1.15, (0.9, 0.9, 0.95), 0.045, f"rr{i}")
        elif chap == 3:
            W_.mesh("laps", 588, "plain", dim=0.30, cut_z=-0.95); W_.hide("traj", "trajg"); keep = s.ridx; col = np.where((s.drL[keep] < 0.1)[:, None], np.array([0.30, 0.75, 0.9]), np.array([0.95, 0.38, 0.2])); W_.ref_pts(col, keep, 1.6)
            az = np.radians(np.arange(0, 360, 20)); A_ = []; B_ = []
            for sg in (-1, 1):
                for a in az: A_.append(p); B_.append(p + 12 * np.array([np.cos(a) * np.cos(np.radians(15)), np.sin(a) * np.cos(np.radians(15)), sg * np.sin(np.radians(15))]))
            ls = o3d.geometry.LineSet(o3d.utility.Vector3dVector(np.vstack([A_, B_])), o3d.utility.Vector2iVector([[i, len(A_) + i] for i in range(len(A_))])); ls.paint_uniform_color([1.0, 0.82, 0.3]); lm = rr.MaterialRecord(); lm.shader = "unlitLine"; lm.line_width = 1.5 * SS; st.put("cone", ls, lm)
        elif chap == 4:
            W_.mesh("laps", 588, "plain", dim=0.20); W_.hide("traj", "trajg"); keep = s.ridx; L = s.drL[keep] < .1; R = s.drR[keep] < .1; sel = ~(L & R) & (L | R | True)
            col = np.where((L & ~R)[:, None], np.array([0.34, 0.71, 0.91]), np.where((R & ~L)[:, None], np.array([0.94, 0.51, 0.29]), np.where((L & R)[:, None], np.array([0.30, 0.34, 0.42]), np.array([0.45, 0.14, 0.14]))))
            W_.ref_pts(col, keep, 1.7)
        elif chap == 5:
            W_.mesh("laps", 588, "plain", dim=0.18); W_.hide("traj", "trajg"); k1 = s.keep5[::6]; ex = np.concatenate([k1, s.lost]); col = np.vstack([np.tile([0.16, 0.45, 0.35], (len(k1), 1)), np.tile([1.0, 0.35, 0.18], (len(s.lost), 1))]); W_.ref_pts(col, ex, 2.4)
        st.cam(eye, tgt, fov); fb = FB(st.render()); ov = fb.ov
        if chap == 0: fb.base = title_card(ov, fb.base, t, 0.0, 3.5, "Where LAPS fails", "five failure cases, each with a measured diagnosis", "TartanGround P0000 · numbers from evaluation.md sections 0 and 4.6 (V)")
        if chap == 1:
            cnt, edges = s.uc; u = smooth((t - 4.5) / 3.0); fb.card(1300, 40, 580, 330, None); ov.paste(s.plU.rgba, 1320, 52); sl = smooth((t - 8.0) / 2.0)
            xt, yb = s.plU.map(980, 1); _, ytop = s.plU.map(980, s.plU.ylim[1]); ov.line([(1320 + xt[0], 52 + yb[0]), (1320 + xt[0], 52 + ytop[0])], "#ff6b5a", 3.0, sl); ov.text(1320 + xt[0] - 6, 52 + ytop[0] + 6, "shipped T = 980", 13, "#ff6b5a", sl, True, "ra")
            fb.card(1300, 390, 580, 230, "diagnosis"); kv(ov, 1316, 426, [("max score, 39 dumps", "100.0", "#ffffff"), ("pool above 980", "0.000 %", "#ff6b5a"), ("meshes, sampling on vs off", "40/40 identical", "#ffd166")], 548)
            ov.text(1316, 520, "bounded by 1 / 0.01 = 100 < 0.98e3: the branch is dead code", 13, "#c9d0df"); ov.text(1316, 540, "and still costs +0.3 GiB peak GPU memory.", 13, "#c9d0df"); xx = prov(ov, 1316, 572, ["ESTIMATED"]); ov.text(xx + 4, 573, "score evaluated by our wrapper", 11, "#8f98ad")
            tog = int(t * 1.5) % 2; a = smooth((t - 11.0) / 1.5); ov.rect(60, 660, 520, 120, "#0d111b", 0.7 * a, 14); ov.text(80, 672, "A/B mesh check  (cmp, byte level)", 16, "#ffffff", a, True); ov.text(80, 704, "A: sampling ON" if tog == 0 else "B: sampling OFF", 22, COL["laps"] if tog == 0 else COL["sampoff"], a, True); ov.text(80, 744, "|A - B| = 0 bytes in 40 / 40 meshes", 18, "#ffd166", a, True)
            ov.text(48, 892, "pool samples: purple = score above 50, blue = the rest by log score", 14, "#c9d0df")
        if chap == 2:
            fb.card(1340, 40, 540, 300, "recall @10 cm by distance to the nearest pose"); rec = [("0-2", 68), ("2-4", 69), ("4-6", 41), ("6-8", 19), ("8-10", 22), ("10-12", 14)]; u = smooth((t - 19.0) / 3.0)
            for i, (k, v) in enumerate(rec): x = 1366 + i * 86; hh = 190 * v / 100 * u; ov.rect(x, 310 - hh, 66, hh, "#f2994a" if v < 45 else "#56b4e9", 0.9, 4); ov.text(x + 33, 310 - hh - 20, f"{v} %", 14, "#ffffff", bold=True, anchor="ma"); ov.text(x + 33, 314, k + " m", 12, "#aab2c5", anchor="ma")
            fb.card(1340, 360, 540, 190, "diagnosis"); ov.text(1356, 396, "ring spacing 2 deg: 10 cm at 2.9 m, 17 cm at 5 m", 14, "#eef1f7"); ov.text(1356, 422, "76.4 % of the reference is within 10 cm of a LiDAR return;", 14, "#eef1f7"); ov.text(1356, 448, "54 % of the missed points do have one (the model, not the sensor).", 14, "#eef1f7"); xx = prov(ov, 1356, 500, ["PROVIDED", "DERIVED"]); ov.text(xx + 4, 501, "scan | recall by range", 11, "#8f98ad")
            for rm, lab in ((4, "4 m"), (6, "6 m"), (8, "8 m"), (10, "10 m"), (12, "12 m")): callout(ov, st, p + np.array([rm * 0.7, rm * 0.7, -1.15]), [lab], (6, 0), "#e8e8e8", 12, a=0.9, bold_first=False) if False else None
            ov.text(48, 892, "raw LiDAR scan (PROVIDED) coloured by ring; reference: teal = within 10 cm of the mesh, vermillion = missed; white circles = 4, 6, 8, 10, 12 m", 14, "#c9d0df")
            for rm in (4, 6, 8, 10, 12):
                q = st.project(p + np.array([rm, 0, -1.15]))[0]
                if q[2] > 0 and 0 < q[0] < W and 0 < q[1] < H: ov.rect(q[0] - 22, q[1] - 11, 44, 22, "#0d111b", 0.8, 8); ov.text(q[0], q[1] - 8, f"{rm} m", 13, "#ffffff", anchor="ma")
        if chap == 3:
            fb.card(1340, 40, 540, 290, "recall @10 cm by height z"); rows = [(">3.5 m", 18), ("2.5-3.5", 80), ("1.5-2.5", 78), ("0.5-1.5", 88), ("-0.5-0.5", 85), ("-1.5--0.5", 52)]; u = smooth((t - 33.0) / 3.0)
            for i, (k, v) in enumerate(rows): y = 80 + i * 40; ov.text(1480, y + 4, k, 14, "#aab2c5", anchor="ra"); ov.rect(1490, y, 330 * v / 100 * u, 26, "#f2994a" if v < 55 else "#56b4e9", 0.9, 5); ov.text(1490 + 330 * v / 100 * u + 8, y + 3, f"{v} %", 14, "#ffffff", bold=True)
            fb.card(1340, 350, 540, 170, "diagnosis"); ov.text(1356, 386, "beam +-15 deg, sensor 1.19 m above the floor:", 14, "#eef1f7"); ov.text(1356, 412, "the floor within 4.4 m and surfaces above about 3.5 m are", 14, "#eef1f7"); ov.text(1356, 438, "never sampled (gold rays = sensor field of view).", 14, "#eef1f7"); xx = prov(ov, 1356, 480, ["DERIVED"]); ov.text(xx + 4, 481, "recall by height, evaluation.md 4.6", 11, "#8f98ad")
            ov.text(48, 892, "reference points: blue = within 10 cm of the mesh, vermillion = missed; gold = LiDAR field of view (schematic cone)", 14, "#c9d0df"); callout(ov, st, p + np.array([0, 0, 4.2]), ["above 3.5 m", "recall 18 %"], (150, -60), "#ff6b5a", 16)
        if chap == 4:
            fb.card(1340, 40, 540, 300, "final maps, reference points within 10 cm?"); both, oL, oR, nn = s.cnt4; tot = both + oL + oR + nn
            for i, (lab, v, c) in enumerate([("both recall it", both, "#5b6578"), ("only LAPS", oL, COL["laps"]), ("only random retention", oR, COL["randret"]), ("neither", nn, "#a33a3a")]): y = 80 + i * 56; u = smooth((t - 45.0) / 3.0); ov.text(1356, y, lab, 16, "#dfe4ee"); ov.rect(1356, y + 24, 480 * (v / tot) * u + 2, 16, c, 0.95, 4); ov.text(1850, y, f"{100 * v / tot:.1f} %", 16, "#ffffff", bold=True, anchor="ra")
            fb.card(1340, 360, 540, 170, "diagnosis"); ov.text(1356, 396, f"disagreement: {100 * (oL + oR) / tot:.1f} % of the reference, split evenly", 14, "#eef1f7"); ov.text(1356, 422, f"(only LAPS {oL / 1e3:.0f} k, only random {oR / 1e3:.0f} k points): no spatial pattern.", 14, "#eef1f7"); ov.text(1356, 448, "F@10 0.664 vs 0.665; seed spread of LAPS 0.030.", 14, "#eef1f7"); xx = prov(ov, 1356, 490, ["DERIVED"]); ov.text(xx + 4, 491, "from cached point-to-mesh distances", 11, "#8f98ad")
            ov.text(48, 892, "reference points (300 k drawn): blue only LAPS, orange only random retention, grey both, dark red neither", 14, "#c9d0df")
        if chap == 5:
            fb.card(1340, 40, 540, 250, "early region, LAPS"); n_e = len(s.keep5) + len(s.lost); kv(ov, 1356, 76, [("points within 10 cm at frame 104", f"{n_e / 1e3:.0f} k", "#eef1f7"), ("lost by the end", f"{len(s.lost) / 1e3:.1f} k  ({100 * len(s.lost) / n_e:.1f} %)", "#ff6b5a"), ("persistence @10 cm", "95.5 % [92.0, 97.6]", "#ffffff"), ("random retention", "94.5 % [91.8, 96.5]", COL["randret"])], 508)
            ov.text(1356, 190, "lost = surface changed under later scans, not proof that the pool", 13, "#aab2c5"); ov.text(1356, 210, "forgot: random retention loses as many.", 13, "#aab2c5"); xx = prov(ov, 1356, 250, ["DERIVED"]); ov.text(xx + 4, 251, "cached per-point errors", 11, "#8f98ad")
            ov.text(48, 892, "early-region reference points (frames 1-100 region): green = kept, vermillion = lost between frame 104 and the end (6 : 1 subsample of the kept ones)", 14, "#c9d0df")
        if chap == 6:
            fb.card(60, 560, 1220, 390, None); ov.rect(60, 560, 6, 390, "#56b4e9", 0.9, 3); ov.text(100, 580, "Diagnoses", 26, "#ffffff", bold=True)
            for i, (a, b) in enumerate([("1  sampling is dead code", "score <= 100 < 980: sampling off gives 40/40 identical meshes; costs +0.3 GiB peak"), ("2  sparse rings", "recall 68 % within 4 m, 14-22 % beyond 6 m; 54 % of misses have a return nearby"), ("3  beam coverage", "floor within 4.4 m and heights above 3.5 m never sampled; 18 % recall above 3.5 m"), ("4  retention", "LAPS and random recall the same points; no spatial pattern"), ("5  forgetting", "4.5 % of early points lost; same under random retention (5.5 %)")]):
                y = 630 + i * 58; ov.text(100, y, a, 19, "#ffd166", bold=True); ov.text(420, y, b, 16, "#eef1f7")
        s.chrome(fb, t); return fb.done()

if __name__ == "__main__":
    {"demo": Demo, "gt_comparison": GT, "ablation": Ablation, "failure_cases": Fail}[NAME]().run()
