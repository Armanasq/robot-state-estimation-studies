"""DRS-VPT v2 cinematic videos.  python drs_v2_videos.py render <demo|gt|ablation|failure> <worker> <nworkers> [t_start t_end for stills: --still t1,t2,...]
   python drs_v2_videos.py assemble <name>          (concatenates worker segments into deliverables/v2/cinematic_*.mp4)"""
import sys, os, time, glob
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).resolve().parent))
import drs_v2_data as D, drs_v2_engine as E, drs_v2_scene as S
from drs_v2_engine import Canvas, smooth, smoother, seg, Path as CPath
df = D.load_df(); MJ = D.metrics_json()["summary"]["paper"]
SEGDIR = S.CACHE / "segments"; SEGDIR.mkdir(exist_ok=True)
N_ = len(df)
NOTE_INTERP = "30 fps display: logged stage poses are interpolated (slerp rotation, lerp centre) between the 4 logged poses; nothing in between was computed by the method."
TXT = (235, 238, 245); DIM = (170, 182, 210)
OUTC_RGB = {o: E.hexc(D.OUT_COL[o]) for o in D.OUTCOMES}
SHORT = {D.OUTCOMES[0]: "success", D.OUTCOMES[1]: "degraded", D.OUTCOMES[2]: "translation failure", D.OUTCOMES[3]: "rotation failure", D.OUTCOMES[4]: "rotation flip"}
def cnt(v, n=1): return f"{v:.{n}f}"

_stage = None
def stage():
    global _stage
    if _stage is None: _stage = E.Stage3D()
    return _stage

# ======================================================================= DEMO
class Demo:
    T = 78.0
    CH = [(0, "title"), (4.5, "1 scan + image"), (14, "2 transformer"), (25, "3 alignment"), (46, "4 atlas"), (62, "5 path map")]
    def __init__(self):
        self.hero_i = 88; self.f = None; self.shot = None; self.cur = None
        self.camA = CPath([(0, (16, -20, 12)), (8, (9, -11, 6)), (14, (5.5, -6.5, 3.2)), (26, (4.6, -6.0, 2.4)), (36, (-3.0, -6.5, 2.6)), (46, (-5.5, -4.0, 3.8))])
        self.tgtA = CPath([(0, (0, 3, 0.5)), (8, (0, 1.5, 0.3)), (14, (0.3, 1.0, 0.2)), (26, (0.3, 1.0, 0.25)), (36, (0.2, 1.2, 0.2)), (46, (0, 1.0, 0.6))])
        self.camC = CPath([(62, (-30, -36, 32)), (68, (-15, -24, 22)), (74, (13, -21, 19)), (78, (23, -13, 19))]); self.tgtC = CPath([(62, (0, 0, 0)), (78, (0, 0, 0.5))])
        self.tiles = None; self.r = df[df.frame == 176].iloc[0]
    def sceneA(self):
        if self.cur != "A":
            st = stage(); self.shot = S.PoseShot(st); self.f = D.Frame(self.hero_i); self.shot.load(self.f, radius=24.0); self.cur = "A"
    def sceneC(self):
        if self.cur != "C":
            st = stage(); st.clear(); P, path = S.world_map(); self.path = path
            h = np.clip((P[:, 2] + 0.5) / 5.5, 0, 1); col = (0.18 + 0.7 * D.colormap("viridis", 0.05 + 0.55 * h)) * 0.9
            pc = E.o3d.geometry.PointCloud(E.o3d.utility.Vector3dVector(P)); pc.estimate_normals(E.o3d.geometry.KDTreeSearchParamHybrid(0.8, 24)); pc.orient_normals_to_align_with_direction([0, 0, 1]); st.add_points("map", P, col, size=3.5, normals=np.asarray(pc.normals))
            S.add_ground(st, float(np.percentile(P[:, 2], 1)) - 0.05, extent=90.0)
            idx = np.minimum(np.arange(len(path)) // 2, N_ - 1); oc = np.array([D.hex2rgb(D.OUT_COL[m]) for m in df["mode"].values])[idx]
            sm = np.array([np.convolve(np.pad(path[:, k], 3, mode="edge"), np.ones(7) / 7, "valid") for k in range(3)]).T + np.array([0, 0, 0.15])
            st.add("path", E.tube(sm, 0.16, oc, 8), "defaultLit")
            for nm, mask, colr in (("open", df.open_field.values, (1.0, 1.0, 1.0)), ("wall", df.close_wall.values, (1.0, 0.85, 0.3))):
                fm = np.repeat(mask, 2)[:len(path)]; P0 = sm[:len(fm)][fm]; st.add_lines(f"curtain_{nm}", P0, P0 + np.array([0, 0, 2.6]), np.tile(colr, (len(P0), 1)), width=2.0)
            self.cur = "C"
    # ---- frames
    def frame(self, t):
        if t < 46: return self.frameA(t)
        if t < 62: return self.frameB(t)
        return self.frameC(t)
    def u_of(self, t):
        if t < 26: return 0.0
        if t < 29.5: return smoother((t - 26) / 3.5) * 1
        if t < 30.5: return 1.0
        if t < 34: return 1 + smoother((t - 30.5) / 3.5)
        if t < 35: return 2.0
        if t < 41.5: return 2 + smoother((t - 35) / 6.5)      # slow motion on the final level
        return 3.0
    def frameA(self, t):
        self.sceneA(); st = stage(); f = self.f; sh = self.shot; u = self.u_of(t)
        st.camera(self.camA(t), self.tgtA(t), 50)
        # layers
        show_gt = t >= 17.5; sh.gt(1.0 if show_gt else 0.0, tex=show_gt)
        est_a = smooth((t - 14.0) / 1.6)
        if est_a > 0:
            T = D.interp_chain(f.P[:4], u); sh.est("est", T, S.stage_color(u), r=0.04, scale=0.4 + 0.6 * est_a, glow=False)
        else: sh.hide("est")
        mix = smooth((t - 14.5) / 3.0) * 0.9 if t >= 14.5 else 0.0; Tc = D.interp_chain(f.P[:4], u) if est_a > 0 else f.P[0]
        cmix = smooth((t - 41.0) / 2.0)
        if t < 14.5: sh.sl.update("depth")
        else:
            c = sh.sl.colors("image", Tc, mix); cc = sh.sl.colors("conf")
            st.add_points("scan", sh.sl.P, (1 - cmix) * c + cmix * cc, size=5.0 + 2.5 * cmix, normals=sh.sl.N)
        im = st.render(); cv = Canvas(im); cv.bloom(0.45 + 0.5 * cmix, 150); cv.vignette(0.45)
        # --- HUD
        ta = 1.0
        S.header(cv, "DRS-VPT: registering a camera image to a LiDAR scan with no pose prior", "zero-shot, TartanGround P0000, HQWesternSaloon: image frame 176 against its own scan (paper protocol: scan randomly moved, no prior)")
        S.stamps(cv, 60, 112, ["PROVIDED", "ESTIMATED"] + (["DERIVED"] if show_gt else []))
        if t < 4.5:
            a = smooth(t / 1.0) * (1 - smooth((t - 3.6) / 0.9)); cv.card(60, 440, 780, 170, r=22, alpha=0.7, opacity=a); cv.text((92, 462), "DRS-VPT", 64, bold=True, alpha=a); cv.text((94, 545), "Fu & Fallon, arXiv 2609.12557  -  evaluated on rendered data", 22, color=DIM, alpha=a); cv.text((94, 578), "transformer proposes a pose, three unrolled alignment levels refine it", 18, color=DIM, alpha=a)
        for ch, (t0, d, title, sub) in enumerate([(4.5, 5.5, "SCAN + IMAGE", "a LiDAR scan and one RGB image, no initial pose"), (14, 6, "THE TRANSFORMER PROPOSES", "coarse pose in the scan frame"), (25, 5.2, "THREE ALIGNMENT LEVELS", "direct alignment refines the proposal"), (41.5, 4.4, "CONFIDENCE", "per-point confidence of the model")]):
            E.chapter_card(cv, t, t0, d, [1, 2, 3, 3][ch] if ch < 3 else "3b", title, sub)
        # right stack
        if t >= 6:
            a = smooth((t - 6) / 1.2); Ts = [(f.P[4], (255, 255, 255))] if show_gt else []
            Ts = Ts + ([(Tc, "depth")] if est_a > 0 else [])
            ov = S.overlay_image(f, Ts, 420, point_r=2) if Ts else cv2.resize(f.img, (420, 420), interpolation=cv2.INTER_AREA)
            cv.card(1440, 150, 420, 420, ov, opacity=a)
            cap = "RGB image (PROVIDED)" if not Ts else ("scan projected, current pose (white = GT)" if show_gt else "scan projected, current pose")
            cv.text((1440, 580 - 2), cap, 13, color=DIM, alpha=a, shadow=False)
        if t >= 14:
            a = smooth((t - 14.0) / 1.2); S.metrics_card(cv, 1440, 606, 420, S.errs_rte_rre(f), u); i = int(np.clip(np.floor(u), 0, 2)); s_ = u - i
            din = [r_ for r_ in (self.r.depth_inlier_transformer, None, None, self.r.depth_inlier_final)]
            cv.text((1440, 812), f"depth-consistent pts (<10 cm): {self.r.depth_inlier_transformer:.2f} -> {self.r.depth_inlier_final:.2f}", 12, color=DIM, shadow=False)
        # callouts
        cE = D.cam_pose(f.P[4])[0]
        if 5.5 <= t < 14: 
            uv, z = st.proj(f.scan[np.argmin(np.linalg.norm(f.scan - np.array([-2.0, 4.0, 0.5]), axis=1))][None]); cv.callout(uv[0], (180, 640), ["46 168 points, 16 rings", "provided by the simulator"], title="LiDAR scan", color=(110, 170, 255), alpha=smooth((t - 6) / 1) * (1 - smooth((t - 13) / 1)))
        if 18 <= t < 26:
            c1 = D.cam_pose(f.P[0])[0]; uv, _ = st.proj(c1[None]); cv.callout(uv[0], (150, 700), [f"offset {f.err[0][1]:.2f} m, rotation {f.err[0][0]:.1f} deg", "GT frustum = white wireframe"], title="coarse pose (transformer only)", color=(230, 159, 0), alpha=smooth((t - 18) / 1) * (1 - smooth((t - 25) / 1)))
        if 26 <= t < 46 and est_a > 0:
            uv, _ = st.proj(D.cam_pose(Tc)[0][None]); a = smooth((t - 27) / 1)
            lab = ["transformer", "align L0", "align L1", "align L2 (final)"][int(np.clip(round(u), 0, 3))]; cv.callout(uv[0], (150, 700), [f"{lab}", "scan colours come from the image through the", "current pose: coherent colour = registered"], title="colour transfer (display only)", color=tuple(int(255 * c) for c in S.stage_color(u)), alpha=a * (1 - smooth((t - 45) / 0.8)) * (1.0 if t < 41.5 else 0.0))
        if 41.5 <= t < 46:
            a = smooth((t - 41.8) / 1) * (1 - smooth((t - 45.2) / 0.8)); sc_ = df[df.success].mean_conf.median(); cv.callout((960, 560), (150, 640), [f"mean confidence this frame: {self.r.mean_conf:.2f}", f"median over successes: {sc_:.2f}  |  failures: {df[~df.success].mean_conf.median():.2f}", "Spearman rho vs error: -0.64 (RTE), -0.67 (RRE)"], title="confidence glow (inferno)", color=(255, 190, 90), alpha=a)
        if t >= 41.5: E.colorbar(cv, 60, 930, 220, 12, "inferno", 0, 0.6, "per-point confidence (ESTIMATED)")
        S.footer(cv, NOTE_INTERP + "  Scan colours via image: display only.")
        E.timeline(cv, t, self.T, [(a, b) for a, b in self.CH]); return cv.finish()
    def frameB(self, t):
        self.sceneA(); st = stage(); f = self.f; sh = self.shot
        st.camera(self.camA(46) + np.array([2, 1, 0]) * (t - 46) * 0.2, self.tgtA(46), 50)
        sh.gt(0); sh.hide("est"); sh.sl.update("depth"); im = st.render(); cv = Canvas(im); cv.vignette(0.5)
        cv.card(0, 0, 1920, 1080, r=0, alpha=0.9, tint=(8, 11, 20), balpha=0, shadow=0, opacity=0.92)
        S.header(cv, "Registration atlas: all 295 image / scan pairs", "each tile = RGB image with the scan projected using the FINAL DRS-VPT pose (colour = depth); border = outcome")
        S.stamps(cv, 60, 112, ["PROVIDED", "ESTIMATED"])
        if self.tiles is None: self.tiles = S.tiles(52)
        px, py, pitch = 50, 160, 58; cols = 25; u = t - 46
        shown = int(np.clip(((u - 0.8) / 8.0), 0, 1) ** 1.3 * N_); focus = smooth((u - 11.5) / 1.5)
        modes = df["mode"].values; reg = df["regime"].values
        for i in range(N_):
            col, row = i % cols, i // cols; x = px + col * pitch; y = py + row * pitch
            if i >= shown: continue
            pop = smooth((u - 0.8 - (i / N_) * 8.0 * (1 / 1.0) ** 0) / 0.5) if False else 1.0
            tile = self.tiles[i].copy(); bc = OUTC_RGB[modes[i]]; dim = focus * (0.0 if reg[i] != "other" else 0.75)
            if dim > 0: tile = (tile * (1 - dim * 0.8)).astype(np.uint8)
            cv.img[y + 3:y + 55, x + 3:x + 55] = tile; bcol = tuple(int(c * (1 - 0.65 * dim)) for c in bc)
            cv2.rectangle(cv.img, (x + 1, y + 1), (x + 56, y + 56), bcol, 3 if reg[i] == "other" or focus < 0.5 else 4)
        # tallies
        cv.card(1530, 160, 340, 700, r=18, alpha=0.7); vc = df["mode"].value_counts(); y0 = 190; cv.text((1552, 176), "outcome (paper protocol)", 15, color=DIM, shadow=False)
        prog = np.clip(shown / N_, 0, 1)
        for k, o in enumerate(D.OUTCOMES):
            n = int(round(float((df["mode"].values[:shown] == o).sum()))); yy = 220 + k * 62; cv.circle((1566, yy + 12), 8, OUTC_RGB[o], -1); cv.text((1586, yy), SHORT[o], 17, color=TXT)
            cv.text((1850, yy), f"{n}", 22, bold=True, anchor="ra"); w = int(240 * (n / N_) * (N_ / max(vc.max(), 1)) * 0.95); cv.img[yy + 28:yy + 36, 1552:1552 + max(w, 2)] = OUTC_RGB[o]
        rec = 100 * float(df.success.values[:shown].mean()) if shown else 0.0
        cv.text((1552, 556), "recall (<5 deg and <2 m)", 15, color=DIM, shadow=False); cv.text((1552, 578), f"{rec:5.1f} %", 46, bold=True); cv.text((1552, 640), "paper: 99.71 % on KITTI", 13, color=DIM, shadow=False)
        cv.text((1552, 668), "median error, full / transformer only", 13, color=DIM, shadow=False); cv.text((1552, 688), f"{MJ['rte_median']:.3f} m, {MJ['rre_median']:.2f} deg", 22, bold=True)
        cv.text((1552, 718), f"{MJ['coarse_rte_median']:.3f} m, {MJ['coarse_rre_median']:.2f} deg", 18, color=S.PROV["ESTIMATED"] if False else (230, 159, 0))
        if focus > 0.01:
            a = focus; cv.card(60, 880, 1420, 100, r=16, alpha=0.75, opacity=a)
            def rg(m): d = df[m]; return d.success.mean() * 100, len(d), d.rte_final.median(), d.rre_final.median()
            ro, rw, rx = rg(df.open_field), rg(df.close_wall), rg(df.regime == "other")
            cv.text((84, 892), f"open field (sky >40 %, ground >40 %): n = {ro[1]}, recall {ro[0]:.0f} %, median {ro[2]:.2f} m / {ro[3]:.1f} deg", 17, alpha=a)
            cv.text((84, 922), f"close wall (median LiDAR depth <2 m, no sky or ground): n = {rw[1]}, recall {rw[0]:.0f} %, median {rw[2]:.2f} m / {rw[3]:.1f} deg", 17, alpha=a)
            cv.text((84, 952), f"all other scenes: n = {rx[1]}, recall {rx[0]:.0f} %, median {rx[2]:.2f} m / {rx[3]:.1f} deg      (bright tiles = the two failure regimes)", 17, alpha=a, color=DIM)
        E.chapter_card(cv, t, 46.0, 4.5, 4, "THE ATLAS", "one trajectory, 295 frames, every 2nd image")
        S.footer(cv, "Tiles are 52 px renders of PROVIDED images with ESTIMATED-pose projections; regime thresholds fixed in make_report.py.")
        E.timeline(cv, t, self.T, self.CH); return cv.finish()
    def frameC(self, t):
        self.sceneC(); st = stage(); st.camera(self.camC(t), self.tgtC(t), 48)
        im = st.render(); cv = Canvas(im); cv.bloom(0.3, 170); cv.vignette(0.45); u = t - 62
        S.header(cv, "Where along the path does registration fail?", "trajectory (z up) coloured by outcome of the final pose; context cloud = PROVIDED scans placed with the PROVIDED poses (display only)")
        S.stamps(cv, 60, 112, ["PROVIDED", "ESTIMATED", "DERIVED"])
        seq, Twb, path = D.world_path()
        def anchor(mask): fr = df.frame.values[mask]; return path[fr].mean(0) + np.array([0, 0, 1.5])
        for nm, mask, title, box, col in (("open", df.open_field.values, "open field", (150, 700), (255, 255, 255)), ("wall", df.close_wall.values, "close wall", (1180, 760), (255, 255, 255))):
            d = df[mask]; uv, _ = st.proj(anchor(mask)[None]); a = smooth((u - (1.5 if nm == "open" else 4.0)) / 1.0) * (1 - smooth((u - 15.0) / 1.0))
            cv.callout(uv[0], box, [f"n = {len(d)}, recall {d.success.mean() * 100:.0f} %", f"median {d.rte_final.median():.2f} m / {d.rre_final.median():.1f} deg", "sky >40 % and ground >40 %" if nm == "open" else "median depth <2 m, no sky or ground"], title=title, color=col, alpha=a)
        a = smooth((u - 7) / 1.2); cv.card(1440, 150, 420, 330, r=18, alpha=0.72, opacity=a)
        legend_items = [(SHORT[o], OUTC_RGB[o]) for o in D.OUTCOMES]
        for k, (lab, c) in enumerate(legend_items): cv.circle((1470, 180 + k * 26 + 9), 7, c, -1); cv.text((1488, 180 + k * 26), f"{lab}  ({int((df['mode'] == D.OUTCOMES[k]).sum())})", 16, alpha=a)
        cv.text((1462, 322), "overall (n = 295)", 13, color=DIM, alpha=a, shadow=False); cv.text((1462, 340), f"recall {MJ['recall_pct']:.1f} %   strict {MJ['recall_5cm_1deg_pct']:.1f} %", 22, bold=True, alpha=a)
        cv.text((1462, 380), f"median {MJ['rte_median']:.3f} m / {MJ['rre_median']:.2f} deg", 17, alpha=a); cv.text((1462, 408), f"transformer only: {MJ['coarse_rte_median']:.3f} m / {MJ['coarse_rre_median']:.2f} deg", 15, color=(230, 159, 0), alpha=a)
        cv.text((1462, 440), "one trajectory, one environment:", 12, color=DIM, alpha=a, shadow=False); cv.text((1462, 456), "indicative, not generalisable", 12, color=DIM, alpha=a, shadow=False)
        E.chapter_card(cv, t, 62.0, 4.5, 5, "THE PATH MAP", "two failure regimes along one trajectory")
        if t > 75: cv.fade(smooth((t - 75.2) / 2.8))
        if t > 75.5: a = smooth((t - 75.5) / 1.2); cv.text((960, 520), f"recall {MJ['recall_pct']:.1f} %  -  strict {MJ['recall_5cm_1deg_pct']:.1f} %", 40, bold=True, anchor="mm", alpha=a); cv.text((960, 580), f"refinement: median {MJ['coarse_rte_median']:.2f} m -> {MJ['rte_median']:.2f} m,  {MJ['coarse_rre_median']:.2f} -> {MJ['rre_median']:.2f} deg", 22, anchor="mm", color=DIM, alpha=a)
        S.footer(cv, "Open field and close wall halos mark frames in each regime (definitions: make_report.py).")
        E.timeline(cv, t, self.T, self.CH); return cv.finish()

VIDEOS = {"demo": (Demo, "cinematic_demo")}
def _more():
    import drs_v2_cases as C
    VIDEOS.update({"gt": (C.GTVideo, "cinematic_gt_comparison"), "ablation": (C.AblVideo, "cinematic_ablation"), "failure": (C.FailVideo, "cinematic_failure_cases")})


def render(name, wi, nw, stills=None):
    _more()
    cls, out = VIDEOS[name]; v = cls(); nfr = int(v.T * E.FPS); a = nfr * wi // nw; b = nfr * (wi + 1) // nw
    if stills:
        for ts in stills: cv2.imwrite(str(S.CACHE / f"still_{name}_{ts:06.2f}.png"), v.frame(ts)[..., ::-1]); print("still", ts, flush=True)
        return
    p = SEGDIR / f"{out}_{wi:02d}.mp4"; w = E.Writer(p); t0 = time.time()
    for i in range(a, b):
        w.write(v.frame(i / E.FPS))
        if (i - a) % 30 == 0: print(f"[{name} w{wi}] {i - a}/{b - a} {time.time() - t0:.0f}s", flush=True)
    w.close(); print("done", p, flush=True)

def assemble(name):
    _more()
    cls, out = VIDEOS[name]; segs = sorted(glob.glob(str(SEGDIR / f"{out}_*.mp4"))); E.concat_segments(segs, D.V2 / f"{out}.mp4"); print("wrote", D.V2 / f"{out}.mp4")

if __name__ == "__main__":
    a = sys.argv
    if a[1] == "render":
        stills = [float(x) for x in a[a.index("--still") + 1].split(",")] if "--still" in a else None
        render(a[2], int(a[3]), int(a[4]), stills)
    elif a[1] == "assemble": assemble(a[2])
