"""GT-comparison, ablation and failure-case videos (v2)."""
import sys
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).resolve().parent))
import drs_v2_data as D, drs_v2_engine as E, drs_v2_scene as S
from drs_v2_engine import Canvas, smooth, smoother, seg, Path as CPath
df = D.load_df(); MJ = D.metrics_json()["summary"]["paper"]
DIM = (170, 182, 210); ORANGE = (230, 159, 0); GREEN = (0, 158, 115); VERM = (213, 94, 0)
NOTE_INTERP = "30 fps display: logged stage poses are interpolated (slerp rotation, lerp centre) between the 4 logged poses; nothing in between was computed by the method."
OUTC = {o: E.hexc(D.OUT_COL[o]) for o in D.OUTCOMES}
SHORT = {D.OUTCOMES[0]: "success", D.OUTCOMES[1]: "degraded", D.OUTCOMES[2]: "translation failure", D.OUTCOMES[3]: "rotation failure", D.OUTCOMES[4]: "rotation flip"}
_stage = None
def stage():
    global _stage
    if _stage is None: _stage = E.Stage3D()
    return _stage
def idx_of(frame): return int(np.flatnonzero(df.frame.values == frame)[0])

def u_of(tl, t0=1.5, per=2.4, hold=0.6):
    """stage index vs local time: 0 until t0, then 3 sweeps with short holds, slow last sweep"""
    t = tl - t0
    if t <= 0: return 0.0
    seg_ = per + hold
    for k in range(3):
        if t < seg_ * (k + 1): return k + smoother(min(1.0, (t - seg_ * k) / (per * (1.4 if k == 2 else 1.0))))
    return 3.0

class CaseView:
    """one registration problem as a hero 3D shot + insets; shared by the GT-comparison and failure videos"""
    def __init__(self, frame, scale=1.0, R=None):
        self.frame = frame; self.i = idx_of(frame); self.r = df.iloc[self.i]; self.scale = scale; self.R = R; self.loaded = False
    def load(self):
        if self.loaded: return
        st = stage(); self.f = D.Frame(self.i); self.sh = S.PoseShot(st); self.sh.load(self.f, radius=26.0); self.loaded = True
        cs = [D.cam_pose(T)[0] for T in self.f.P]; self.cs = cs; sep = max(np.linalg.norm(cs[3] - cs[4]), np.linalg.norm(cs[0] - cs[4]))
        self.sep = sep; self.c0 = 0.5 * (cs[4] + cs[3]) + np.array([0, 1.0, 0.1]); self.Rd = self.R or (6.6 + 1.2 * min(sep, 12.0))
        self.agree_gt = S.agreement_stats(self.f, self.f.P[4]); self.agree_fin = S.agreement_stats(self.f, self.f.P[3]); self.agree_tr = S.agreement_stats(self.f, self.f.P[0])
    def cam(self, tl, L):
        az = 0.45 + 0.55 * (tl / max(L, 1)) * 2.0 - 0.5; el = 0.40 + 0.08 * np.sin(tl * 0.35)
        eye = self.c0 + self.Rd * np.array([np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)]); return eye, self.c0
    def draw3d(self, tl, L, u, trail=True, fail_color=None):
        self.load(); st = stage(); sh = self.sh; f = self.f; k = self.scale
        eye, tgt = self.cam(tl, L); st.camera(eye, tgt, 50)
        sh.gt(1.0, tex=True)
        a = smooth(tl / 1.2)
        Tu = D.interp_chain(f.P[:4], u); col = S.stage_color(u) if fail_color is None else (1 - smooth(u - 2.0)) * S.stage_color(u) + smooth(u - 2.0) * np.array(fail_color)
        sh.est("est", Tu, col, r=0.045 * k, scale=k, glow=False)
        Tc = Tu; mix = 0.9 * smooth((tl - 0.8) / 1.5)
        cmix = 0.0; c = sh.sl.colors("image", Tc, mix); st.add_points("scan", sh.sl.P, c, size=5.0, normals=sh.sl.N)
        if trail:   # tubes through the logged stage camera centres (stage trail)
            pts = np.array(self.cs[:4]); n = int(np.ceil(u)) if u > 0 else 0
            if u > 0.02:
                uu = np.linspace(0, u, 40); P = np.array([D.cam_pose(D.interp_chain(f.P[:4], x))[0] for x in uu]); cc = np.array([S.stage_color(x) for x in uu]); st.add("trail", E.tube(P, 0.025 * k, cc, 8), "defaultLit")
            else: st.remove("trail")
        return st.render()
    def hud(self, cv, tl, L, u, name, caption, diag_lines=None, diag_title=None, fail=False):
        st = stage(); f = self.f; r = self.r; sh = self.sh
        T = D.interp_chain(f.P[:4], u); a = smooth(tl / 1.0) * (1 - smooth((tl - (L - 0.7)) / 0.7))
        S.stamps(cv, 60, 112, ["PROVIDED", "DERIVED", "ESTIMATED"])
        E.chapter_card(cv, tl, 0.2, 3.8, name[0], name[1], name[2])
        ov = S.overlay_image(f, [(f.P[4], (255, 255, 255)), (T, "depth")], 380, point_r=2)
        cv.card(1480, 140, 380, 380, ov); cv.text((1480, 526), "scan projected: white = GT, colour = estimate", 12, color=DIM, shadow=False)
        ag = S.overlay_image(f, [(T, "depth")], 380, point_r=2, agree=(f.depth(), 0.10), dim=0.35)
        cv.card(1480, 566, 380, 380, ag); cv.text((1480, 952), "depth agreement vs PROVIDED render: green <10 cm", 12, color=DIM, shadow=False)
        i0 = int(np.clip(np.floor(u), 0, 2)); ag_now = S.agreement_stats(f, T); cv.text((1480, 970), f"depth-consistent now {ag_now:.2f} | final {self.agree_fin:.2f} | GT extrinsic {self.agree_gt:.2f}", 12, color=DIM, shadow=False) if False else None
        S.metrics_card(cv, 60, 740, 470, S.errs_rte_rre(f), u)
        # callouts
        cG = self.cs[4]; uv, _ = st.proj(cG[None]); 
        if tl > 1.0: cv.callout(uv[0], (130, 330), ["ground truth: DERIVED extrinsic", "validated on PROVIDED depth"], title="GT camera (white)", color=(255, 255, 255), size=15, alpha=smooth((tl - 1.0) / 0.8))
        cE = D.cam_pose(T)[0]; uv, _ = st.proj(cE[None]); lab = ["transformer", "align L0", "align L1", "align L2 (final)"][int(np.clip(round(u), 0, 3))]
        err_now = np.interp(u, [0, 1, 2, 3], [e[0] for e in S.errs_rte_rre(f)]); rr_now = np.interp(u, [0, 1, 2, 3], [e[1] for e in S.errs_rte_rre(f)])
        if tl > 1.5: cv.callout(uv[0], (130, 520), [f"{lab}: {err_now:.3f} m, {rr_now:.2f} deg"], title="DRS-VPT estimate", color=tuple(int(255 * c) for c in S.stage_color(u)), size=15, alpha=smooth((tl - 1.5) / 0.8))
        if diag_lines and tl > L * 0.62:
            h = len(diag_lines) * 23 + 50; al = smooth((tl - L * 0.62) / 1.0) * (1 - smooth((tl - (L - 0.7)) / 0.7)); y0 = 380
            cv.card(590, 750, 840, h, r=16, alpha=0.8, opacity=al, border=(255, 190, 90), balpha=0.5); cv.text((612, 760), diag_title, 18, bold=True, color=(255, 200, 110), alpha=al)
            for j, l in enumerate(diag_lines): cv.text((612, 790 + j * 23), l, 15, alpha=al)
        return cv

def lookup_tag(x): return x

# =================================================================================================== GT comparison
class GTVideo:
    T = 50.0; CASES = [252, 150, 122]; LEN = 13.0; T0 = 4.0
    TITLES = [("1", "PRECISE SUCCESS", "frame 252: strict-success pose (<1 deg, <5 cm)"), ("2", "TYPICAL SUCCESS", "frame 150: sub-5 cm, sub-degree after L2"), ("3", "JUST FAILING", "frame 122: 0.37 m, 5.2 deg: the image-space check flags it")]
    CH = [(0, "intro"), (4, "case 1"), (17, "case 2"), (30, "case 3"), (43, "summary")]
    def __init__(self): self.views = [CaseView(k) for k in self.CASES]
    def frame(self, t):
        if t < self.T0: k, tl, L = 0, 0.0, 1.0
        elif t < self.T0 + 3 * self.LEN: k = int((t - self.T0) // self.LEN); tl = (t - self.T0) - k * self.LEN; L = self.LEN
        else: k, tl, L = 2, self.LEN - 0.01, self.LEN
        v = self.views[k]; v.load(); u = u_of(tl, 1.2, 2.0, 0.4) if (self.T0 <= t < self.T0 + 3 * self.LEN) else (0.0 if t < self.T0 else 3.0)
        if t < self.T0: im = v.draw3d(t + 2.0, 20.0, 0.0, trail=False); u = 0.0
        else: im = v.draw3d(tl, L, u)
        cv = Canvas(im); cv.bloom(0.35, 160); cv.vignette(0.45)
        S.header(cv, "DRS-VPT estimate vs ground truth", "same scan, same image, three poses: ground truth (white), transformer-only to final (colour); P0000 paper protocol")
        if t < self.T0:
            a = smooth(t / 0.8) * (1 - smooth((t - 3.2) / 0.8)); S.stamps(cv, 60, 112, ["PROVIDED", "DERIVED", "ESTIMATED"])
            cv.card(60, 300, 1000, 380, r=22, alpha=0.78, opacity=a)
            for j, (s_, sz, b, c) in enumerate([("How do we know the answer?", 40, True, (255, 255, 255)), ("Ground truth = camera-LiDAR extrinsic [R | 0] (DERIVED from the dataset conventions,", 19, False, DIM), ("measured in the data audit; 88 % of projected LiDAR points within 10 cm of the PROVIDED", 19, False, DIM), ("rendered depth).  Estimates (ESTIMATED) are never used as ground truth.", 19, False, DIM), ("RTE = camera-centre error (m)   RRE = rotation geodesic angle (deg)", 19, True, (255, 255, 255)), ("success: RRE < 5 deg and RTE < 2 m   |   strict: RRE < 1 deg and RTE < 5 cm", 19, False, DIM)]): cv.text((92, 326 if j == 0 else 392 + (j - 1) * 34), s_, sz, bold=b, color=c, alpha=a)
        elif t < self.T0 + 3 * self.LEN:
            r = v.r; ti = self.TITLES[k]; sc_ = df[df.success].mean_conf.median()
            v.hud(cv, tl, L, u, ti, "", diag_lines=[f"final: {r.rte_final:.3f} m, {r.rre_final:.2f} deg  (transformer only: {r.rte_transformer:.3f} m, {r.rre_transformer:.2f} deg)", f"depth-consistent points <10 cm: transformer {r.depth_inlier_transformer:.2f} | final {r.depth_inlier_final:.2f} | GT extrinsic {r.depth_inlier_gt:.2f}", f"mean per-point confidence {r.mean_conf:.2f} (median over successes {sc_:.2f})", "colours on the scan: image colours through the current pose (display only)"][:4], diag_title="measured on this frame")
            if tl < 0.6: cv.fade(1 - smooth(tl / 0.6))
            if k < 2 and tl > L - 0.6: cv.fade(smooth((tl - (L - 0.6)) / 0.6))
        else:
            a = smooth((t - 43.0) / 1.0); S.stamps(cv, 60, 112, ["PROVIDED", "DERIVED", "ESTIMATED"]); cv.card(60, 260, 1400, 520, r=22, alpha=0.82, opacity=a)
            cv.text((92, 284), "All 295 frames (paper protocol)", 34, bold=True, alpha=a)
            rows = [("", "transformer only", "full DRS-VPT"), ("median camera-centre error", f"{MJ['coarse_rte_median']:.3f} m", f"{MJ['rte_median']:.3f} m"), ("median rotation error", f"{MJ['coarse_rre_median']:.2f} deg", f"{MJ['rre_median']:.2f} deg"),
                    ("recall (<5 deg, <2 m)", "48.1 %", f"{MJ['recall_pct']:.1f} %"), ("strict recall (<1 deg, <5 cm)", "0.0 %", f"{MJ['recall_5cm_1deg_pct']:.1f} %"), ("depth-consistent points <10 cm (median)", f"{df.depth_inlier_transformer.median():.2f}", f"{df.depth_inlier_final.median():.2f}  (GT extrinsic {df.depth_inlier_gt.median():.2f})")]
            for j, (a_, b_, c_) in enumerate(rows):
                y = 346 + j * 62; cv.text((92, y), a_, 21, color=DIM, alpha=a); cv.text((760, y), b_, 24 if j else 20, bold=True, color=ORANGE, alpha=a); cv.text((1020, y), c_, 24 if j else 20, bold=True, color=GREEN if j else (255, 255, 255), alpha=a)
                if j: cv.line((92, y - 12), (1430, y - 12), (80, 90, 115), 1, alpha=0.6 * a)
            cv.text((92, 730), "Reference points: paper reports 99.71 % recall on KITTI; one trajectory here, indicative only.", 15, color=DIM, alpha=a)
        S.footer(cv, NOTE_INTERP); E.timeline(cv, t, self.T, self.CH, events=[(self.T0 + k * self.LEN + 8.5, (0, 158, 115)) for k in range(3)])
        return cv.finish()

# =================================================================================================== failure cases
class FailVideo:
    T = 55.0; CASES = [570, 88, 126, 330]; LEN = 11.0; T0 = 4.0
    CH = [(0, "intro"), (4, "rotation flip"), (15, "close wall"), (26, "open field"), (37, "translation"), (48, "detector")]
    def __init__(self):
        self.views = [CaseView(k, scale=1.6 if k in (570, 330) else 1.0, R=None) for k in self.CASES]
        self.med = df[df.success][["median_scene_depth", "fov_coverage", "mean_conf", "sky_frac", "ground_frac"]].median()
    def facts(self, v):
        r = v.r; m = self.med; k = v.frame
        base = f"scene: median LiDAR depth {r.median_scene_depth:.1f} m (successes {m.median_scene_depth:.1f}), image coverage {r.fov_coverage:.2f} ({m.fov_coverage:.2f}), mean confidence {r.mean_conf:.2f} ({m.mean_conf:.2f})"
        err = f"error after L2: {r.rte_final:.2f} m, {r.rre_final:.1f} deg; transformer-only {r.rte_transformer:.2f} m, {r.rre_transformer:.1f} deg"
        flips = df[df['mode'].str.contains("flip")]; od = df[df.open_field]; cw = df[df.close_wall]; tf = df[df['mode'].str.contains("translation")]
        if k == 570: return "rotation flip (>= 90 deg)", [err, base, f"all 9 flips: mean confidence <= {flips.mean_conf.max():.2f}; sky {r.sky_frac * 100:.0f} %, ground {r.ground_frac * 100:.0f} %, no structure", "(my inference) flat ground rings look alike after a rotation about the vertical: the heading is unconstrained", "refinement keeps the wrong basin: L0-L2 do not move the pose across the flip"]
        if k == 88: return "close wall (median depth < 2 m)", [err, base, f"regime: n = {len(cw)}, recall {cw.success.mean() * 100:.0f} %, median {cw.rte_final.median():.2f} m / {cw.rre_final.median():.1f} deg", "(my inference) one wall plane fixes 3 of 6 degrees of freedom: sliding along it and turning about its normal are ambiguous", "L0 fixes the translation (1.89 to 0.39 m) but the rotation stays wrong"]
        if k == 126: return "open field (sky > 40 %, ground > 40 %)", [err, base, f"regime: n = {len(od)}, recall {od.success.mean() * 100:.0f} %, median {od.rte_final.median():.2f} m / {od.rre_final.median():.1f} deg", "(my inference) bare ground rings + horizon: little lateral or heading structure to align", "failure here is rotation (13.5 deg) more than translation"]
        return "translation failure (>= 2 m)", [err, base, f"all {len(tf)} translation failures are open-field frames (sky 45-48 %, ground 45-50 %)", "rotation is nearly right (2.5 deg) but the position is 3.0 m off: heading found, place not", "(my inference) the ground plane constrains height, not the position in the plane"]
    def frame(self, t):
        if t < self.T0: k, tl, L = 0, 0.0, 1.0
        elif t < self.T0 + 4 * self.LEN: k = int((t - self.T0) // self.LEN); tl = (t - self.T0) - k * self.LEN; L = self.LEN
        else: k, tl, L = 3, self.LEN - 0.01, self.LEN
        v = self.views[k]; v.load(); infail = self.T0 <= t < self.T0 + 4 * self.LEN
        u = u_of(tl, 1.0, 1.8, 0.3) if infail else (0.0 if t < self.T0 else 3.0)
        im = v.draw3d(tl if infail else (t + 1.0 if t < self.T0 else 5.0), L if infail else 20.0, u, fail_color=D.hex2rgb(D.OUT_COL[v.r["mode"]]))
        cv = Canvas(im); cv.bloom(0.35, 160); cv.vignette(0.45)
        S.header(cv, "Failure cases, same production value as the successes", "same shot grammar as the GT comparison: white = ground truth, colour = estimate; diagnosis below is measured, inference is tagged (my inference)")
        if t < self.T0:
            a = smooth(t / 0.8) * (1 - smooth((t - 3.2) / 0.8)); S.stamps(cv, 60, 112, ["PROVIDED", "DERIVED", "ESTIMATED"]); cv.card(60, 300, 1100, 250, r=22, alpha=0.78, opacity=a)
            cv.text((92, 326), "69.5 % of the 295 registrations succeed. Four failure modes carry the rest:", 28, bold=True, alpha=a); 
            for j, o in enumerate(D.OUTCOMES[1:] ): n = int((df['mode'] == o).sum()); cv.circle((104, 392 + j * 34 + 10), 8, OUTC[o], -1); cv.text((124, 392 + j * 34), f"{SHORT[o]}: {n} frames ({100 * n / len(df):.1f} %)", 21, alpha=a)
        elif infail:
            title, lines = self.facts(v); o = v.r["mode"]
            v.hud(cv, tl, L, u, (str(k + 1), ["ROTATION FLIP", "CLOSE WALL", "OPEN FIELD", "TRANSLATION FAILURE"][k], f"frame {v.frame}: {SHORT[o]} ({v.r.rte_final:.2f} m, {v.r.rre_final:.1f} deg)"), "", diag_lines=lines, diag_title="diagnosis: " + title)
            S.footer(cv, NOTE_INTERP + "  Depth agreement map uses the PROVIDED rendered depth.")
            if tl < 0.6: cv.fade(1 - smooth(tl / 0.6))
            if tl > L - 0.6: cv.fade(smooth((tl - (L - 0.6)) / 0.6))
        else:
            a = smooth((t - 48.0) / 1.0); cv.card(60, 240, 1400, 470, r=22, alpha=0.84, opacity=a)
            from sklearn.metrics import roc_auc_score
            auc = roc_auc_score(df.success, df.mean_conf); s_ = df[df.success].mean_conf; f_ = df[~df.success].mean_conf
            cv.text((92, 262), "Can the model tell when it failed?", 34, bold=True, alpha=a)
            cv.text((92, 330), f"mean per-point confidence: median {s_.median():.2f} for successes, {f_.median():.2f} for failures", 22, alpha=a)
            cv.text((92, 372), "Spearman rho vs camera-centre error -0.64, vs rotation error -0.67 (evaluation.md, Fig. 7)", 22, alpha=a)
            cv.text((92, 414), f"AUC (confidence ranks successes above failures): {auc:.2f}   (computed here from metrics.csv, one trajectory)", 22, alpha=a, bold=True)
            flips = df[df['mode'].str.contains("flip")]; cv.text((92, 456), f"all 9 rotation flips have mean confidence <= {flips.mean_conf.max():.2f} (success median {s_.median():.2f})", 22, alpha=a)
            cv.text((92, 520), "Caveats", 22, bold=True, color=(255, 200, 110), alpha=a)
            for j, l in enumerate(["one trajectory in one environment: shares are indicative, not generalisable", "cause of the domain gap vs KITTI (99.7 % paper recall) not isolated: rendering, sparse 16-ring LiDAR, close range are candidates (untested)", "in the earlier KITTI run the same confidence summary carried no signal (rho about -0.01, evaluation.md)"]): cv.text((92, 556 + j * 34), l, 18, color=DIM, alpha=a)
        E.timeline(cv, t, self.T, self.CH, events=[(self.T0 + k * self.LEN + 7.5, (213, 94, 0)) for k in range(4)])
        return cv.finish()

# =================================================================================================== ablation
def mini_cdf(w, h, series, thr, xlim, label, prog=1.0):
    """tiny CDF chart (log x); series [(values, rgb, name)], returns (h,w,3)"""
    im = np.zeros((h, w, 3), np.uint8); im[:] = (16, 20, 32); pad = 34; x0, x1, y0, y1 = pad + 6, w - 10, h - 30, 24
    lx = lambda v: x0 + (np.log10(np.clip(v, xlim[0], xlim[1])) - np.log10(xlim[0])) / (np.log10(xlim[1]) - np.log10(xlim[0])) * (x1 - x0); ly = lambda p: y0 + (y1 - y0) * p
    for p in (0, .25, .5, .75, 1): cv2.line(im, (x0, int(ly(p))), (x1, int(ly(p))), (40, 48, 68), 1)
    for th in thr: cv2.line(im, (int(lx(th)), y1), (int(lx(th)), y0), (120, 130, 160), 1, cv2.LINE_AA)
    for vals, col, name in series:
        v = np.sort(vals); p = np.arange(1, len(v) + 1) / len(v); m = p <= prog; pts = np.array([[lx(a), ly(b)] for a, b in zip(v[m], p[m])], np.int32)
        if len(pts) > 1: cv2.polylines(im, [pts], False, col, 2, cv2.LINE_AA)
    pil = [("0", y0), ("0.5", ly(.5)), ("1", y1)]
    return im, lx, ly

class AblVideo:
    T = 48.0; CH = [(0, "intro"), (4, "error space"), (20, "landscape"), (34, "flow + CDF")]
    def __init__(self):
        self.rt = {k: df[f"rte_{k}"].values for k in ("transformer", "L0", "L1", "final")}; self.rr = {k: df[f"rre_{k}"].values for k in ("transformer", "L0", "L1", "final")}
        self.conf = df.mean_conf.values; self.names = ["transformer", "L0", "L1", "final"]; self.scene = None
        self.camE = CPath([(0, (7.5, -9.5, 5.5)), (14, (9.5, -6.5, 5.0)), (24, (6.0, -9.0, 4.6)), (42, (5.0, 8.0, 6.0))]) if False else None
        # error-space axes: x = log10 RTE [-2.5, 1.5], y = log10 RRE [-1.5, 2.3], z = mean confidence [0, 0.6]
        self.sx, self.sy, self.sz = 2.3, 2.3, 3.6
        rt = np.logspace(np.log10(0.02), np.log10(5), 28); rr = np.logspace(np.log10(0.25), np.log10(30), 28); self.th_t, self.th_r = rt, rr
        self.Z = {k: np.array([[100 * ((self.rr[k] < r) & (self.rt[k] < t)).mean() for t in rt] for r in rr]) for k in self.names}
    def ex(self, lrt, lrr, cf): return np.stack([(np.asarray(lrt) + 2.5) / 4.0 * 2 * self.sx - self.sx, (np.asarray(lrr) + 1.5) / 3.8 * 2 * self.sy - self.sy, np.asarray(cf) / 0.6 * self.sz], -1)
    def pos(self, u):
        i = int(np.clip(np.floor(u), 0, 2)); s = u - i; a, b = self.names[i], self.names[i + 1]
        lt = (1 - s) * np.log10(self.rt[a]) + s * np.log10(self.rt[b]); lr = (1 - s) * np.log10(self.rr[a]) + s * np.log10(self.rr[b]); return lt, lr
    def build_space(self):
        st = stage(); st.clear(); self.scene = "space"
        sx, sy, sz = self.sx, self.sy, self.sz
        A = []; B = []; Cc = []
        for lt in np.arange(-2, 2): A.append([self.ex(lt, -1.5, 0)[0], self.ex(lt, -1.5, 0)[1], 0]); B.append([self.ex(lt, 2.3, 0)[0], self.ex(lt, 2.3, 0)[1], 0])
        for lr in np.arange(-1, 3): A.append([-sx, self.ex(-2.5, lr, 0)[1], 0]); B.append([sx, self.ex(1.5, lr, 0)[1], 0])
        for e in ((-sx, -sy), (sx, -sy), (sx, sy), (-sx, sy)): A.append([e[0], e[1], 0]); B.append([e[0], e[1], sz])
        A = np.array(A, float); B = np.array(B, float); st.add_lines("axes", A, B, np.tile([0.35, 0.42, 0.6], (len(A), 1)), 1.2)
        # success box (RTE < 2 m, RRE < 5 deg): wire box
        x2 = self.ex(np.log10(2.0), np.log10(5.0), 0.0)[:2]; box = []
        c = [[-sx, -sy, 0], [x2[0], -sy, 0], [x2[0], x2[1], 0], [-sx, x2[1], 0]]; top = [[a, b, sz] for a, b, _ in c]
        for i in range(4): box += [(c[i], c[(i + 1) % 4]), (top[i], top[(i + 1) % 4]), (c[i], top[i])]
        st.add_lines("box", np.array([b[0] for b in box], float), np.array([b[1] for b in box], float), np.tile([0.0, 0.62, 0.45], (12, 1)), 3.0)
        bx = E.o3d.geometry.TriangleMesh.create_box(1, 1, 1); V = np.asarray(bx.vertices); lo = np.array([-sx, -sy, 0.0]); hi = np.array([x2[0], x2[1], sz]); bx.vertices = E.o3d.utility.Vector3dVector(lo + V * (hi - lo)); bx.compute_vertex_normals(); bx.paint_uniform_color([0.0, 0.62, 0.45])
        st.add("boxfill", bx, "defaultLitTransparency", base_color=[0.0, 0.62, 0.45, 0.07])
        yy = np.linspace(-sy, sy, 4); zz = 0
        # floor
        Cn = np.array([[-sx - 0.4, sy + 0.4, -0.02], [sx + 0.4, sy + 0.4, -0.02], [sx + 0.4, -sy - 0.4, -0.02], [-sx - 0.4, -sy - 0.4, -0.02]]); img = np.zeros((8, 8, 4), np.uint8); img[..., :3] = (22, 30, 50); img[..., 3] = 150
        m, im = E.textured_quad(Cn, img, double=False, normal=(0, 0, 1)); st.add("floor", m, "defaultLitTransparency", albedo_img=im, base_color=[0.8, 0.85, 1, 1])
    def spheres(self, u, tcol):
        lt, lr = self.pos(u); P = self.ex(lt, lr, self.conf); i = int(np.clip(np.round(u), 0, 3)); ok = (np.interp(u, [0, 1, 2, 3], [0, 1, 2, 3]) >= 0) 
        a = self.names[i]; succ = (self.rr[a] < 5) & (self.rt[a] < 2); col = np.where(succ[:, None], np.array([[0.0, 0.62, 0.45]]), np.array([[0.84, 0.37, 0.0]]))
        meshes = None; V = []; F = []; C = []; base = E.o3d.geometry.TriangleMesh.create_sphere(0.09, 8); bv = np.asarray(base.vertices); bf = np.asarray(base.triangles); off = 0
        Vall = (P[:, None, :] + bv[None]).reshape(-1, 3); Fall = (bf[None] + (np.arange(len(P)) * len(bv))[:, None, None]).reshape(-1, 3); Call = np.repeat(col, len(bv), 0)
        m = E.o3d.geometry.TriangleMesh(E.o3d.utility.Vector3dVector(Vall), E.o3d.utility.Vector3iVector(Fall)); m.vertex_colors = E.o3d.utility.Vector3dVector(Call); m.compute_vertex_normals(); return m, succ
    def build_land(self):
        st = stage(); st.clear(); self.scene = "land"
        Cn = np.array([[-3.2, 3.2, -0.02], [3.2, 3.2, -0.02], [3.2, -3.2, -0.02], [-3.2, -3.2, -0.02]]); img = np.zeros((8, 8, 4), np.uint8); img[..., :3] = (22, 30, 50); img[..., 3] = 150
        m, im = E.textured_quad(Cn, img, double=False, normal=(0, 0, 1)); st.add("floor", m, "defaultLitTransparency", albedo_img=im, base_color=[0.8, 0.85, 1, 1])
    def surface(self, s):
        Z = (1 - s) * self.Z["transformer"] + s * self.Z["final"]; n = Z.shape[0]; xs = np.linspace(-2.8, 2.8, n); ys = np.linspace(-2.8, 2.8, n); X, Y = np.meshgrid(xs, ys)
        P = np.stack([X, Y, Z / 100 * 3.0], -1).reshape(-1, 3); col = D.colormap("viridis", (Z / 100).reshape(-1)); idx = np.arange(n * n).reshape(n, n); tri = []
        a = idx[:-1, :-1].ravel(); b = idx[:-1, 1:].ravel(); c = idx[1:, :-1].ravel(); d = idx[1:, 1:].ravel(); F = np.concatenate([np.stack([a, c, b], 1), np.stack([b, c, d], 1), np.stack([a, b, c], 1), np.stack([b, d, c], 1)])
        m = E.o3d.geometry.TriangleMesh(E.o3d.utility.Vector3dVector(P), E.o3d.utility.Vector3iVector(F)); m.vertex_colors = E.o3d.utility.Vector3dVector(col); m.compute_vertex_normals(); return m, Z
    def frame(self, t):
        st = stage(); cv = None
        if t < 20: return self.frame_space(t)
        if t < 34: return self.frame_land(t)
        return self.frame_flow(t)
    def common(self, cv, t, title, sub):
        S.header(cv, title, sub); S.stamps(cv, 60, 112, ["ESTIMATED", "PROVIDED", "DERIVED"]); E.timeline(cv, t, self.T, self.CH)
    def ticks(self, cv, st):
        sx, sy, sz = self.sx, self.sy, self.sz
        for lt in (-2, -1, 0, 1): p = self.ex(lt, -1.5, 0); uv, z = st.proj(np.array([[p[0], -sy - 0.35, 0.0]])); cv.text(uv[0], f"{10.0 ** lt:g} m", 14, color=(200, 210, 235), anchor="ma")
        for lr in (-1, 0, 1, 2): p = self.ex(-2.5, lr, 0); uv, z = st.proj(np.array([[sx + 0.35, p[1], 0.0]])); cv.text(uv[0], f"{10.0 ** lr:g} deg", 14, color=(200, 210, 235), anchor="lm")
        uv, _ = st.proj(np.array([[0, -sy - 0.95, 0.0]])); cv.text(uv[0], "camera-centre error (RTE, log)", 16, color=(235, 240, 250), anchor="ma", bold=True)
        uv, _ = st.proj(np.array([[sx + 1.0, 0.0, 0.0]])); cv.text(uv[0] + np.array([20, 24]), "rotation error (RRE, log)", 16, color=(235, 240, 250), anchor="la", bold=True)
        uv, _ = st.proj(np.array([[-sx, -sy, sz]])); cv.text(uv[0] + np.array([-12, -6]), "mean confidence 0.6", 14, color=(235, 240, 250), anchor="rm")
        uv, _ = st.proj(np.array([[-sx, -sy, 0.0]])); cv.text(uv[0] + np.array([-12, 0]), "0", 14, color=(235, 240, 250), anchor="rm")
    def frame_space(self, t):
        st = stage()
        if self.scene != "space": self.build_space()
        u = 0.0 if t < 6 else (smoother((t - 6) / 10.0) * 3.0 if t < 16 else 3.0)
        m, succ = self.spheres(u, None); st.add("pts", m, "defaultLit")
        az = 0.75 + 0.35 * np.sin(t * 0.18); R = 11.5; rgt = np.array([np.cos(az), np.sin(az), 0]); st.camera(np.array([R * np.sin(az), -R * np.cos(az), 6.2]) + rgt * 1.7, np.array([0, 0, 1.5]) + rgt * 1.7, 44)
        im = st.render(); cv = Canvas(im); cv.bloom(0.2, 190); cv.vignette(0.45)
        self.common(cv, t, "Error space: 295 frames, stage by stage", "each sphere = one frame at the current alignment level (interpolated between logged stages); green = inside the paper's success box")
        self.ticks(cv, st)
        if t < 4:
            a = smooth(t / 0.8) * (1 - smooth((t - 3.2) / 0.8)); cv.card(60, 300, 960, 200, r=22, alpha=0.78, opacity=a); cv.text((92, 326), "What does iterative refinement buy?", 40, bold=True, alpha=a); cv.text((94, 392), "DRS-VPT ablation on TartanGround P0000: transformer only vs alignment levels L0, L1, L2", 20, color=DIM, alpha=a); cv.text((94, 428), "n = 295, paper protocol (scan randomly moved, no pose prior)", 20, color=DIM, alpha=a)
        i = int(np.clip(np.round(u), 0, 3)); nm = ["transformer only", "after align L0", "after align L1", "after align L2 (final)"][i]; a_ = self.names[i]
        rec = 100 * ((self.rr[a_] < 5) & (self.rt[a_] < 2)).mean(); strict = 100 * ((self.rr[a_] < 1) & (self.rt[a_] < .05)).mean()
        # smooth counter between stages
        ii = int(np.clip(np.floor(u), 0, 2)); s_ = u - ii; recs = [100 * ((self.rr[k] < 5) & (self.rt[k] < 2)).mean() for k in self.names]; stricts = [100 * ((self.rr[k] < 1) & (self.rt[k] < .05)).mean() for k in self.names]; medt = [np.median(self.rt[k]) for k in self.names]; medr = [np.median(self.rr[k]) for k in self.names]
        f = lambda arr: (1 - s_) * arr[ii] + s_ * arr[ii + 1]
        cv.card(1440, 150, 420, 400, r=18, alpha=0.74); cv.text((1462, 164), "stage", 14, color=DIM, shadow=False); cv.text((1462, 184), nm, 22, bold=True, color=tuple(int(255 * c) for c in S.stage_color(min(u, 3))))
        cv.text((1462, 236), "recall (<5 deg, <2 m)", 14, color=DIM, shadow=False); cv.text((1462, 256), f"{f(recs):5.1f} %", 44, bold=True); cv.text((1462, 322), "strict recall (<1 deg, <5 cm)", 14, color=DIM, shadow=False); cv.text((1462, 342), f"{f(stricts):5.1f} %", 36, bold=True)
        cv.text((1462, 402), "median error", 14, color=DIM, shadow=False); cv.text((1462, 422), f"{f(medt):.3f} m   {f(medr):.2f} deg", 26, bold=True)
        cv.text((1462, 470), "n frames inside the box: " + f"{int(round(f([float(((self.rr[k] < 5) & (self.rt[k] < 2)).sum()) for k in self.names])))} / 295", 16)
        cv.text((1462, 500), "per-stage logged values; between stages: interpolated", 11, color=DIM, shadow=False)
        S.footer(cv, "Positions are the logged per-frame errors (log10), mean confidence is ESTIMATED; the morph between stages is a display interpolation in log space.")
        E.chapter_card(cv, t, 4.0, 4.0, 1, "ERROR SPACE", "every frame at every level")
        if t > 18: cv.fade(smooth((t - 19.4) / 0.6))
        return cv.finish()
    def frame_land(self, t):
        st = stage()
        if self.scene != "land": self.build_land()
        tl = t - 20; s = smoother((tl - 2.0) / 7.0); m, Z = self.surface(s); st.add("surf", m, "defaultLit")
        # markers
        pt = lambda tv, rv: (np.interp(np.log10(tv), np.log10(self.th_t), np.linspace(-2.8, 2.8, len(self.th_t))), np.interp(np.log10(rv), np.log10(self.th_r), np.linspace(-2.8, 2.8, len(self.th_r))))
        mk = []
        for (tv, rv, colr, nm) in ((2.0, 5.0, (1, 1, 1), "paper success"), (0.05, 1.0, (0.94, 0.89, 0.26), "strict")):
            x, y = pt(tv, rv); ex = [100 * ((self.rr[k] < rv) & (self.rt[k] < tv)).mean() for k in ("transformer", "final")]; val_ = (1 - s) * ex[0] + s * ex[1]; z = val_ / 100 * 3.0
            st.add(f"mk_{nm}", E.segments(np.array([[x, y, 0.0]]), np.array([[x, y, z + 0.6]]), 0.03, np.array([colr])), "defaultLit"); mk.append((np.array([x, y, z + 0.6]), nm, val_))
        az = 0.35 + 0.3 * np.sin(tl * 0.2); R = 10.5; rgt = np.array([np.cos(az), np.sin(az), 0]); st.camera(np.array([R * np.sin(az), -R * np.cos(az), 6.8]) + rgt * 1.0, np.array([0, 0, 1.0]) + rgt * 1.0, 46)
        im = st.render(); cv = Canvas(im); cv.bloom(0.2, 190); cv.vignette(0.45)
        self.common(cv, t, "Recall landscape: how many frames pass a given accuracy threshold?", "height = recall (% of 295 frames with RTE < x and RRE < y); x: 0.02-5 m, y: 0.25-30 deg (log); morphs from transformer-only to full DRS-VPT")
        for (p, nm, val) in mk:
            uv, _ = st.proj(p[None]); cv.callout(uv[0], (140 if nm.startswith("paper") else 1180, 620 if nm.startswith("paper") else 700), [f"{val:.1f} % of frames" + ("" if nm.startswith("paper") else ""), "RTE < 2 m and RRE < 5 deg" if nm.startswith("paper") else "RTE < 5 cm and RRE < 1 deg"], title=nm, color=(255, 255, 255) if nm.startswith("paper") else (240, 228, 66), size=15)
        sv = (1 - s) * 48.1 + s * MJ["recall_pct"]; ss = s * MJ["recall_5cm_1deg_pct"]
        cv.card(1440, 150, 420, 250, r=18, alpha=0.74); cv.text((1462, 164), "surface = " + ("transformer only" if s < 0.5 else "full DRS-VPT"), 18, bold=True, color=ORANGE if s < 0.5 else GREEN)
        cv.text((1462, 204), "recall (<5 deg, <2 m)", 14, color=DIM, shadow=False); cv.text((1462, 224), f"{sv:5.1f} %", 44, bold=True); cv.text((1462, 292), "strict recall (<1 deg, <5 cm)", 14, color=DIM, shadow=False); cv.text((1462, 312), f"{ss:5.1f} %", 36, bold=True)
        cv.text((1462, 366), "per-level recall: L0 69.8 %, L1 68.5 %, L2 69.5 %", 13, color=DIM, shadow=False); cv.text((1462, 384), "strict: L0 4.4 %, L1 33.2 %, L2 38.3 %", 13, color=DIM, shadow=False)
        E.colorbar(cv, 1440, 440, 220, 12, "viridis", 0, 100, "recall (%)", 3, "{:.0f}")
        E.chapter_card(cv, t, 20.0, 4.0, 2, "RECALL LANDSCAPE", "the surface rises where refinement helps")
        S.footer(cv, "Computed from the logged per-frame errors in metrics.csv (one run, one seed per frame; no confidence intervals from repeated runs).")
        if t < 21: cv.fade(1 - smooth((t - 20) / 0.8))
        if t > 32.5: cv.fade(smooth((t - 32.5) / 0.6))
        return cv.finish()
    def frame_flow(self, t):
        st = stage()
        if self.scene != "flow": self.build_space(); self.scene = "flow"
        tl = t - 34; a_ = smooth(tl / 3.0)
        # arrows: transformer -> final, coloured by crossing
        P0 = self.ex(np.log10(self.rt["transformer"]), np.log10(self.rr["transformer"]), self.conf); P1 = self.ex(np.log10(self.rt["final"]), np.log10(self.rr["final"]), self.conf)
        st0 = (self.rr["transformer"] < 5) & (self.rt["transformer"] < 2); st1 = df.success.values
        gain = (~st0) & st1; loss = st0 & (~st1); stay_ok = st0 & st1; stay_bad = (~st0) & (~st1)
        cols = np.where(gain[:, None], np.array([[0.0, 0.62, 0.45]]), np.where(loss[:, None], np.array([[0.84, 0.37, 0.0]]), np.where(stay_ok[:, None], np.array([[0.5, 0.55, 0.65]]), np.array([[0.35, 0.38, 0.5]]))))
        PE = P0 + (P1 - P0) * smoother(tl / 6.0) + np.array([0, 0, 1e-3])  # render_queue fix: zero-length segments (tl=0, or P1==P0) made filament throw "unknown exception"
        mesh = None; 
        st.add("flow", E.segments(P0, PE, 0.02, cols), "defaultLit")
        m, _ = self.spheres(3.0, None); st.add("pts", m, "defaultLit")
        az = 0.8 + 0.35 * np.sin(tl * 0.25); R = 11.5; rgt = np.array([np.cos(az), np.sin(az), 0]); st.camera(np.array([R * np.sin(az), -R * np.cos(az), 6.2]) + rgt * 1.9, np.array([0, 0, 1.5]) + rgt * 1.9, 44)
        im = st.render(); cv = Canvas(im); cv.bloom(0.2, 190); cv.vignette(0.45)
        self.common(cv, t, "Refinement as a flow field", "each line = one frame from its transformer-only error to its final error; green = frames moved INTO the success box, orange = moved OUT")
        self.ticks(cv, st)
        # CDF cards
        w_, h_ = 420, 250
        for j, (key, vals_, thr, xlim, lab) in enumerate((("rte", self.rt, (0.05, 2.0), (0.005, 20), "camera-centre error (m)"), ("rre", self.rr, (1.0, 5.0), (0.05, 200), "rotation error (deg)"))):
            prog = smooth((tl - 3.0 - 2.0 * j) / 5.0); im2, lx, ly = mini_cdf(w_, h_, [(vals_["transformer"], (0, 159, 230)[::-1] if False else (230, 159, 0), "transformer"), (vals_["final"], (0, 158, 115), "final")], thr, xlim, lab, prog)
            y = 150 + j * 275; cv.card(1440, y, w_, h_, im2, r=14); cv.text((1440 + 12, y + 4), lab + ": CDF", 13, color=DIM, shadow=False); cv.text((1440 + w_ - 10, y + h_ - 16), "log x", 11, color=DIM, anchor="rm", shadow=False)
            cv.text((1440 + 40, y + h_ - 28), f"{xlim[0]:g}", 11, color=DIM, shadow=False); cv.text((1440 + w_ - 40, y + h_ - 28), f"{xlim[1]:g}", 11, color=DIM, anchor="ra", shadow=False)
            cv.text((1440 + 60, y + 30), "transformer only", 13, color=ORANGE, shadow=False); cv.text((1440 + 60, y + 48), "full DRS-VPT", 13, color=GREEN, shadow=False)
        cv.card(60, 700, 700, 250, r=18, alpha=0.76, opacity=a_)
        cv.text((84, 716), "who crosses the success boundary?", 18, bold=True, alpha=a_); n_ = len(df)
        for j, (lab, n, col) in enumerate([(f"{int(gain.sum())} frames gained (failed before refinement, succeed after)", gain.sum(), (0, 158, 115)), (f"{int(loss.sum())} frames lost (succeeded before, fail after)", loss.sum(), (213, 94, 0)), (f"{int(stay_ok.sum())} stay successful", stay_ok.sum(), (150, 160, 180)), (f"{int(stay_bad.sum())} stay failed (mostly flips / open field / close wall)", stay_bad.sum(), (110, 118, 140))]):
            yy = 756 + j * 42; cv.circle((100, yy + 11), 8, col, -1); cv.text((120, yy), lab, 17, alpha=a_)
        cv.text((84, 928), "net: 48.1 % -> 69.5 % recall; the refinement mostly helps and rarely hurts (9 of 295)", 14, color=DIM, alpha=a_, shadow=False)
        E.chapter_card(cv, t, 34.0, 4.0, 3, "FLOW FIELD", "who benefits from refinement")
        S.footer(cv, "Sphere positions = final logged errors; line growth = display interpolation toward them. Counts from metrics.csv.")
        if t < 35: cv.fade(1 - smooth((t - 34) / 0.8))
        if t > 47: cv.fade(smooth((t - 47) / 1.0))
        return cv.finish()
