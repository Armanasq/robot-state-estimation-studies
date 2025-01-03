"""LAPS research videos, each bespoke to what LAPS contributes (the replay pool and forgetting), rendered from laps_analysis.py's cache. CPU rendering (Open3D EGL offscreen + OpenCV/PIL/matplotlib).
   python3 laps_videos.py <demo|gt_comparison|ablation|failure_cases>  ->  deliverables/<name>.mp4 (1920x1080 H.264 yuv420p, 10 fps)
demo          : the model growing (mesh) next to its memory (replay pool coloured by insertion frame), the SDF cross-sections at the robot, pool composition and the uncertainty score against both thresholds.
gt_comparison : LAPS mesh coloured by distance to the official reference | the official reference coloured by distance to the mesh (grey = not mapped), with the metrics growing underneath.
ablation      : LAPS | random retention | sampling off | threshold 50, same camera, early region (frames 1-100) bright; forgetting, F-score and the pool's share of old data on the right.
failure_cases : (1) the dead uncertainty threshold, (2) sparse rings / unobserved surfaces, (3) thin structures, (4) where reliability retention loses to random retention, (5) early-region points that were forgotten."""
import sys, os, time, subprocess, json
from pathlib import Path
import numpy as np, pandas as pd, cv2
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; sys.path.insert(0, str(ROOT / "common")); sys.path.insert(0, str(HERE))
import laps_analysis as A, tg_video as V
import open3d.visualization.rendering as rr
from PIL import Image, ImageDraw
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
CACHE, DEL, RUNS, KEY = A.CACHE, A.DEL, A.RUNS, A.KEY; W, H = 1920, 1080; F, FB = V.F, V.FB; NAME_ = sys.argv[1] if len(sys.argv) > 1 else "demo"
plt.rcParams.update({"axes.facecolor": "#0d1017", "figure.facecolor": "#0a0c12", "axes.edgecolor": "#444", "text.color": "#ddd", "axes.labelcolor": "#bbb", "xtick.color": "#aaa", "ytick.color": "#aaa", "font.size": 8.5, "grid.color": "#2a2e38", "axes.grid": True, "grid.linewidth": 0.5, "font.family": "DejaVu Sans"})
CR = {"laps": "#5aa9ff", "randret": "#ff6b6b", "sampoff": "#7bd88f", "randboth": "#ffb347", "t50": "#c58bff"}; NM = {"laps": "LAPS (shipped config)", "randret": "random retention", "sampoff": "uncertainty sampling off", "randboth": "random ret. + sampling off", "t50": "LAPS, threshold 50 (sampling active)"}
ERR = matplotlib.colormaps["RdYlGn_r"]
rgb = lambda c: tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)); GREY = (200, 205, 215); WHITE = (240, 240, 240)
sm = A.load_snapshot_metrics().set_index(["run", "frame"]); frames = sorted(f for (r, f) in sm.index if r == "laps" and f != A.FINAL); path = A.load_path(); ref = A.load_ref(); ps = pd.read_csv(CACHE / "pool_stats.csv").set_index(["run", "frame"])
fgc = pd.read_csv(CACHE / "forgetting_curves.csv").set_index(["run", "frame"]) if (CACHE / "forgetting_curves.csv").exists() else pd.DataFrame(columns=["persist10"], index=pd.MultiIndex.from_tuples([], names=["run", "frame"]))
LIM = int(os.environ.get("LIM", 999)); PER = int(os.environ.get("PER", 0)); OUTSUF = os.environ.get("OUTSUF", ""); ctr = np.array([0.0, 11.0, 0.5])

def mk_scene(w, h):
    S = V.Scene3D.__new__(V.Scene3D); S.rd = rr.OffscreenRenderer(w, h); S.rd.scene.set_background([0.035, 0.04, 0.055, 1]); S.rd.scene.set_lighting(rr.Open3DScene.LightingProfile.NO_SHADOWS, np.array([0.4, 0.5, -0.8])); return S
def snap(run, fr): return np.load(CACHE / "snap" / run / f"snap_{fr:04d}.npz")
def dump(run, fr): return np.load(RUNS / KEY[run][1] / "dumps" / f"snap_{fr:04d}.npz")
class Cv:
    """canvas with deferred text (PIL) so numpy blits and text can be mixed"""
    def __init__(self, title, sub, legend=()):
        self.a = np.full((H, W, 3), (14, 12, 10), np.uint8); self.a[:64] = (8, 9, 14); self.t = [(18, 8, title, FB[24], WHITE), (18, 42, sub, F[13], (160, 165, 175))]; x = W - 14
        for name, c in reversed(legend): x -= int(F[15].getlength(name)) + 34; self.rects = getattr(self, "rects", []) + [(x, 22, x + 20, 30, rgb(c))]; self.t.append((x + 26, 16, name, F[15], (225, 225, 225)))
    def put(self, im, x, y, size=None):
        if size is not None and im.shape[:2] != (size[1], size[0]): im = cv2.resize(im, size, interpolation=cv2.INTER_AREA)
        self.a[y:y + im.shape[0], x:x + im.shape[1]] = im
    def txt(self, x, y, s, f=F[15], c=GREY): self.t.append((x, y, s, f, c))
    def out(self):
        pil = Image.fromarray(self.a[:, :, ::-1]); d = ImageDraw.Draw(pil)
        for r in getattr(self, "rects", []): d.rectangle(r[:4], fill=r[4])
        for (x, y, s, f, c) in self.t: d.text((x, y), s, font=f, fill=c)
        return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
def cbar(cv, x, y, w, h, cmap, lo, hi, label, fmt="{:.0f}"):
    g = (V.turbo if cmap == "turbo" else matplotlib.colormaps[cmap])(np.linspace(0, 1, w))[:, :3]; im = np.tile((g[None] * 255).astype(np.uint8)[:, :, ::-1], (h, 1, 1)); cv.put(im, x, y)
    cv.txt(x, y + h + 2, fmt.format(lo), F[13]); cv.txt(x + w - 40, y + h + 2, fmt.format(hi), F[13]); cv.txt(x + w // 2 - int(F[13].getlength(label) / 2), y - 18, label, F[13], GREY)
def writer(name): name += OUTSUF; tmp = DEL / f"{name}.tmp.mp4"; return tmp, cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
def finish(name, tmp, vw, keep=()):
    name += OUTSUF; vw.release(); out = DEL / f"{name}.mp4"; subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "slow", str(out)], check=True); tmp.unlink(); print("wrote", out, flush=True)
def figimg(fig, w, h): fig.set_size_inches(w / 100, h / 100); return V.fig_to_bgr(fig)
from scipy.spatial import cKDTree
_tp = cKDTree(path)
def crop(Vv, Ff, r=13.0):
    """display crop: triangles whose vertices all lie within r m of the trajectory (the reference and all scores cover 12 m; LAPS also maps out to 40 m, mostly ground and far walls)"""
    return Ff[(_tp.query(Vv)[0] < r)[Ff].all(1)]
def cam(az, dist=40.0, elev=40.0): return V.orbit_cam(ctr, az, dist, elev)
def mesh_dim(S, name, Vv, Ff, col): S.mesh(name, Vv, Ff, col)
def sdf_panel(z, V_, F_, vertical, w, h):
    """dark matplotlib panel of the signed-distance slice with zero contour, mesh outline and robot"""
    from matplotlib.colors import TwoSlopeNorm
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100); ax = fig.add_axes((0.06, 0.1, 0.92, 0.84)); sp = float(z["slice_h_spacing"]); c, hd = z["robot_pos"], z["heading"]; nrm = TwoSlopeNorm(0, -0.3, 0.3); ax.grid(False)
    if not vertical:
        o = z["slice_h_origin"]; S = z["slice_h_sdf"]; ext = [o[0], o[0] + (S.shape[0] - 1) * sp, o[1], o[1] + (S.shape[1] - 1) * sp]; ax.imshow(S.T, origin="lower", extent=ext, cmap="RdBu_r", norm=nrm); X, Y = np.meshgrid(o[0] + np.arange(S.shape[0]) * sp, o[1] + np.arange(S.shape[1]) * sp, indexing="ij")
        ax.contour(X, Y, np.nan_to_num(S, nan=1), [0], colors="w", linewidths=0.9); seg = A.plane_section(V_, F_, np.array([0, 0, 1.0]), float(c[2])); [ax.plot(s[:, 0], s[:, 1], color="#3ddc84", lw=0.6) for s in seg[::2]]; ax.plot(*c[:2], "w^", ms=7); ax.set_aspect("equal"); ii, jj = np.where(~np.isnan(S)); ax.set_xlim(o[0] + ii.min() * sp - 1.5, o[0] + ii.max() * sp + 1.5); ax.set_ylim(o[1] + jj.min() * sp - 1.5, o[1] + jj.max() * sp + 1.5); ax.set_title("horizontal SDF slice, sensor height (white: zero set, green: mesh)", fontsize=8.5, color="#ddd")
    else:
        S = z["slice_v_sdf"]; ax.imshow(S.T, origin="lower", extent=[-15, 15, -7.5, 7.5], cmap="RdBu_r", norm=nrm); U, Zz = np.meshgrid(np.arange(S.shape[0]) * sp - 15, np.arange(S.shape[1]) * sp - 7.5, indexing="ij"); ax.contour(U, Zz, np.nan_to_num(S, nan=1), [0], colors="w", linewidths=0.9)
        n = np.array([-hd[1], hd[0], 0.0]); seg = A.plane_section(V_, F_, n, float(n @ c)) - c; uz = np.stack([seg[..., 0] * hd[0] + seg[..., 1] * hd[1], seg[..., 2]], -1); [ax.plot(s[:, 0], s[:, 1], color="#3ddc84", lw=0.6) for s in uz[::2]]; ax.plot(0, 0, "w^", ms=7); ax.set_aspect("equal"); ii = np.where(~np.isnan(S).all(1))[0]; ax.set_xlim(ii.min() * sp - 16.5, ii.max() * sp - 13.5); ax.set_ylim(-2.5, 5.0); ax.set_title("vertical SDF slice along the heading (m)", fontsize=8.5, color="#ddd")
    ax.tick_params(labelsize=7); im = V.fig_to_bgr(fig); plt.close(fig); return im

# =================================================================== demo
def demo():
    sts = (frames + [A.FINAL])[:LIM]; per = PER or 15; n = len(sts) * per; S = mk_scene(780, 586); tmp, vw = writer("demo"); t0 = time.time(); cache = {}
    def state(j):
        if j in cache: return cache[j]
        cache.clear(); fr = sts[j]; z = snap("laps", fr); Vv = z["V"].astype(float); Ff = crop(Vv, z["F"]); dfr = min(fr, 584); d = dump("laps", dfr); P = d["pool_pos"]; keep = np.where(_tp.query(P)[0] < 11.0)[0]; sub = np.random.default_rng(0).choice(keep, min(90_000, len(keep)), replace=False)
        pcol = V.turbo(d["pool_frame"][sub] / 584.0)[:, :3] * 0.85 + 0.05; row = sm.loc[("laps", fr)]; fig = plt.figure(figsize=(6.2, 2.1)); ax = fig.add_axes((0.08, 0.2, 0.9, 0.62)); h_ = d["pool_frame_hist"]; ax.bar(np.arange(len(h_)), h_ / 1e3, width=1.0, color=V.turbo(np.arange(len(h_)) / 584.0)[:, :3])
        ax.set_xlim(0, 589); ax.set_xlabel("frame at which the sample entered the pool"); ax.set_ylabel("samples (10$^3$)"); ax.set_title("replay-pool composition: what is still remembered", fontsize=9); comp = V.fig_to_bgr(fig); plt.close(fig)
        fig = plt.figure(figsize=(6.2, 2.1)); ax = fig.add_axes((0.08, 0.2, 0.9, 0.62)); u = np.log10(d["pool_unc"]); ax.hist(u, bins=80, color="#8aa", alpha=.9); ax.set_yscale("log"); ax.axvspan(2.0, 3.4, color="#d62728", alpha=.12); ax.axvline(np.log10(50), color="#c58bff", lw=1.5); ax.axvline(np.log10(980), color="#ff5555", lw=2)
        ax.text(np.log10(50) - .05, ax.get_ylim()[1] * .3, "T=50\n(our extra run)", color="#c58bff", fontsize=7, ha="right"); ax.text(np.log10(980) - .05, ax.get_ylim()[1] * .3, "shipped\nT=980", color="#ff5555", fontsize=7, ha="right"); ax.set_xlim(-2.2, 3.4); ax.set_xlabel("log10 uncertainty score (max possible = 2.0)"); ax.set_title("sampling-uncertainty score of the pool", fontsize=9); unc = V.fig_to_bgr(fig); plt.close(fig)
        cache[j] = dict(fr=fr, V=Vv, F=Ff, col=np.where((Vv[:, 2] < -0.9)[:, None], np.array([0.2, 0.22, 0.3]), V.zcolor(Vv[:, 2], -0.9, 3.5, 0.8)), P=P[sub], pcol=pcol, h=sdf_panel(d, Vv, Ff, False, 430, 430), v=sdf_panel(d, Vv, Ff, True, 860, 430), comp=comp, unc=unc, row=row, ps=ps.loc[("laps", dfr)], dfr=dfr, d=d); return cache[j]
    for i in range(n):
        j = i // per; s = state(j); fr = s["fr"]; eye, c_ = cam(-60 + 160 * i / n, 52, 46); cv = Cv("LAPS: an incremental neural SDF and the replay pool that remembers it", "TartanGround P0000 · 16-ring LiDAR scans and GT poses PROVIDED · mesh, SDF, pool and uncertainty ESTIMATED by LAPS (pool scores dumped by our wrapper)")
        k = min(fr, 588); S.clear(); S.mesh("m", s["V"], s["F"], s["col"]); S.path("p", path[:k + 1], [1, .3, .3], 5); S.sphere("r", path[k], 0.5, (1, .3, .3)); cv.put(S.render(eye, c_), 0, 64)
        S.clear(); S.points("pool", s["P"], s["pcol"], 1.8); S.path("p", path[:k + 1], [1, 1, 1], 5); S.sphere("r", path[k], 0.5, (1, 1, 1)); cv.put(S.render(eye, c_), 780, 64)
        cv.txt(10, 70, "neural SDF -> mesh (colour = height)", F[15], WHITE); cv.txt(790, 70, "replay pool: 90k of the retained samples, colour = insertion frame", F[15], WHITE); cbar(cv, 1230, 110, 300, 12, "turbo", 0, 584, "insertion frame (blue old, red new)", "{:.0f}")
        cv.put(s["h"], 0, 650); cv.put(s["v"], 440, 650); cv.put(s["comp"], 1300, 650, (620, 215)); cv.put(s["unc"], 1300, 865, (620, 215)); r = s["row"]; p = s["ps"]; x = 1568; y = 80
        cv.txt(x, y, f"frame {min(fr, 588) + 1}/589", FB[18], WHITE); y += 34
        for t_ in (f"t = {min(fr, 588) / 10:.1f} s", f"mesh {int(r.n_tri) // 1000} k triangles", f"area {r.area_m2:.0f} m2", "", "vs official reference:", f"precision@10 {r.precision_10cm:.3f}", f"recall@10    {r.recall_10cm:.3f}", f"F-score@10  {r.fscore_10cm:.3f}", f"F-score@5   {r.fscore_5cm:.3f}", f"accuracy med {100 * r.accuracy_median_m:.1f} cm", "", "replay pool:", f"{int(p.pool_total) / 1e6:.2f} M samples", f"{100 * p.frac_pool_from_first100:.0f}% from frames 1-100", f"mean age {p.mean_age_frames:.0f} frames", "", "uncertainty score:", f"median {p.unc_p50:.2f}  99th {p.unc_p99:.0f}", f"above T=980: {100 * p.frac_unc_above_thresh:.2f}%", f"above 50: {100 * p.frac_unc_above_50:.1f}%"):
            cv.txt(x, y, t_, FB[15] if t_.endswith(":") else F[15], (255, 200, 80) if t_.endswith(":") else GREY); y += 24
        vw.write(cv.out())
        if i % 60 == 0: print(f"demo {i}/{n} {time.time() - t0:.0f}s", flush=True)
    finish("demo", tmp, vw)

# =================================================================== gt_comparison
def gt_comparison():
    sts = (frames + [A.FINAL])[:LIM]; per = PER or 12; n = len(sts) * per; S = mk_scene(950, 560); tmp, vw = writer("gt_comparison"); t0 = time.time(); rsub = np.sort(np.random.default_rng(0).choice(len(ref), 450_000, replace=False)); cache = {}; EM = 0.15
    d_ = sm.loc["laps"]; fig = plt.figure(figsize=(19.2, 4.3), dpi=100); a1 = fig.add_axes((0.04, 0.17, 0.27, 0.7)); a2 = fig.add_axes((0.37, 0.17, 0.27, 0.7))
    def state(j):
        if j in cache: return cache[j]
        cache.clear(); fr = sts[j]; z = snap("laps", fr); dv = z["dv"].astype(float); dr = z["dr"].astype(float)[rsub]; col = ERR(np.clip(dv / EM, 0, 1))[:, :3]; rc = ERR(np.clip(dr / EM, 0, 1))[:, :3]; rc[dr > 1.0] = 0.22
        Vg = z["V"].astype(float); cache[j] = dict(fr=fr, V=Vg, F=crop(Vg, z["F"]), col=col, rc=rc, dvall=dv[_tp.query(Vg)[0] < 12.0], drall=z["dr"].astype(float), row=sm.loc[("laps", fr)]); return cache[j]
    for i in range(n):
        j = i // per; s = state(j); fr = s["fr"]; k = min(fr, 588); eye, c_ = cam(-50 + 130 * i / n, 42, 46); r = s["row"]
        cv = Cv("LAPS against the official reference geometry: where the map is right (left) and what it still misses (right)", "reference = official TartanGround global cloud within 12 m of the trajectory (PROVIDED; the 12 m subset is DERIVED) · mesh ESTIMATED · poses GT, so only the mapping error is measured")
        S.clear(); S.mesh("m", s["V"], s["F"], s["col"]); S.path("p", path[:k + 1], [1, 1, 1], 4); S.sphere("r", path[k], 0.45, (1, 1, 1)); cv.put(S.render(eye, c_), 0, 64)
        S.clear(); S.points("ref", ref[rsub], s["rc"], 1.5); S.path("p", path[:k + 1], [1, 1, 1], 4); S.sphere("r", path[k], 0.45, (1, 1, 1)); cv.put(S.render(eye, c_), 960, 64)
        cv.txt(10, 70, "mesh coloured by ACCURACY: distance of each vertex to the reference", F[15], WHITE); cv.txt(970, 70, "reference coloured by COMPLETENESS: distance to the mesh (grey: > 1 m, not mapped)", F[15], WHITE); cbar(cv, 700, 600, 240, 10, "RdYlGn_r", 0, 15, "distance (cm)", "{:.0f}"); cbar(cv, 1660, 600, 240, 10, "RdYlGn_r", 0, 15, "distance (cm)", "{:.0f}")
        for a in (a1, a2): a.clear()
        dd = d_[d_.index <= fr]; fs = dd.index.values
        for kk, ls in ((5, "--"), (10, "-")): a1.plot(fs, dd[f"precision_{kk}cm"], ls, color="#5aa9ff", lw=1.2); a1.plot(fs, dd[f"recall_{kk}cm"], ls, color="#ffb347", lw=1.2); a1.plot(fs, dd[f"fscore_{kk}cm"], ls, color="w", lw=1.6)
        a1.plot([], [], color="#5aa9ff", label="precision"); a1.plot([], [], color="#ffb347", label="recall"); a1.plot([], [], color="w", label="F-score"); a1.plot([], [], "--", color="#aaa", label="5 cm (dashed)"); a1.plot([], [], color="#aaa", label="10 cm (solid)"); a1.legend(fontsize=7, loc="lower right", facecolor="#161a22", edgecolor="#333", ncol=2); a1.set_xlim(0, 590); a1.set_ylim(0, 1); a1.set_xlabel("frame"); a1.set_title("metrics of the map at each snapshot", fontsize=9)
        for arr, c, lab in ((np.sort(s["dvall"]), "#5aa9ff", "accuracy (vertices within 12 m of the path)"), (np.sort(s["drall"]), "#ffb347", "completeness (reference points)")): a2.plot(arr * 100, np.arange(1, len(arr) + 1) / len(arr), color=c, label=lab, lw=1.5)
        a2.set_xscale("log"); a2.set_xlim(0.5, 300); a2.set_ylim(0, 1); a2.axvline(5, color="#888", ls=":", lw=.7); a2.axvline(10, color="#888", ls=":", lw=.7); a2.set_xlabel("distance (cm)"); a2.set_title("error CDF of the current snapshot (dotted: 5 and 10 cm)", fontsize=9); a2.legend(fontsize=7, loc="lower right", facecolor="#161a22", edgecolor="#333")
        cv.put(figimg(fig, 1920, 430), 0, 650)
        x = 1260; y = 668; cv.txt(x, y, f"frame {min(fr, 588) + 1}/589   ·   {int(r.n_tri) // 1000} k triangles", FB[18], WHITE); y += 36
        for t_ in (f"precision / recall / F @10 cm :  {r.precision_10cm:.3f}  /  {r.recall_10cm:.3f}  /  {r.fscore_10cm:.3f}", f"precision / recall / F @5 cm  :  {r.precision_5cm:.3f}  /  {r.recall_5cm:.3f}  /  {r.fscore_5cm:.3f}", f"accuracy mean / median     :  {100 * r.accuracy_mean_m:.1f} / {100 * r.accuracy_median_m:.1f} cm", f"completeness mean / median :  {100 * r.completeness_mean_m:.0f} / {100 * np.median(s['drall']):.1f} cm", "", "recall counts the WHOLE 12 m region, so it", "is low early on: the sensor has not been there yet.", "Precision is scored only where the reference exists."):
            cv.txt(x, y, t_, F[15], GREY); y += 26
        vw.write(cv.out())
        if i % 60 == 0: print(f"gt {i}/{n} {time.time() - t0:.0f}s", flush=True)
    finish("gt_comparison", tmp, vw)

# =================================================================== ablation
def ablation():
    runs = ["laps", "randret", "sampoff", "t50"]; sts = (frames + [A.FINAL])[:LIM]; per = PER or 12; n = len(sts) * per; S = mk_scene(720, 405); tmp, vw = writer("ablation"); t0 = time.time(); cache = {}; tp = A.cKDTree(path) if hasattr(A, "cKDTree") else None
    from scipy.spatial import cKDTree; tp = cKDTree(path); EM = 0.15
    fig = plt.figure(figsize=(4.8, 8.1), dpi=100); axs = [fig.add_axes((0.15, 0.81, 0.82, 0.15)), fig.add_axes((0.15, 0.57, 0.82, 0.15)), fig.add_axes((0.15, 0.33, 0.82, 0.15)), fig.add_axes((0.15, 0.07, 0.82, 0.16))]; met = pd.read_csv(DEL / "metrics.csv").set_index("run")
    def state(j):
        if j in cache: return cache[j]
        cache.clear(); fr = sts[j]; out = {}
        for k in runs:
            z = snap(k, fr); Vv = z["V"].astype(float); dv = z["dv"].astype(float); early = tp.query(Vv)[1] < 100; col = ERR(np.clip(dv / EM, 0, 1))[:, :3]; col = np.where(early[:, None], col, col * 0.30 + 0.02); out[k] = dict(V=Vv, F=crop(Vv, z["F"]), col=col)
        cache[j] = out; return out
    for i in range(n):
        j = i // per; fr = sts[j]; st = state(j); k_ = min(fr, 588); eye, c_ = cam(-40 + 120 * i / n, 38, 46)
        cv = Cv("Ablation: retention rule and uncertainty sampling", "mesh colour = distance to the official reference (green near, red far, 0-15 cm); BRIGHT = region first visited in frames 1-100 (the part that can be forgotten), dim = later regions · one seed (42), same camera", [(NM[k], CR[k]) for k in runs])
        for q, k in enumerate(runs):
            x0, y0 = (q % 2) * 720, 64 + (q // 2) * 405; S.clear(); S.mesh("m", st[k]["V"], st[k]["F"], st[k]["col"]); S.path("p", path[:k_ + 1], [1, 1, 1], 3); cv.put(S.render(eye, c_), x0, y0); r = sm.loc[(k, fr)]
            pf = fgc.loc[(k, fr)].persist10 if (k, fr) in fgc.index else np.nan; cv.t.append((x0 + 8, y0 + 6, NM[k], FB[15], rgb(CR[k]))); cv.t.append((x0 + 8, y0 + 28, f"F@10 {r.fscore_10cm:.3f} · early-region recall@10 {r.early_recall_10cm:.2f} · persistence {'-' if np.isnan(pf) else f'{100 * pf:.0f}%'}", F[13], WHITE))
            cv.t.append((x0 + 8, y0 + 382, f"frame {k_ + 1} · {int(r.n_tri) // 1000} k tri", F[13], GREY)); cv.a[y0 + 2:y0 + 52, x0 + 2:x0 + 4] = rgb(CR[k])[::-1]
        for a in axs: a.clear()
        for k in runs:
            d = sm.loc[k]; d = d[d.index <= fr]; axs[0].plot(d.index, d.fscore_10cm, color=CR[k], lw=1.5, ls="--" if k == "sampoff" else "-")
            if k in fgc.index.get_level_values(0): g = fgc.loc[k]; g = g[g.index <= fr]; axs[1].plot(g.index, g.persist10, color=CR[k], lw=1.5, ls="--" if k == "sampoff" else "-")
            p = ps.loc[k]; p = p[p.index <= fr]; axs[2].plot(p.index, 100 * p.frac_pool_from_first100, color=CR[k], lw=1.5, ls="--" if k == "sampoff" else "-")
        axs[0].set_title("F-score@10 cm (whole region)", fontsize=9); axs[1].set_title("persistence of the early region (frames 1-100)", fontsize=9); axs[2].set_title("share of the replay pool from frames 1-100 (%)", fontsize=9)
        for a in axs[:3]: a.set_xlim(0, 590); a.set_xlabel("frame", fontsize=8)
        a4 = axs[3]; a4.clear(); grp = [("LAPS", ["laps", "seed_laps_s1", "seed_laps_s2"], "laps"), ("rand.", ["randret"], "randret"), ("off", ["sampoff"], "sampoff"), ("T50", ["t50", "seed_T50_s1", "seed_T50_s2"], "t50")]
        for q, (nm_, ks_, c_) in enumerate(grp):
            vv = met[met.index.isin(ks_)].fscore_10cm; a4.scatter(np.full(len(vv), q), vv, color=CR[c_], s=22, zorder=3); a4.scatter([q], met.loc[ks_[0]].fscore_10cm, color=CR[c_], marker="*", s=70, zorder=4)
            if len(vv) > 1: a4.plot([q, q], [vv.min(), vv.max()], color=CR[c_], lw=1.5)
        a4.set_xticks(range(4)); a4.set_xticklabels([g[0] for g in grp], fontsize=8); a4.set_xlim(-0.5, 3.5); a4.set_title("final F@10 cm: star = seed 42, dots = repeat seeds", fontsize=9)
        axs[0].set_ylim(0.2, 0.85); axs[1].set_ylim(0.3, 1.0); axs[2].set_ylim(20, 105); cv.put(figimg(fig, 480, 810), 1440, 64)
        d0 = sm.loc[("laps", fr)].fscore_10cm - sm.loc[("sampoff", fr)].fscore_10cm; x = 20; y = 884
        cv.txt(x, y, "Reading", FB[18], (255, 200, 80)); y += 30
        cv.txt(x, y, f"LAPS vs sampling off:  meshes byte-identical at all 40 snapshots (cmp) -> with the shipped threshold 980 the uncertainty-sampling branch never fires (score <= 100).", F[15], WHITE); y += 26
        cv.txt(x, y, f"LAPS vs random retention: dF@10 = {sm.loc[('laps', fr)].fscore_10cm - sm.loc[('randret', fr)].fscore_10cm:+.4f}.  Per-voxel top-256 by weight and a random 256 give the same map quality here (seed spread ~0.03 F@10).", F[15], WHITE); y += 26
        cv.txt(x, y, f"Threshold 50 (sampling really active): dF@10 vs LAPS = {sm.loc[('t50', fr)].fscore_10cm - sm.loc[('laps', fr)].fscore_10cm:+.4f} at this frame; across repeat seeds LAPS spans 0.650-0.680 and T50 0.679-0.765: not distinguishable.", F[15], WHITE); y += 26
        cv.txt(x, y, "Provenance: meshes and pool contents ESTIMATED; reference PROVIDED; a single seed per ablation arm, so differences below the seed spread are not findings.", F[13], (160, 165, 175))
        vw.write(cv.out())
        if i % 60 == 0: print(f"abl {i}/{n} {time.time() - t0:.0f}s", flush=True)
    finish("ablation", tmp, vw)

# =================================================================== failure_cases
def failure_cases():
    from scipy.spatial import cKDTree
    S = mk_scene(1180, 640); tmp, vw = writer("failure_cases"); t0 = time.time(); ft = np.load(CACHE / "ref_features.npz"); d_scan = ft["d_scan"].astype(float); obs = ft["obs"]; sub_i = ft["sub"]; lin, pla, ok = ft["linearity"], ft["planarity"], ft["geom_ok"]
    dr = {k: snap(k, A.FINAL)["dr"].astype(float) for k in ("laps", "randret")}; dr0 = snap("laps", A.T0)["dr"].astype(float); good = dr["laps"] < 0.10; rng = np.random.default_rng(0); R = json.load(open(CACHE / "report_numbers.json")); per = 130
    def bars(vals, labels, colors, title, ylab, w=720, h=300, fmt="{:.2f}", ylim=None):
        fig = plt.figure(figsize=(w / 100, h / 100), dpi=100); ax = fig.add_axes((0.1, 0.22, 0.88, 0.62)); ax.bar(range(len(vals)), vals, color=colors); ax.set_xticks(range(len(vals))); ax.set_xticklabels(labels, fontsize=7.5); ax.set_title(title, fontsize=9); ax.set_ylabel(ylab, fontsize=8)
        [ax.text(i, v + 0.015, fmt.format(v), ha="center", fontsize=8, color="#eee") for i, v in enumerate(vals)]; ax.set_ylim(*(ylim or (0, 1.05))); im = V.fig_to_bgr(fig); plt.close(fig); return im
    def section(title, sub, n, scene_fn, right_fn, lines, orbit=(0, 90), dist=40.0, elev=38.0, center=ctr):
        for i in range(n):
            a = i / n; cv = Cv("Failure cases of LAPS on TartanGround P0000", sub); cv.txt(18, 70, title, FB[18], (255, 200, 80)); S.clear(); scene_fn(S, a); eye, c_ = V.orbit_cam(center, orbit[0] + (orbit[1] - orbit[0]) * a, dist, elev); cv.put(S.render(eye, c_), 0, 100)
            r = right_fn(a)
            if r is not None: cv.put(r, 1190, 100)
            y = 760
            for t_, f, c in lines(a): cv.txt(24, y, t_, f, c); y += 28
            vw.write(cv.out())
    # ---------------- 1 dead code: the threshold
    _d = dump("laps", 584); _P = _d["pool_pos"]; _k = np.where(_tp.query(_P)[0] < 11.0)[0]; _c1 = matplotlib.colormaps["inferno"](np.clip((np.log10(_d["pool_unc"][_k]) + 2) / 4.0, 0, 1))[:, :3]
    def s1_scene(S, a): S.points("pool", _P[_k], _c1, 1.6); S.path("p", path, [1, 1, 1], 4)
    ufr = [f for f in frames][::1]; allu = {f: dump("laps", f)["pool_unc"] for f in ufr}; allu50 = {f: dump("t50", f)["pool_unc"] for f in ufr}
    def s1_right(a):
        j = min(int(a * 1.0 * len(ufr)), len(ufr) - 1); f = ufr[j]; fig = plt.figure(figsize=(7.3, 5.4), dpi=100); ax = fig.add_axes((0.1, 0.55, 0.86, 0.38)); ax.hist(np.log10(allu[f]), bins=90, color="#7aa", alpha=.9); ax.set_yscale("log"); ax.axvspan(2.0, 3.4, color="#d62728", alpha=.15); ax.axvline(np.log10(980), color="#ff5555", lw=2.5); ax.axvline(np.log10(50), color="#c58bff", lw=1.5)
        ax.set_xlim(-2.2, 3.4); ax.set_title(f"LAPS pool at frame {f + 1}: every score is below the ceiling 100; shipped threshold 980 is never reached", fontsize=8); ax.set_xlabel("log10 uncertainty score  (red band: unreachable)", fontsize=8)
        ax2 = fig.add_axes((0.1, 0.08, 0.86, 0.32)); fl = [x for x in ufr if x <= f]; ax2.plot(fl, [100 * ps.loc[("laps", x)].frac_unc_above_thresh for x in fl], color="#ff5555", lw=2, label="LAPS, T=980"); ax2.plot(fl, [100 * ps.loc[("t50", x)].frac_unc_above_thresh for x in fl], color="#c58bff", lw=2, label="T=50 run")
        ax2.set_xlim(0, 590); ax2.set_ylim(0, max(1, 100 * ps.loc["t50"].frac_unc_above_thresh.max() * 1.15)); ax2.set_title("% of the pool flagged uncertain", fontsize=8); ax2.set_xlabel("frame", fontsize=8); ax2.legend(fontsize=7, facecolor="#161a22", edgecolor="#333"); im = V.fig_to_bgr(fig); plt.close(fig); return im
    u = R["unc"]
    section("1. Uncertainty-driven sampling is dead code in the shipped configuration", "dump of the replay pool scores by our wrapper (LAPS does not export uncertainty) · 3D: pool at frame 585 coloured by log10 uncertainty (black 0.01 to white-yellow 100, the ceiling)", per, s1_scene, s1_right,
            lambda a: [("repo utils/data_manager.py: thresh = 0.98*1e3; voxel_is_uncertain = (uncertainty > thresh)       score = 1 / (sum_xyz (d sdf/d x)^2 + 1e-2)  <= 100", F[15], WHITE),
                       (f"measured: max score over all dumps = {u['max_score']:.1f}; fraction above 980 = {100 * u['frac_980']:.3f}% -> u_idx is empty -> get_batch falls back to uniform sampling.", F[15], (255, 120, 120)),
                       (f"consequence: switching sampling off gives the SAME map: {u['identical_meshes_laps_vs_sampoff']} snapshot/final meshes are byte-identical (cmp); the F-scores of the two runs differ by ~1e-4 only through the random mesh sampling of the evaluation.", F[15], WHITE),
                       (f"with the threshold at 50 the branch fires for {100 * u['frac_t50_max']:.2f}% of the pool at most (1000 of 16384 batch samples are drawn from flagged voxels).", F[15], (200, 160, 255))])
    # ---------------- 2 sparse rings / unobserved
    scan = np.fromfile(RUNS / "input/scans/000300.bin", "<f4").reshape(-1, 4)[:, :3].astype(float); Pm = np.loadtxt(RUNS / "input/poses.txt").reshape(-1, 3, 4)[300]; scan_w = scan @ Pm[:, :3].T + Pm[:, 3]
    miss = ~good; sl = np.sort(rng.choice(len(ref), 700_000, replace=False)); c2 = np.where(miss[sl, None], np.array([1.0, 0.25, 0.2]), np.array([0.25, 0.4, 0.55])); c2[(miss[sl]) & (d_scan[sl] > 0.10)] = [1.0, 0.85, 0.2]
    def s2_scene(S, a): S.points("ref", ref[sl], c2, 1.4); S.points("scan", scan_w, np.array([1, 1, 1.0]), 3.0); S.path("p", path, [1, 1, 1], 3)
    def s2_right(a):
        fig = plt.figure(figsize=(7.3, 5.4), dpi=100); ax = fig.add_axes((0.1, 0.57, 0.86, 0.34)); h3 = R["h3"]; labs = list(h3["recall_by_input_bin"]); vals = list(h3["recall_by_input_bin"].values()); ax.bar(range(len(vals)), vals, color="#5aa9ff"); ax.set_xticks(range(len(vals))); ax.set_xticklabels(labs, fontsize=7.5); ax.set_xlabel("distance of a reference point to the nearest LiDAR return (cm)", fontsize=8); ax.set_ylabel("mesh recall@10cm", fontsize=8)
        [ax.text(i, v + .02, f"{100 * list(h3['share_by_input_bin'].values())[i]:.0f}% of pts", ha="center", fontsize=7, color="#ddd") for i, v in enumerate(vals)]; ax.set_ylim(0, 1.15); ax.set_title("recall collapses where the input has no return", fontsize=9)
        ax = fig.add_axes((0.1, 0.1, 0.86, 0.3)); r_ = np.linspace(1, 12, 50); ax.plot(r_, r_ * np.radians(2.0) * 100, color="#ffb347", lw=2); ax.axhline(10, color="#aaa", ls=":"); ax.set_xlabel("range (m)", fontsize=8); ax.set_ylabel("ring spacing (cm)", fontsize=8); ax.set_title("16 rings, 2 deg apart: spacing exceeds the 10 cm tolerance beyond 2.9 m", fontsize=9); im = V.fig_to_bgr(fig); plt.close(fig); return im
    h3 = R["h3"]
    section("2. Sparse LiDAR rings and surfaces the sensor never returned from", "white = one raw scan (frame 301) placed with the GT pose: 16 rings · blue = reference recalled · red = reference points the final mesh misses (>10 cm) though a return exists · yellow = missed AND no return within 10 cm", per, s2_scene, s2_right,
            lambda a: [(f"measured elevations in the scans: {h3['n_elevation_rings'][0]} distinct rings (project page says 32-beam: not what the data contain).", F[15], WHITE),
                       (f"input ceiling: only {100 * h3['input_recall10']:.1f}% of the reference lies within 10 cm of any accumulated LiDAR point; the mesh reaches {100 * h3['mesh_recall10']:.1f}% (recall@10 cm).", F[15], WHITE),
                       (f"given a return within 10 cm the mesh recalls {100 * h3['mesh_recall10_given_input10']:.0f}%; without one only {100 * h3['mesh_recall10_given_noinput']:.0f}%.  {100 * (1 - h3['share_missing_with_input']):.0f}% of the missed points have no return near them (yellow).", F[15], (255, 220, 120)),
                       (f"points seen by 0 frames: recall {100 * h3['recall_by_obs']['0']:.0f}% ; by >=50 frames: {100 * h3['recall_by_obs']['>=50']:.0f}%.", F[15], WHITE)], orbit=(-60, 120), dist=44)
    # ---------------- 3 out-of-beam geometry (height) and thin structures (tested: not worse)
    zs = ref[:, 2]; c3 = np.tile(np.array([0.2, 0.42, 0.3]), (len(ref), 1)); c3[~good] = [0.75, 0.3, 0.75]; c3[~good & (zs > 3.5)] = [1.0, 0.6, 0.1]; c3[~good & (zs < -0.5)] = [1.0, 0.15, 0.15]; sl3 = np.sort(rng.choice(len(ref), 800_000, replace=False))
    def s3_scene(S, a): S.points("r", ref[sl3], c3[sl3], 1.3)
    rh = h3["recall_by_height"]
    def s3_right(a): return bars([rh["-1.5..-0.5"], rh["-0.5..0.5"], rh["0.5..1.5"], rh["1.5..2.5"], rh["2.5..3.5"], rh[">3.5"]], ["< -0.5", "-0.5..0.5", "0.5..1.5", "1.5..2.5", "2.5..3.5", "> 3.5"], ["#ff5555", "#5aa9ff", "#5aa9ff", "#5aa9ff", "#5aa9ff", "#ffa030"], "mesh recall@10 cm by height z (m); sensor at z = 0, floor at -1.2", "recall", 720, 340)
    section("3. Surfaces outside the +/-15 degree beam (floor near the robot, ceilings, upper walls) are missed; thin structures are NOT worse", "reference points: dark green = recalled within 10 cm · red = missed below z = -0.5 m (floor) · orange = missed above z = 3.5 m · magenta = other misses", per, s3_scene, s3_right,
            lambda a: [(f"recall@10 cm: z > 3.5 m {100 * rh['>3.5']:.0f}%, z < -0.5 m {100 * rh['-1.5..-0.5']:.0f}%, mid heights {100 * rh['-0.5..0.5']:.0f}-{100 * rh['0.5..1.5']:.0f}%.  The 16 beams span -15..+15 deg around a sensor 1.19 m above the floor, so the floor within 4.4 m and everything steeper than 15 deg is never sampled.", F[15], WHITE),
                       (f"thin / linear structures (local PCA, r = 15 cm; {100 * h3['thin_share']:.1f}% of points, n = {h3['n_thin']}): recall {100 * h3['recall_thin']:.0f}% vs planar {100 * h3['recall_planar']:.0f}% -> the hypothesis 'thin structures fail more' is NOT supported here.", F[15], (255, 220, 120)),
                       ("Caveat: the linearity measure is computed on a 600k subsample of the reference (4.5 cm spacing) and cannot resolve structures thinner than ~10 cm.", F[13], (160, 165, 175))], orbit=(30, 210), dist=40)
    # ---------------- 4 retention: win / loss vs random
    gl, gr = dr["laps"] < .10, dr["randret"] < .10; c4 = np.tile(np.array([0.13, 0.14, 0.17]), (len(ref), 1)); c4[gl & ~gr] = [0.3, 0.7, 1.0]; c4[~gl & gr] = [1.0, 0.3, 0.2]; sl4 = np.sort(rng.choice(len(ref), 700_000, replace=False)); both = gl & gr
    nw, nl = int((gl & ~gr).sum()), int((~gl & gr).sum()); mid = (gl & ~gr) | (~gl & gr)
    def s4_scene(S, a): S.points("b", ref[~mid][::8], c4[~mid][::8], 1.0); S.points("m", ref[mid], c4[mid], 2.4)
    def s4_right(a): return bars([100 * nw / len(ref), 100 * nl / len(ref), 100 * both.mean()], ["LAPS only", "random only", "both correct"], ["#4db3ff", "#ff5544", "#888"], "reference points recalled at 10 cm (% of 2.49 M)", "%", 720, 340, "{:.1f}", (0, 75))
    section("4. Where reliability retention loses to (or merely ties) random retention", "blue = recalled by LAPS but not by random retention · red = recalled by random retention but not by LAPS · dark = same outcome · final meshes, seed 42 each", per, s4_scene, s4_right,
            lambda a: [(f"LAPS-only {100 * nw / len(ref):.1f}% of points, random-only {100 * nl / len(ref):.1f}%; net {100 * (nw - nl) / len(ref):+.2f} points of recall@10 cm (seed range of F@10 across three repeats: 0.030).", F[15], WHITE),
                       ("The retention rule (data_manager.update_pool) keeps, per 0.3 m voxel, the 256 samples with the HIGHEST weight sigma_dist^2 + bias_ang^2 = (range/max_range)^2 + (1-|cos incidence|)^2: far, grazing samples.", F[15], GREY),
                       ("Early-frame samples survive at the same rate in both arms (73%): the per-voxel cap and the 40 m sliding window decide what is lost, not the ranking; the arms differ little and not consistently.", F[15], GREY)], orbit=(-20, 160), dist=40)
    # ---------------- 5 forgotten early points
    early = (np.load(CACHE / "ref_features.npz")["near_idx"].astype(int) < 100); g0 = early & (dr0 < .10); lost = g0 & ~good; kept = g0 & good; c5 = np.tile(np.array([0.09, 0.10, 0.13]), (len(ref), 1)); c5[kept] = [0.2, 0.75, 0.4]; c5[lost] = [1.0, 0.2, 0.2]; nl5 = int(lost.sum()); ng5 = int(g0.sum()); fo = R["forgetting"]
    def s5_scene(S, a): S.points("b", ref[~lost][::4], c5[~lost][::4], 1.2); S.points("m", ref[lost], c5[lost], 3.2); S.path("p", path[:100], [1, 1, 1], 4)
    def s5_right(a):
        cv_ = pd.read_csv(CACHE / "forgetting_curves.csv"); fig = plt.figure(figsize=(7.3, 4.2), dpi=100); ax = fig.add_axes((0.1, 0.17, 0.86, 0.72))
        for k in ("laps", "randret", "t50"): d = cv_[cv_.run == k]; ax.plot(d.frame, d.persist10, color=CR[k], lw=2, label=NM[k])
        ax.set_xlabel("snapshot frame", fontsize=8); ax.set_ylabel("persistence@10 cm", fontsize=8); ax.set_title("early-region points still correct, relative to frame 105", fontsize=9); ax.legend(fontsize=7, facecolor="#161a22", edgecolor="#333"); im = V.fig_to_bgr(fig); plt.close(fig); return im
    section("5. Early-region points that were correct at frame 105 and are wrong at the end", "reference points whose nearest pose is among the first 100 frames · green = still within 10 cm of the final LAPS mesh · red = lost · white line = frames 1-100", per, s5_scene, s5_right,
            lambda a: [(f"{ng5} early points were correct at frame 105; {nl5} ({100 * nl5 / ng5:.1f}%) are not at frame 589 -> forgetting@10 cm = {100 * (1 - fo['laps']['persist10_final']):.1f}% (random retention {100 * (1 - fo['randret']['persist10_final']):.1f}%, T50 {100 * (1 - fo['t50']['persist10_final']):.1f}%).", F[15], WHITE),
                       (f"paired spatial bootstrap, LAPS minus random retention persistence: {100 * fo['diff_laps_minus_randret']['mean']:+.2f} points, 95% CI [{100 * fo['diff_laps_minus_randret']['ci'][0]:+.2f}, {100 * fo['diff_laps_minus_randret']['ci'][1]:+.2f}]  (this CI covers sampling of the region, not run-to-run seed variation).", F[15], GREY),
                       ("Lost points sit on surfaces that later scans re-observe from other angles: the mesh moves, which is net change of the map, not proof of forgetting by the pool.", F[13], (160, 165, 175))], orbit=(0, 180), dist=26, center=np.array([6.0, 4.0, 0.0]))
    finish("failure_cases", tmp, vw)

if __name__ == "__main__": globals()[NAME_]()
