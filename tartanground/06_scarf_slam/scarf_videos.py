"""ScaRF-SLAM research videos (bespoke layouts; 1920x1080, 10 fps, H.264 yuv420p).   python3 scarf_videos.py <demo|gt_comparison|ablation|failure_cases> [--qc i,j,k]
demo           the pipeline as it runs on P0000 in FILE MODE: given poses -> DA3 depth -> frame scale -> submap fusion -> covisibility links (the substitute for loop closure) -> global submap-scale pass
gt_comparison  live evaluation: DA3 depth vs PROVIDED depth per keyframe + reconstruction error heat map vs the OFFICIAL reference (grows with the viewed region)
ablation       scale optimisation (frame+submap / frame only / none) and pose source (GT / noise 0.1 m / noise 0.3 m / KISS-ICP) on identical colour scales
failure_cases  worst depth keyframes, largest reconstruction-error regions, scale-step failures, the KISS-pose collapse
Provenance: depth / poses / reference cloud PROVIDED; 12 m region + class labels DERIVED; predictions ESTIMATED. Loop closure is NOT used (use_slam=false: poses never change); the stage ribbon timing is schematic, geometry and numbers are real.
--qc i,j,k renders only those frames to PNG (verification)."""
import sys, subprocess, time, json
from functools import lru_cache
from pathlib import Path
import numpy as np, pandas as pd, cv2
from PIL import Image, ImageDraw, ImageFont
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import open3d as o3d, open3d.visualization.rendering as rr
from scipy.spatial import cKDTree
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "common")); sys.path.insert(0, str(Path(__file__).resolve().parent))
import tg_data as T, tg_geom as G, tg_video as V
import scarf_analysis as A
DEL, CACHE, E = A.DEL, A.CACHE, A.E; W, H = 1920, 1080; DISP = np.array([1, -1, -1.0]); EMAX = 0.20; seq, Tcam, path = A.seq, A.Tcam, A.path; SCR = Path("/tmp/tg_scratch")
BG = (13, 12, 10); PANEL = (22, 24, 30); TXT = (232, 234, 238); DIM = (150, 156, 168)
LAB = {"gt_main": "frame + submap scale", "gt_no_submap_scale": "frame scale only", "gt_no_scale_opt": "no scale optimisation", "pert_0.1m_1deg": "GT + noise 0.1 m / 1 deg", "pert_0.3m_3deg": "GT + noise 0.3 m / 3 deg", "kiss": "KISS-ICP poses"}
met = pd.read_csv(DEL / "metrics.csv").set_index("run"); kd = pd.read_csv(DEL / "per_keyframe_depth.csv"); smt = pd.read_csv(DEL / "per_submap.csv"); lk = pd.read_csv(DEL / "per_link.csv")

@lru_cache(None)
def font(sz, bold=False): return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf" % ("-Bold" if bold else ""), sz)
class Canvas:
    def __init__(self, title, sub): self.cv = np.full((H, W, 3), BG, np.uint8); self.cv[:64] = (8, 9, 14); self.items = [((18, 8), title, 24, True, (240, 240, 240)), ((18, 42), sub, 13, False, DIM)]; self.rects = []
    def put(self, im, x, y, w=None, h=None):
        if w is not None and im.shape[:2] != (h, w): im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
        hh, ww = im.shape[:2]; self.cv[y:y + hh, x:x + ww] = im[:H - y, :W - x][:hh, :ww]
    def rect(self, x, y, w, h, col): self.cv[y:y + h, x:x + w] = col
    def text(self, x, y, s, sz=15, bold=False, col=TXT): self.items.append(((x, y), s, sz, bold, col))
    def out(self):
        pil = Image.fromarray(self.cv[:, :, ::-1]); d = ImageDraw.Draw(pil)
        for (xy, s, sz, b, c) in self.items: d.text(xy, s, font=font(sz, b), fill=c)
        return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)

class Scene(V.Scene3D):
    def __init__(self, w, h): self.w, self.h = w, h; self.rd = rr.OffscreenRenderer(w, h); self.rd.scene.set_background([0.035, 0.04, 0.055, 1]); self.rd.scene.set_lighting(rr.Open3DScene.LightingProfile.NO_SHADOWS, np.array([0.4, 0.5, -0.8]))
def fig_img(fig): return V.fig_to_bgr(fig)
def dark(fs, w, h, dpi=100):
    plt.rcParams.update({"axes.facecolor": "#0d1017", "figure.facecolor": "#161820", "axes.edgecolor": "#555", "text.color": "#ddd", "axes.labelcolor": "#bbb", "xtick.color": "#aaa", "ytick.color": "#aaa", "font.size": fs, "grid.color": "#2a2e38", "font.family": "DejaVu Sans"})
    return plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi)

# ---------------------------------------------------------------- shared data
def D3(P): return np.asarray(P, np.float64) * DISP
@lru_cache(None)
def poses(run): ts, ids, Tm = A.load_poses(run); return ts, ids, Tm, A.sim3_align(Tm, ids)
@lru_cache(None)
def submaps(run, cap=30000, rad=None):
    d = A.submap_sample(run, cap)
    if rad:                                              # display filter: only points within rad m of the trajectory (statistics are never computed on the filtered set)
        k = cKDTree(path).query(d["after"], workers=8)[0] <= rad; d = {a: (b[k] if isinstance(b, np.ndarray) and len(b) == len(k) else b) for a, b in d.items()}
    d["before"], d["after"] = D3(d["before"]), D3(d["after"]); return d
def hue(j): return np.array(matplotlib.colors.hsv_to_rgb([(j * 0.137) % 1, 0.62, 0.95]))
def err_col(e): return V.color_for(np.nan_to_num(e, nan=EMAX), EMAX)
@lru_cache(None)
def ref_thin():
    r = A.ref_data(); X = r["xyz"].astype(np.float64); k = V.vox(np.c_[X, np.arange(len(X))], 0.06)[:, 3].astype(int) if False else np.unique(np.floor(X / 0.08).astype(np.int64), axis=0, return_index=True)[1]; return k, D3(X[k]), r["rgb"][k] / 255.0
@lru_cache(None)
def first_visible():
    f = CACHE / "ref_first_visible.npy"
    if f.exists(): return np.load(f)
    k, X, _ = ref_thin(); Xw = A.ref_data()["xyz"][k].astype(np.float64); ids = poses("gt_main")[1]; first = np.full(len(Xw), 999, np.int16)
    for i, kf in enumerate(ids): v = A.visible(Xw, [kf]) & (first == 999); first[v] = i
    np.save(f, first); return first
def cam_path(back=11.0, up=7.5, ahead=5.0, alpha=0.12):
    eye, ctr, yaw = [], [], None
    for f in range(seq.n):
        p = Tcam[f][:3, 3] * DISP; fw = Tcam[f][:3, 2] * DISP; y = np.arctan2(fw[1], fw[0]); yaw = y if yaw is None else yaw + alpha * ((y - yaw + np.pi) % (2 * np.pi) - np.pi); d = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        eye.append(p - back * d + [0, 0, up]); ctr.append(p + ahead * d + [0, 0, -0.5])
    return np.array(eye), np.array(ctr)
CAM_EYE, CAM_CTR = cam_path()

def gt504(k): return cv2.resize(seq.depth(k), (504, 504), interpolation=cv2.INTER_NEAREST)
@lru_cache(512)
def depth_tiles(run, i):
    row = kd[kd.run == run].sort_values("t").iloc[i]; k = int(row.frame); z = np.load(E / run / "depth" / f"depth_{row.key}.npz"); p = z["depth"].astype(np.float32) * A.fscale(z); g = gt504(k); valid = (g > .3) & (g < A.SKY)
    rgb = cv2.resize(seq.image(k), (504, 504)); dc = lambda d: cv2.applyColorMap(np.clip(d / 15 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    pc, gc = dc(p), dc(g); pc[~valid] = gc[~valid] = (60, 60, 60); er = np.clip(np.abs(p - g) / np.maximum(g, .3) / 0.5 * 255, 0, 255).astype(np.uint8); ec = cv2.applyColorMap(er, cv2.COLORMAP_MAGMA); ec[~valid] = (60, 60, 60)
    return rgb, pc, gc, ec, row
def pr(txt): print(time.strftime("%H:%M:%S"), txt, flush=True)

class Out:
    def __init__(self, name, n, qc=None): self.name, self.n, self.qc = name, n, qc; self.tmp = DEL / f"{name}.tmp.mp4"; self.vw = None if qc else cv2.VideoWriter(str(self.tmp), cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H)); self.t0 = time.time()
    def add(self, i, fr):
        if self.qc is not None:
            if i in self.qc: cv2.imwrite(str(SCR / f"qc_{self.name}_{i:04d}.png"), fr); pr(f"qc {i}")
        else:
            self.vw.write(fr)
            if i % 25 == 0: pr(f"{self.name} frame {i}/{self.n} {time.time() - self.t0:.0f}s")
    def close(self):
        if self.qc is not None: import os; sys.stdout.flush(); os._exit(0)
        self.vw.release(); out = DEL / f"{self.name}.mp4"; subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(self.tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "10", "-crf", "18", "-preset", "slow", str(out)], check=True); self.tmp.unlink(); pr(f"wrote {out}"); import os; sys.stdout.flush(); os._exit(0)          # Open3D renderers abort when destroyed in arbitrary order; the file is complete

def draw_cloud(S, name, P, C, size=2.0): S.points(name, P, C, size)
def colorbar_strip(cv, x, y, w, h, label):
    g = np.linspace(0, 1, w)[None, :, None]; bar = (np.array(V.turbo(np.broadcast_to(g[:, :, 0], (h, w))))[:, :, :3] * 255).astype(np.uint8)[:, :, ::-1]; cv[y:y + h, x:x + w] = bar
def tile_rows(C, x, y, tiles, labels, size=330, extra=None):
    for t, (im, lb) in enumerate(zip(tiles, labels)): C.rect(x + t * (size + 8), y, size, 22, (10, 11, 16)); C.text(x + t * (size + 8) + 6, y + 3, lb, 13, False, (255, 255, 255)); C.put(im, x + t * (size + 8), y + 22, size, size)

# ---------------------------------------------------------------- demo
def link_info():
    out = []; man = json.load(open(A.RUNS / "opt_graph_f1_s1_p1_b6_s6_o1/manifest.json")); keys = list(np.load(E / "gt_main/submaps.npz")["submap_keys"]); ix = {k: j for j, k in enumerate(keys)}
    for pk, v in man["matches"]["covisible_frame_pairs_by_submap"].items():
        best = None
        for fa, fb in v["frame_pairs"]:
            f = A.RUNS / f"opt_graph_f1_s1_p1_b6_s6_o1/matches/{fa}-{fb}.npz"
            if f.exists():
                z = np.load(f); n = int(z["num_inlier_matches"])
                if best is None or n > best[0]: best = (n, fa, fb, z["matched_points0"], z["matched_points1"], int(z["num_raw_matches"]))
        ja, jb = ix[v["submap_key_a"]], ix[v["submap_key_b"]]; out.append(dict(ja=ja, jb=jb, ready=5 * max(ja, jb) + 5, best=best, nfp=len(v["frame_pairs"])))
    return sorted(out, key=lambda d: (d["ready"], d["jb"]))
def img_of_key(k): return int(round(A.key_t(k) * 10))
def match_panel(L, w=640, h=320):
    n, fa, fb, p0, p1, raw = L["best"]; a = cv2.resize(seq.image(img_of_key(fa)), (h, h)); b = cv2.resize(seq.image(img_of_key(fb)), (h, h)); im = np.hstack([a, b]); s = h / 504
    for u, v in zip(p0[::max(1, len(p0) // 40)], p1[::max(1, len(p1) // 40)]): cv2.line(im, (int(u[0] * s), int(u[1] * s)), (int(v[0] * s) + h, int(v[1] * s)), (80, 255, 120), 1, cv2.LINE_AA)
    return im
def arc(a, b, lift=0.6):
    t = np.linspace(0, 1, 16)[:, None]; dist = np.linalg.norm(a - b); return a * (1 - t) + b * t + np.c_[np.zeros(16), np.zeros(16), 1.5 + np.sin(np.pi * t[:, 0]) * (1.0 + 0.35 * dist)]
STAGES = ["1 poses (given, fixed)", "2 DA3 depth, 6-view batch", "3 frame scale (matches)", "4 fuse into submap", "5 covisibility links", "6 submap-scale pass"]

def make_demo(qc=None):
    S = Scene(1240, 780); sm = submaps("gt_main", 30000, 6.0); keys = sm["keys"]; Pm = np.loadtxt(E / "gt_main/recon/gt/poses_da.txt"); anchors = {j: D3(Pm[np.argmin(np.abs(Pm[:, 0] - A.key_t(k))), 1:4]) for j, k in enumerate(keys)}
    L = link_info(); N_S = seq.n; PER = 3; N_L = len(L) * PER; N_M = 30; N_O = 50; n = N_S + N_L + N_M + N_O; out = Out("demo", n, qc); d = kd[kd.run == "gt_main"].sort_values("t").reset_index(drop=True); m = met.loc["gt_main"]; scl = sm["scales"]; centre = D3(path).mean(0)
    cache = {}
    def led(rev, hl):
        k = (tuple(sorted(rev)), tuple(hl))
        if k in cache: return cache[k]
        fig = dark(8, 960, 170); ax = fig.add_axes((0.07, 0.3, 0.9, 0.55)); x = np.arange(29); v = np.array([scl[j] - 1 if j in rev else 0 for j in x]); ax.bar(x, v, color=["#ffd166" if j in hl else "#4cc9f0" for j in x]); ax.axhline(0, color="#888", lw=.6)
        ax.set_ylim(-0.1, 0.15); ax.set_xlim(-1, 29); ax.set_xticks(range(0, 29, 2)); ax.set_xlabel("submap"); ax.set_ylabel("scale - 1"); ax.set_title(f"submap scales from the global pass: {len(rev)}/29 revealed (min {scl.min():.3f}, max {scl.max():.3f})", fontsize=9, color="#ddd"); r = fig_img(fig); plt.close(fig); cache[k] = r; return r
    def chart(kf):
        k = ("c", kf)
        if k in cache: return cache[k]
        fig = dark(8, 960, 170); ax = fig.add_axes((0.07, 0.3, 0.9, 0.55)); u = d.iloc[:kf + 1]; ax.plot(d.t, d.absrel_raw, color="#444", lw=.8); ax.plot(u.t, u.absrel_raw, color="#999", lw=1, label="raw DA3"); ax.plot(u.t, u.absrel, color="#4cc9f0", lw=1.3, label="x frame scale")
        ax.set_xlim(0, 58.4); ax.set_ylim(0, 0.45); ax.set_xlabel("time (s)"); ax.set_ylabel("AbsRel vs PROVIDED depth"); ax.legend(loc="upper right", frameon=False, fontsize=8); ax.set_title(f"depth error per mapped keyframe: running mean {u.absrel.mean():.3f}", fontsize=9, color="#ddd"); r = fig_img(fig); plt.close(fig); cache[k] = r; return r
    Pl = {}
    def live(kf):
        if kf not in Pl:
            row = d.iloc[kf]; pc = o3d.io.read_point_cloud(str(E / f"gt_main/recon/gt/pts_local_f1_s1_p1_b6_s6_o1/cloud_{row.key}.pcd")); X = np.asarray(pc.points); X = X[np.linalg.norm(X, axis=1) < 8][::4]; Tk = Tcam[int(row.frame)]; Pl[kf] = D3(X @ Tk[:3, :3].T + Tk[:3, 3])
        return Pl[kf]
    for i in range(n):
        if qc is not None and i not in qc: continue
        ph = 0 if i < N_S else (1 if i < N_S + N_L else (2 if i < N_S + N_L + N_M else 3)); C = Canvas("ScaRF-SLAM on TartanGround P0000: given poses, learned depth, enforced scale consistency", "FILE MODE (use_slam = false): tracking is an input, poses never change, there is NO loop closure. DA3-BASE. Geometry and numbers are real; the stage-ribbon timing is schematic.")
        f = i if ph == 0 else seq.n - 1; kf = min(f // 4, 145); done = [j for j in range(29) if kf >= 5 * j + 5]; nsub = len(done) if ph == 0 else 29; S.clear(); li = (i - N_S) // PER if ph == 1 else (len(L) - 1 if ph > 1 else -1); hl = []; rev = set()
        t_m = 0.0 if ph < 2 else (1.0 if ph == 3 else (i - N_S - N_L + 1) / N_M)
        for j in range(nsub):
            mk = sm["idx"] == j; Pj = sm["before"][mk] * (1 - t_m) + sm["after"][mk] * t_m; S.points(f"s{j}", Pj, np.tile(hue(j), (len(Pj), 1)) * (0.5 if (ph == 0 and j == nsub - 1) else 0.85), 2.0)
        for q, l in enumerate(L):
            vis = (ph == 0 and kf >= l["ready"]) or ph > 1 or (ph == 1 and q <= li); on = ph == 1 and q == li
            if vis: S.path(f"l{q}", arc(anchors[l["ja"]], anchors[l["jb"]]), [1.0, 0.82, 0.25] if on else [0.9, 0.35, 0.35], 7.0 if on else 3.0)
            if on: hl = [l["ja"], l["jb"]]
            if ph == 1 and q <= li: rev |= {l["ja"], l["jb"]}
        if ph > 1: rev = set(range(29))
        if ph == 0: S.points("live", live(kf), [1, 1, 1], 3.0); S.frustum("cam", _disp_pose(Tcam[f]), 0.8, [1, 0.85, 0.2], 4.0); S.points("trail", D3(path[:f + 1:3]), [0.95, 0.95, 0.95], 3.0); eye, ctr = CAM_EYE[f], CAM_CTR[f]
        else: S.points("trail", D3(path[::3]), [0.95, 0.95, 0.95], 3.0); eye, ctr = V.orbit_cam(centre, -62.0 + (360.0 * 0.9 * (i - n + N_O) / N_O if ph == 3 else (20.0 * (i - N_S) / N_L if ph == 1 else 0.0)), 24.0, 50.0)
        for j in range(nsub if ph else 0): S.sphere(f"a{j}", anchors[j], 0.25, tuple(hue(j)))
        C.put(S.render(eye, ctr), 0, 124); C.rect(0, 880, 1240, 24, (8, 9, 14))
        for q, nm in enumerate(STAGES):
            on = (ph == 0 and (q == 0 or (q == 1 and f % 4 < 2) or (q == 2 and f % 4 == 2) or (q == 3 and f % 4 == 3) or (q == 4 and any(0 <= kf - l["ready"] < 2 for l in L)))) or (ph == 1 and q == 4) or (ph >= 2 and q == 5); x = 18 + q * 308
            C.rect(x, 70, 298, 44, (60, 140, 90) if on else (36, 38, 46)); C.text(x + 10, 83, nm, 14, on, (255, 255, 255) if on else (170, 175, 185))
        C.rect(1240, 124, 680, 780, PANEL)
        if ph == 0:
            rgb, pc, gc, ec, row = depth_tiles("gt_main", kf); tl = [rgb, pc, gc, ec]; lb = ["RGB (input)", f"DA3 x frame scale {row.frame_scale:.3f}", "PROVIDED GT depth (grey = sky)", "|err|/GT, magma 0-0.5"]
            for t_, (im, l_) in enumerate(zip(tl, lb)): x = 1250 + (t_ % 2) * 334; y = 130 + (t_ // 2) * 372; C.rect(x, y, 326, 22, (10, 11, 16)); C.text(x + 6, y + 3, l_, 13, False, (255, 255, 255)); C.put(im, x, y + 22, 326, 326)
            C.text(1252, 868, f"keyframe {kf + 1}/146  frame {int(row.frame)}  t = {row.t:.1f} s   submaps completed {len(done)}/29\nAbsRel {row.absrel:.3f}   RMSE {row.rmse:.2f} m   delta<1.25 {row.delta125:.3f}   sky masked {100 * row.sky_frac:.0f}%", 13, False, (200, 205, 215))
        elif ph == 1:
            l = L[li]; C.text(1252, 130, f"covisibility link {li + 1}/{len(L)}: submaps {l['ja']} - {l['jb']}  ({l['nfp']} frame pair(s))", 15, True); C.put(match_panel(l), 1250, 160, 660, 330); n_in, raw = l["best"][0], l["best"][5]
            C.text(1252, 500, f"best pair: {n_in} RANSAC inliers of {raw} raw SuperPoint+LightGlue matches (green lines)", 14); C.text(1252, 530, f"scale found: submap {l['ja']} = {scl[l['ja']]:.3f}    submap {l['jb']} = {scl[l['jb']]:.3f}", 14)
            C.text(1252, 580, "A link joins two submaps seen from nearby poses\n(<= 3 m, <= 30 deg) at different times. The global pass\nsolves one scale per submap so that linked submaps agree.\nNo pose is changed: loop closure on poses does not exist\nin file mode; this graph is what remains of it.", 14, False, DIM)
        else:
            sb, sa = np.nanmedian(sm["eb"]), np.nanmedian(sm["ea"]); C.text(1252, 134, "global submap-scale pass", 18, True); C.text(1252, 176, f"median distance to the official reference (<= 12 m):\n  before the pass {sb * 100:.2f} cm      after {sa * 100:.2f} cm", 15); C.text(1252, 246, f"scales found: {m.submap_scale_min:.3f} .. {m.submap_scale_max:.3f}  (std {m.submap_scale_std:.3f})", 15)
            C.text(1252, 290, f"F1@5 cm, viewed region:   with pass {m.f1_5cm_viewed:.3f}\n   frame scale only {met.loc['gt_no_submap_scale', 'f1_5cm_viewed']:.3f}    no scale opt. {met.loc['gt_no_scale_opt', 'f1_5cm_viewed']:.3f}\nOn GT poses the scale steps do not help (H1 refuted).", 15, False, (255, 214, 120))
            C.text(1252, 400, "colour = submap id; points move about their anchor camera.\nFinal map: 20.3 M points, 146 keyframes, 29 submaps\n(display: every 8th point, thinned, within 6 m of the path).", 13, False, DIM)
        C.put(chart(kf if ph == 0 else 145), 0, 910); C.put(led(rev, hl), 960, 910)
        C.text(14, 884, "z-up display. white = keyframe being fused; hue = submap; red arcs = covisibility links (gold = active)", 13, False, (200, 205, 215)); out.add(i, C.out())
    out.close()
def _disp_pose(Tc): T4 = np.eye(4); T4[:3, :3] = np.diag(DISP) @ Tc[:3, :3]; T4[:3, 3] = Tc[:3, 3] * DISP; return T4

# ---------------------------------------------------------------- gt_comparison
@lru_cache(None)
def ref_tree(): return cKDTree(A.ref_data()["xyz"])
@lru_cache(None)
def kf_cloud(run, i):
    """keyframe cloud (camera-frame PCD -> GT world), points within 12 m of the camera, with distance to the OFFICIAL reference"""
    row = kd[kd.run == run].sort_values("t").iloc[i]; pc = o3d.io.read_point_cloud(str(E / f"{run}/recon/gt/pts_local_f1_s1_p1_b6_s6_o1/cloud_{row.key}.pcd")); X = np.asarray(pc.points); X = X[np.linalg.norm(X, axis=1) < 12.0]; al = poses(run)[3]
    Tk = poses(run)[2][i]; Xw = A.apply(X @ Tk[:3, :3].T + Tk[:3, 3], al); e = ref_tree().query(Xw, workers=-1)[0]; return Xw[::2], e[::2], float(np.median(e)), float((e < 0.05).mean()), len(e)
def pane_ref(S, kf, name="ref"):
    k, X, rgb = ref_thin(); first = first_visible(); seen = first <= kf; col = np.where(seen[:, None], rgb, rgb * 0.15 + np.array([0.0, 0.0, 0.05])); S.points(name, X, col, 2.0)

def make_gt_comparison(qc=None):
    S1, S2 = Scene(960, 560), Scene(960, 560); sm = submaps("gt_main", 22000, 8.0); d = kd[kd.run == "gt_main"].sort_values("t").reset_index(drop=True); m = met.loc["gt_main"]; PER = 3; N_S = 146 * PER; N_F = 60; n = N_S + N_F; out = Out("gt_comparison", n, qc); first = first_visible(); ecum = {}
    pt = np.zeros(147); tot = 0; good = 0
    for j in range(29):
        e = sm["ea"][sm["idx"] == j]; e = e[~np.isnan(e)]; tot += len(e); good += (e < 0.05).sum(); ecum[j] = good / tot
    centre = D3(path).mean(0); full_ref = A.ref_data(); sr = np.flatnonzero(np.random.default_rng(0).random(len(full_ref["xyz"])) < 0.25); ssub = np.random.default_rng(1).choice(len(sm["after"]), min(400000, len(sm["after"])), replace=False)
    for i in range(n):
        if qc is not None and i not in qc: continue
        C = Canvas("ScaRF-SLAM vs ground truth: depth per keyframe and map against the official reference", "depth: DA3-BASE (ESTIMATED) vs PROVIDED planar depth, sky > 100 m masked.   map: ESTIMATED cloud vs PROVIDED global cloud, observable region = <= 12 m of the trajectory (DERIVED subset)")
        if i < N_S:
            f = min(int(i * 4 / PER), seq.n - 1); kf = min(f // 4, 145); rgb, pc, gc, ec, row = depth_tiles("gt_main", kf); tile_rows(C, 14, 70, [rgb, pc, gc, ec], ["RGB (input)", f"DA3 x frame scale ({row.frame_scale:.3f})", "PROVIDED GT depth", "relative error (magma 0-0.5)"])
            Xl, el, med, p5, nl = kf_cloud("gt_main", kf); done = [j for j in range(29) if kf >= 5 * j + 5]; S1.clear(); S2.clear(); pane_ref(S1, kf); mk = np.isin(sm["idx"], done)
            S2.points("map", sm["after"][mk], err_col(sm["ea"][mk]), 2.0); S2.points("live", D3(Xl), err_col(el), 3.0); S1.points("trail", D3(path[:f + 1:3]), [1, 1, 1], 3.0); S2.points("trail", D3(path[:f + 1:3]), [1, 1, 1], 3.0)
            S1.frustum("cam", _disp_pose(Tcam[f]), 0.8, [1, 0.85, 0.2], 4.0); S2.frustum("cam", _disp_pose(Tcam[f]), 0.8, [1, 0.85, 0.2], 4.0); eye, ctr = CAM_EYE[f], CAM_CTR[f]; vf = float((first <= kf).mean())
            C.rect(1372, 70, 548, 352, PANEL); C.text(1386, 80, "this keyframe", 15, True); C.text(1386, 108, f"AbsRel {row.absrel:.3f}", 26, True, (120, 220, 255)); C.text(1386, 146, f"RMSE {row.rmse:.2f} m     delta<1.25  {row.delta125:.3f}", 15); C.text(1386, 172, f"frame {int(row.frame)} (kf {kf + 1}/146)   t = {row.t:.1f} s   sky {100 * row.sky_frac:.0f}%", 13, False, DIM)
            C.text(1386, 206, "its 3D cloud vs reference (<= 12 m from camera)", 15, True); C.text(1386, 232, f"median error {med * 100:.1f} cm   precision@5 cm {p5:.3f}", 15); C.text(1386, 258, f"{nl:,} points (every 2nd drawn)", 13, False, DIM)
            C.text(1386, 292, "map so far", 15, True); C.text(1386, 318, f"{len(done)}/29 submaps fused; precision@5 cm of fused points {ecum[done[-1]] if done else float('nan'):.3f}", 15); C.text(1386, 344, f"reference viewed so far: {100 * vf:.0f}% of the region  (final {100 * m.viewed_frac:.0f}%)", 15)
            C.text(1386, 380, f"run mean: AbsRel {d.absrel[:kf + 1].mean():.3f}   (all 146: {d.absrel.mean():.3f})", 14, False, (255, 214, 120))
            C.put(S1.render(eye, ctr), 0, 432); C.put(S2.render(eye, ctr), 960, 432)
            C.rect(0, 432, 960, 24, (10, 11, 16)); C.text(8, 436, "PROVIDED reference (RGB). dark = not yet viewed by a mapped keyframe", 13, False, (255, 255, 255)); C.rect(960, 432, 960, 24, (10, 11, 16)); C.text(968, 436, "ScaRF map coloured by distance to the reference; white-ish ring = this keyframe", 13, False, (255, 255, 255))
            C.rect(0, 992, W, 88, (14, 16, 22)); colorbar_strip(C.cv, 30, 1014, 420, 18, ""); C.text(30, 1040, "0 cm", 13, False, DIM); C.text(372, 1040, ">= 20 cm", 13, False, DIM); C.text(470, 1010, "colour = distance of a map point to the nearest official reference point (turbo, clipped 0-0.20 m)", 14); C.text(470, 1036, "display: submap points within 8 m of the path, 22k per submap; statistics use all points (<= 12 m).  Dark reference = not yet viewed.", 13, False, DIM)
        else:
            kk = i - N_S; az = -62 + 330 * kk / N_F; S1.clear(); S2.clear(); sref = np.flatnonzero(np.random.default_rng(0).random(len(ref_thin()[1])) < 1.0); eye, ctr = V.orbit_cam(centre, az, 26.0, 36.0)
            k, Xr, rgbr = ref_thin(); S1.points("r", Xr, rgbr, 2.0); S2.points("m", sm["after"][ssub], sm["rgb"][ssub], 2.0); S3 = S2
            C.put(S1.render(eye, ctr), 0, 70, 640, 560) if False else None; im1 = S1.render(eye, ctr); im2 = S2.render(eye, ctr); S2.clear(); S2.points("e", sm["after"][ssub], err_col(sm["ea"][ssub]), 2.0); im3 = S2.render(eye, ctr)
            for t_, (im, lb) in enumerate(zip([im1, im2, im3], ["PROVIDED reference (RGB)", "ScaRF reconstruction (DA3 input RGB)", "reconstruction error vs reference, turbo 0-0.20 m"])): x = t_ * 640; C.put(im[:, 160:800], x, 96); C.rect(x, 70, 640, 26, (10, 11, 16)); C.text(x + 8, 74, lb, 14, False, (255, 255, 255))
            C.rect(0, 660, W, 420, PANEL); colorbar_strip(C.cv, 1300, 690, 300, 14, ""); C.text(1300, 710, "0", 13, False, DIM); C.text(1560, 710, "0.20 m", 13, False, DIM)
            rows = [("result vs the official reference (observable region <= 12 m; GT poses)", ""), ("precision@3 / 5 / 10 cm", f"{m.precision_3cm:.3f} / {m.precision_5cm:.3f} / {m.precision_10cm:.3f}"), ("recall@3 / 5 / 10 cm, viewed region", f"{m.recall_3cm_viewed:.3f} / {m.recall_5cm_viewed:.3f} / {m.recall_10cm_viewed:.3f}"), ("recall@3 / 5 / 10 cm, whole region", f"{m.recall_3cm:.3f} / {m.recall_5cm:.3f} / {m.recall_10cm:.3f}"),
                    ("F1@3 / 5 / 10 cm, viewed", f"{m.f1_3cm_viewed:.3f} / {m.f1_5cm_viewed:.3f} / {m.f1_10cm_viewed:.3f}"), ("F1@3 / 5 / 10 cm, whole", f"{m.f1_3cm:.3f} / {m.f1_5cm:.3f} / {m.f1_10cm:.3f}"), ("accuracy mean / median", f"{m.accuracy_mean_m * 100:.1f} / {m.accuracy_median_m * 100:.1f} cm"), ("Chamfer-L1 whole / viewed", f"{m.chamfer_l1_m:.3f} / {m.chamfer_l1_m_viewed:.3f} m"),
                    ("depth AbsRel / RMSE / delta<1.25 (146 kf)", f"{m.depth_absrel_mean:.3f} / {m.depth_rmse_mean_m:.2f} m / {m.depth_delta125_mean:.3f}"), ("GT-depth oracle: precision@3 / F1@5 viewed", f"{met.loc['oracle_gt_depth', 'precision_3cm']:.3f} / {met.loc['oracle_gt_depth', 'f1_5cm_viewed']:.3f}")]
            C.text(30, 676, rows[0][0], 20, True)
            for q, (a_, b_) in enumerate(rows[1:]): C.text(30, 716 + q * 36, a_, 16, False, DIM); C.text(560, 716 + q * 36, b_, 17, True)
            C.text(1300, 760, "Reading", 18, True); C.text(1300, 792, f"{100 * m.precision_5cm:.0f}% of map points are within 5 cm of the\nreference and {100 * m.precision_10cm:.0f}% within 10 cm.\nOf the reference that was in view, {100 * m.recall_5cm_viewed:.0f}% is\nrecovered at 5 cm; over the whole region only\n{100 * m.recall_5cm:.0f}%, because {100 * (1 - m.viewed_frac):.0f}% of the reference\nwas never in view of a mapped keyframe.", 15, False, (210, 214, 222))
        out.add(i, C.out())
    out.close()

KEEP = []          # Open3D renderers must outlive their act (destroying one aborts the process)
# ---------------------------------------------------------------- ablation
def make_ablation(qc=None):
    CAP = 12000; PER = 6; NG = 29 * PER; NO = 36; NC = 14; acts = [
        (["gt_main", "gt_no_submap_scale", "gt_no_scale_opt"], "ACT 1  Does the scale optimisation help?  (GT poses in all three runs)", "H1: F1@5 cm (viewed) with frame+submap scale exceeds both ablations by >= 0.01 (single run per row, no seed variance measured).  REFUTED if not.",
         lambda M_: f"F1@5 viewed {M_.f1_5cm_viewed:.3f}   P@3 {M_.precision_3cm:.3f}   median acc {M_.accuracy_median_m * 100:.1f} cm", lambda M_: f"submap scale std {M_.submap_scale_std:.3f}   depth AbsRel {M_.depth_absrel_mean:.3f}   time {M_.run_time_s:.0f} s", "VERDICT H1: refuted. Both ablations score higher on F1@5 (viewed): "),
        (["gt_main", "pert_0.1m_1deg", "pert_0.3m_3deg", "kiss"], "ACT 2  Pose source: separating mapping error from tracking error  (same ScaRF, same DA3, same scale steps)", "H2: F1@5 (viewed) falls monotonically with pose error.  H3: the pose source adds more error than the mapper's own floor (median accuracy increment > floor).",
         lambda M_: f"pose ATE {M_.ate_sim3_m:.2f} m   F1@5 viewed {M_.f1_5cm_viewed:.3f}   P@5 {M_.precision_5cm:.3f}", lambda M_: f"median acc {M_.accuracy_median_m * 100:.1f} cm   Chamfer viewed {M_.chamfer_l1_m_viewed:.3f} m   submap-scale std {M_.submap_scale_std:.3f}", "VERDICT: H2 supported (monotone in ATE); H3 supported for 0.3 m and KISS, not for 0.1 m.")]
    n = 2 * (NC + NG + NO); out = Out("ablation", n, qc); base = 0; centre = D3(path).mean(0)
    for ai, (runs, title, hyp, l1, l2, verdict) in enumerate(acts):
        LB = dict(LAB, gt_main="frame + submap scale" if ai == 0 else "GT poses (PROVIDED)"); k = len(runs); pw = (W - 28 - (k - 1) * 8) // k; Ss = [Scene(pw, 480) for _ in runs]; KEEP.append(Ss); sms = [submaps(r, CAP) for r in runs]; cum = []
        for sm_ in sms:
            g, t_ = 0, 0; c = []
            for j in range(29): e = sm_["ea"][sm_["idx"] == j]; e = e[~np.isnan(e)]; t_ += len(e); g += (e < 0.05).sum(); c.append(g / t_)
            cum.append(np.array(c))
        cols = {"gt_main": "#4cc9f0", "gt_no_submap_scale": "#ffd166", "gt_no_scale_opt": "#6bd49a", "pert_0.1m_1deg": "#b48ef0", "pert_0.3m_3deg": "#f08ec0", "kiss": "#ff6b6b"}; cc = {}
        for q in range(NC + NG + NO):
            i = base + q
            if qc is not None and i not in qc: continue
            C = Canvas("ScaRF-SLAM ablations on P0000: identical colour scale (distance to the official reference, turbo 0-0.20 m)", title); nsub = 0 if q < NC else min(29, (q - NC) // PER + 1); fin = q >= NC + NG; ff = min(seq.n - 1, int((q - NC) * seq.n / NG)) if not fin else seq.n - 1
            if q < NC:
                C.text(40, 130, hyp, 17, False, (255, 214, 120)); C.text(40, 190, "Runs compared:", 18, True)
                for z_, r in enumerate(runs): C.text(60, 232 + z_ * 70, f"{LB[r]}", 20, True, tuple(int(cols[r][a:a + 2], 16) for a in (1, 3, 5))); C.text(60, 262 + z_ * 70, acts[ai][3](met.loc[r]) + "   |   " + acts[ai][4](met.loc[r]), 15, False, DIM)
                C.text(40, 232 + k * 70 + 20, "Pose sources: GT = PROVIDED; GT+noise = synthetic i.i.d. per frame (seed 0); KISS-ICP = ESTIMATED (LiDAR odometry, ATE 2.1 m, path x1.29).\nIn every run the map is scored after the Sim(3) alignment of the pose-source world to GT.", 14, False, DIM)
                colorbar_strip(C.cv, 40, 640, 420, 16, ""); C.text(40, 664, "0 cm", 13, False, DIM); C.text(420, 664, ">= 20 cm", 13, False, DIM)
                C.text(40, 700, "What the next panels show: the same trajectory, one 3D map per run, each point coloured by its distance to the PROVIDED reference (observable region),\nthe maps grow submap by submap (29 submaps, time order); the last seconds orbit the finished maps. Below: precision@5 cm of the growing map, and final F1.", 15, False, (210, 214, 222))
                C.text(40, 770, "Primary metric: F1@5 cm over the viewed region (reference points visible in a mapped keyframe).  Refutation criteria are fixed before the verdict is shown.", 15, False, (210, 214, 222))
                out.add(i, C.out()); continue
            for z_, r in enumerate(runs):
                S = Ss[z_]; S.clear(); sm_ = sms[z_]; mk = sm_["idx"] < max(nsub, 1) if not fin else np.ones(len(sm_["idx"]), bool)
                S.points("m", sm_["after"][mk], err_col(sm_["ea"][mk]), 2.0)
                if not fin: S.points("trail", D3(path[:ff + 1:3]), [1, 1, 1], 3.0); S.frustum("cam", _disp_pose(Tcam[ff]), 0.8, [1, .85, .2], 4.0); eye, ctr = CAM_EYE[ff], CAM_CTR[ff]
                else: S.points("trail", D3(path[::3]), [1, 1, 1], 3.0); eye, ctr = V.orbit_cam(centre, -62 + 300 * (q - NC - NG) / NO, 26.0, 36.0)
                x = 14 + z_ * (pw + 8); C.put(S.render(eye, ctr), x, 90); C.rect(x, 64, pw, 26, (10, 11, 16)); C.text(x + 8, 68, LB[r], 15, True, tuple(int(cols[r][a:a + 2], 16) for a in (1, 3, 5)))
                C.text(x + 4, 574, l1(met.loc[r]), 13 if k == 4 else 14); C.text(x + 4, 600, l2(met.loc[r]), 12 if k == 4 else 13, False, DIM)
            kk = (nsub, fin)
            if kk not in cc:
                fig = dark(9, 1000, 400); ax = fig.add_axes((0.07, 0.17, 0.9, 0.72)); [ax.plot(np.arange(1, nsub + 1), cum[z_][:nsub], color=cols[r], lw=2, label=LB[r]) for z_, r in enumerate(runs) if nsub]
                ax.set_xlim(1, 29); ax.set_ylim(0, 1); ax.set_xlabel("submaps fused (time order)"); ax.set_ylabel("precision@5 cm of fused map"); ax.legend(frameon=False, fontsize=9, loc="upper right"); ax.set_title("accuracy of the growing map (distance to official reference)", fontsize=10); cc[kk] = fig_img(fig); plt.close(fig)
                fig = dark(9, 880, 400); ax = fig.add_axes((0.09, 0.17, 0.88, 0.72)); xs = np.arange(3); w_ = 0.8 / k
                for z_, r in enumerate(runs): v = [met.loc[r, f"f1_{t}cm_viewed"] for t in (3, 5, 10)]; ax.bar(xs + (z_ - (k - 1) / 2) * w_, v, w_, color=cols[r], label=LB[r]); [ax.text(xx + (z_ - (k - 1) / 2) * w_, y_ + .01, f"{y_:.2f}", ha="center", fontsize=7) for xx, y_ in zip(xs, v)]
                ax.set_xticks(xs); ax.set_xticklabels(["F1@3 cm", "F1@5 cm", "F1@10 cm"]); ax.set_ylim(0, 1); ax.set_title("final F1, viewed region", fontsize=10); cc[("b",)] = fig_img(fig); plt.close(fig)
            C.rect(0, 640, W, 440, PANEL); C.put(cc[kk], 10, 650); C.put(cc[("b",)], 1030, 650, 880, 400)
            if fin: C.text(30, 1054, verdict + (f"{met.loc['gt_main', 'f1_5cm_viewed']:.3f} (both on) vs {met.loc['gt_no_submap_scale', 'f1_5cm_viewed']:.3f} (frame only) vs {met.loc['gt_no_scale_opt', 'f1_5cm_viewed']:.3f} (none)." if ai == 0 else ""), 15, True, (255, 214, 120))
            else: C.text(30, 1054, f"submap {nsub}/29  t = {ff / 10:.1f} s", 15, False, DIM)
            out.add(i, C.out())
        base += NC + NG + NO
    out.close()

# ---------------------------------------------------------------- failure cases
def range_split(run, i):
    row = kd[kd.run == run].sort_values("t").iloc[i]; z = np.load(E / run / "depth" / f"depth_{row.key}.npz"); p = z["depth"].astype(np.float32) * A.fscale(z); g = gt504(int(row.frame)); valid = (g > .3) & (g < A.SKY); out = []
    for lo, hi in ((0.3, 4), (4, 12), (12, 100)):
        mk = valid & (g >= lo) & (g < hi); out.append((lo, hi, float(mk.mean()), float(np.mean(np.abs(p[mk] - g[mk]) / g[mk])) if mk.any() else float("nan"), float(np.mean((p[mk] - g[mk]) / g[mk])) if mk.any() else float("nan")))
    return out
def make_failure_cases(qc=None):
    d = kd[kd.run == "gt_main"].sort_values("t").reset_index(drop=True); worst = d.absrel.sort_values(ascending=False).index[:4].tolist(); PER_W = 40; N1 = PER_W * 4; N2 = 70; N3 = 60; N4 = 130; n = N1 + N2 + N3 + N4; out = Out("failure_cases", n, qc); m = met.loc["gt_main"]; mk_ = met.loc["kiss"]
    cache = {}; centre = D3(path).mean(0)
    # scene 2/3/4 data
    ref = A.ref_data(); r0 = np.load(CACHE / "recon_gt_main.npz"); X0, e0 = r0["xyz"].astype(np.float64), r0["err"].astype(np.float32); gx, gy = np.floor(X0[:, 0] / 2).astype(int), np.floor(X0[:, 1] / 2).astype(int)
    g = pd.DataFrame(dict(gx=gx, gy=gy, e=e0)).groupby(["gx", "gy"]).e.agg(["median", "count"]).reset_index(); g = g[g["count"] > 1500].sort_values("median", ascending=False).head(5)
    cls = pd.read_csv(DEL / "error_by_class.csv").sort_values("accuracy_median_m", ascending=False).head(9)
    smg = submaps("gt_main", 40000); dsm = smt[smt.run == "gt_main"].copy(); dsm["dm"] = (dsm.med_err_after - dsm.med_err_before) * 100; wj = int(dsm.sort_values("dm", ascending=False).iloc[0].submap); wrow = dsm[dsm.submap == wj].iloc[0]
    S = Scene(1240, 640); S2 = Scene(620, 520); S3 = Scene(620, 520); selA = np.random.default_rng(0).choice(len(X0), 900000, replace=False); sk = submaps("kiss", 16000); sg = submaps("gt_main", 16000); _, ids_k, Tk, alk = poses("kiss")
    perr = np.linalg.norm(A.apply(Tk[:, :3, 3], alk) - path[ids_k], axis=1)
    for i in range(n):
        if qc is not None and i not in qc: continue
        C = Canvas("ScaRF-SLAM failure cases on P0000", "what goes wrong, with the numbers: depth outliers, error concentrated by region / class, scale-step failures, tracking collapse (KISS-ICP poses)")
        if i < N1:
            w = i // PER_W; kf = worst[w]; rgb, pc, gc, ec, row = depth_tiles("gt_main", kf); tile_rows(C, 14, 76, [rgb, pc, gc, ec], ["RGB (input)", f"DA3 x frame scale {row.frame_scale:.3f}", "PROVIDED GT depth (grey = sky/far)", "relative error (magma 0-0.5)"], 450)
            C.text(14, 570, f"1  Worst depth keyframes: #{w + 1} of 4   frame {int(row.frame)} (t = {row.t:.1f} s)   AbsRel {row.absrel:.3f}  RMSE {row.rmse:.2f} m  delta<1.25 {row.delta125:.3f}   (mean over 146 keyframes: AbsRel {d.absrel.mean():.3f})", 17, True, (255, 214, 120))
            if ("rs", kf) not in cache: cache[("rs", kf)] = range_split("gt_main", kf)
            rs = cache[("rs", kf)]; y = 620
            for lo, hi, fr, ar, bias in rs: C.text(40, y, f"GT depth {lo:g}-{hi:g} m: {100 * fr:4.0f}% of pixels, AbsRel {ar:.3f}, signed bias {bias * 100:+.0f}% ({'over' if bias > 0 else 'under'}-estimates)" if fr > 0 else f"GT depth {lo:g}-{hi:g} m: none", 17); y += 36
            C.text(40, y + 10, f"scale applied {row.frame_scale:.3f} vs oracle (median GT/pred) {row.scale_oracle:.3f};  median-aligned AbsRel {row.absrel_medaligned:.3f}  (scale-free structure error)", 16, False, DIM)
            C.text(40, y + 46, f"sky / far-field pixels masked: {100 * row.sky_frac:.0f}%.  Raw DA3 AbsRel {row.absrel_raw:.3f}.", 16, False, DIM)
            note = {100: "Cause (by inspection of the images): a glazed window. The GT depth sees through the glass into the room (several metres); DA3 predicts the pane as one flat surface.", 80: "Cause (by inspection): a glazed window, as in #1; the interior seen through the glass is in the GT depth, DA3 predicts the pane.",
                    68: "Cause (by inspection): a glazed window at the image edge, same mechanism; the rest of the frame (wall) is accurate.", 96: "No glass here: a close wall and door (< 2 m). The error is spread over the whole frame, i.e. a near-field scale / structure error."}.get(int(row.frame), "")
            C.text(40, 890, note, 15, False, (255, 214, 120))
            if "hist" not in cache:
                fig = dark(9, 860, 400); ax = fig.add_axes((0.09, 0.18, 0.88, 0.72)); ax.hist(d.absrel, bins=40, color="#4cc9f0"); cache["hist"] = (fig, ax)
            fig, ax = cache["hist"]; [l.remove() for l in list(ax.lines)]; ax.axvline(row.absrel, color="#ff6b6b", lw=2); ax.set_xlabel("AbsRel per keyframe (146)"); ax.set_ylabel("keyframes"); ax.set_title(f"this keyframe vs the distribution (median {d.absrel.median():.3f})", fontsize=10); C.put(fig_img(fig), 1010, 610, 880, 440)
        elif i < N1 + N2:
            q = i - N1; S.clear(); S.points("e", D3(X0[selA]), err_col(e0[selA]), 2.0)
            for z_, (_, rr) in enumerate(g.iterrows()):
                x0, y0 = rr.gx * 2, rr.gy * 2; zc = path[:, 2].mean(); S.lines(f"c{z_}", D3(np.array([[x0, y0, zc - 3], [x0 + 2, y0, zc - 3], [x0 + 2, y0 + 2, zc - 3], [x0, y0 + 2, zc - 3]])), D3(np.array([[x0, y0, zc + 4], [x0 + 2, y0, zc + 4], [x0 + 2, y0 + 2, zc + 4], [x0, y0 + 2, zc + 4]])), [1, 1, 1], 4.0)
            S.points("trail", D3(path[::3]), [1, 1, 1], 3.0); eye, ctr = V.orbit_cam(centre, -62 + 300 * q / N2, 25.0, 40.0); C.put(S.render(eye, ctr), 0, 70, 1240, 640); C.text(14, 76, "2  Where the map is wrong: distance to the official reference (turbo 0-0.20 m); white boxes = 2 m cells with the largest median error", 15, True, (255, 255, 255))
            C.rect(1250, 70, 670, 640, PANEL); C.text(1262, 80, "worst 2 m cells (median error)", 16, True)
            for z_, (_, rr) in enumerate(g.iterrows()): C.text(1262, 112 + z_ * 28, f"#{z_ + 1}  x {rr.gx * 2:.0f}..{rr.gx * 2 + 2:.0f}  y {rr.gy * 2:.0f}..{rr.gy * 2 + 2:.0f}   {rr['median'] * 100:.1f} cm   ({int(rr['count']):,} pts)", 14)
            C.text(1262, 275, "accuracy by semantic class (DERIVED label transfer)", 16, True)
            for z_, (_, rr) in enumerate(cls.iterrows()): C.text(1262, 306 + z_ * 28, f"{rr['name']:<10s} median {rr.accuracy_median_m * 100:5.1f} cm   P@5 {rr.precision_5cm:.2f}   ({int(rr.n_recon_sample / 1000)}k sample pts)", 14)
            C.text(1262, 575, f"whole map: median {m.accuracy_median_m * 100:.1f} cm, mean {m.accuracy_mean_m * 100:.1f} cm; error is heavy-tailed.", 14, False, DIM); C.text(1262, 600, f"P@3/5/10 cm = {m.precision_3cm:.2f}/{m.precision_5cm:.2f}/{m.precision_10cm:.2f}", 14, False, DIM)
            if "bars" not in cache:
                fig = dark(9, 1920, 360); ax = fig.add_axes((0.04, 0.2, 0.2, 0.7)); e = np.sort(e0); ax.plot(e[::200], np.arange(0, len(e), 200) / len(e), color="#4cc9f0"); ax.set_xlim(0, .5); ax.set_xlabel("distance (m)"); ax.set_ylabel("CDF"); ax.set_title("accuracy CDF", fontsize=9)
                ax2 = fig.add_axes((0.31, 0.2, 0.66, 0.7)); dd = d.sort_values("absrel", ascending=False); ax2.bar(np.arange(len(dd)), dd.absrel.values, color="#ff6b6b", width=1.0); ax2.set_title("depth AbsRel of all 146 keyframes, worst first", fontsize=9); ax2.set_xlabel("keyframe rank"); cache["bars"] = fig_img(fig); plt.close(fig)
            C.put(cache["bars"], 0, 720)
        elif i < N1 + N2 + N3:
            q = i - N1 - N2; S2.clear(); S3.clear(); sel = np.isin(smg["idx"], [wj - 1, wj, wj + 1]); mkb = smg["idx"] == wj; tt = min(1.0, q / (N3 * 0.6)); Pj = smg["before"][mkb] * (1 - tt) + smg["after"][mkb] * tt; anc = D3(path[min(seq.n - 1, int(round(A.key_t(wrow.key) * 10)))])
            S2.points("b", smg["before"][sel], err_col(smg["eb"][sel]), 2.0); S3.points("a", smg["after"][sel], err_col(smg["ea"][sel]), 2.0)
            for SS in (S2, S3): SS.points("anc", anc[None], [1, 1, 1], 14.0)
            eye, ctr = V.orbit_cam(anc, -40 + 60 * q / N3, 12.0, 28.0); C.put(S2.render(eye, ctr), 10, 110); C.put(S3.render(eye, ctr), 640, 110)
            C.rect(10, 84, 620, 26, (10, 11, 16)); C.text(16, 88, f"BEFORE submap scale: median {wrow.med_err_before * 100:.2f} cm", 14, False, (255, 255, 255)); C.rect(640, 84, 620, 26, (10, 11, 16)); C.text(646, 88, f"AFTER (scale {wrow.scale_applied:.3f} about the anchor): median {wrow.med_err_after * 100:.2f} cm", 14, False, (255, 255, 255))
            C.text(14, 74 - 0, f"3  Scale-step failure: submap {wj} (and its neighbours), error worsens by {wrow.dm:+.2f} cm; oracle scale for it is {wrow.scale_oracle:.2f}", 15, True, (255, 214, 120)); C.rect(1270, 70, 650, 640, PANEL)
            C.text(1282, 82, "submap scale step, all 29 submaps", 16, True); C.text(1282, 114, f"worse after the step: {int((dsm.dm > 0).sum())}/29    better: {int((dsm.dm < 0).sum())}/29", 15); C.text(1282, 142, f"median change {dsm.dm.median():+.2f} cm; worst {dsm.dm.max():+.2f} cm (submap {wj})", 15)
            rho = pd.Series(dsm.scale_applied.values).corr(pd.Series(dsm.scale_oracle.values), method="spearman"); C.text(1282, 180, f"applied vs oracle scale: Spearman {rho:.2f}", 15); C.text(1282, 208, f"this submap: applied {wrow.scale_applied:.3f}, oracle {wrow.scale_oracle:.3f}, scale 1.0 gives {wrow.med_err_at1_sub * 100:.2f} cm (subsample)", 14, False, DIM)
            C.text(1282, 260, "The step moves a submap about its anchor camera, using only\nimage matches to neighbours. On GT poses DA3 already carries\nmetric scale from the extrinsics, so the matches mostly add\nnoise to the scale (my inference): F1@5 cm (viewed)\n   with step " + f"{m.f1_5cm_viewed:.3f}   without {met.loc['gt_no_submap_scale', 'f1_5cm_viewed']:.3f}", 15, False, (210, 214, 222))
            fig = dark(9, 640, 330); ax = fig.add_axes((0.12, 0.2, 0.83, 0.7)); ax.scatter(dsm.scale_applied, dsm.dm, c=np.where(dsm.dm > 0, "#ff6b6b", "#6bd49a"), s=26); ax.axhline(0, color="#888", lw=.6); ax.axvline(1, color="#555", lw=.6); ax.scatter([wrow.scale_applied], [wrow.dm], s=120, facecolors="none", edgecolors="white"); ax.set_xlabel("scale applied"); ax.set_ylabel("median error change (cm)"); ax.set_title("each dot = one submap", fontsize=9); C.put(fig_img(fig), 1270, 380); plt.close(fig)
            C.text(14, 650, "colour = distance to the official reference, turbo 0-0.20 m (same scale as everywhere). White dot = anchor camera.", 13, False, DIM)
            if "sc" not in cache:
                fig = dark(9, 1920, 330); ax = fig.add_axes((0.04, 0.2, 0.93, 0.7)); x = dsm.submap.values; ax.bar(x - .2, dsm.scale_applied - 1, .4, color="#4cc9f0", label="applied"); ax.bar(x + .2, dsm.scale_oracle - 1, .4, color="#ffd166", label="oracle (best vs reference)"); ax.axhline(0, color="#888", lw=.6); ax.legend(frameon=False, ncol=2); ax.set_xlabel("submap"); ax.set_ylabel("scale - 1"); cache["sc"] = fig_img(fig); plt.close(fig)
            C.put(cache["sc"], 0, 750)
        else:
            q = i - N1 - N2 - N3; frac = min(1.0, q / (N4 * 0.75)); nsub = max(1, int(frac * 29)); S2.clear(); S3.clear(); mkk = sk["idx"] < nsub; mkg = sg["idx"] < nsub
            S2.points("k", sk["after"][mkk], err_col(sk["ea"][mkk]), 2.0); S3.points("g", sg["after"][mkg], err_col(sg["ea"][mkg]), 2.0); ff = min(seq.n - 1, int(frac * seq.n)); eye, ctr = V.orbit_cam(centre, -80 + 60 * q / N4, 24.0, 34.0)
            for SS in (S2, S3): SS.points("trail", D3(path[:ff + 1:3]), [1, 1, 1], 3.0); SS.frustum("cam", _disp_pose(Tcam[ff]), 0.9, [1, .85, .2], 4.0)
            C.put(S2.render(eye, ctr), 10, 100); C.put(S3.render(eye, ctr), 640, 100); C.rect(10, 74, 620, 26, (10, 11, 16)); C.text(16, 78, f"KISS-ICP poses: P@5 cm {mk_.precision_5cm:.3f}, median {mk_.accuracy_median_m * 100:.1f} cm", 14, False, (255, 255, 255)); C.rect(640, 74, 620, 26, (10, 11, 16)); C.text(646, 78, f"GT poses: P@5 cm {m.precision_5cm:.3f}, median {m.accuracy_median_m * 100:.1f} cm", 14, False, (255, 255, 255))
            C.rect(1270, 70, 650, 650, PANEL); C.text(1282, 82, "4  The KISS pose collapse", 18, True, (255, 214, 120)); C.text(1282, 116, f"pose input ATE (Sim(3)): {mk_.ate_sim3_m:.2f} m,   path length x{mk_.path_ratio:.2f},   scale {mk_.sim3_scale:.2f}", 15); C.text(1282, 144, f"median rotation error {mk_.rot_err_median_deg:.1f} deg", 15)
            C.text(1282, 184, f"F1@5 cm (viewed): {mk_.f1_5cm_viewed:.3f} vs {m.f1_5cm_viewed:.3f} with GT poses\nF1@10 cm (viewed): {mk_.f1_10cm_viewed:.3f} vs {m.f1_10cm_viewed:.3f}\nrecall@5 cm viewed: {mk_.recall_5cm_viewed:.3f} vs {m.recall_5cm_viewed:.3f}\nmedian accuracy: {mk_.accuracy_median_m * 100:.1f} vs {m.accuracy_median_m * 100:.1f} cm", 15)
            C.text(1282, 300, "Same DA3 depth, same scale steps: only the poses differ.\nThe walls are smeared across the map (left pane), and the\nsubmap scale step has to absorb pose error as depth scale:\n" + f"std of submap scales {mk_.submap_scale_std:.3f} (GT poses {m.submap_scale_std:.3f}).", 14, False, (210, 214, 222))
            if "kp" not in cache:
                fig = dark(9, 1920, 330); ax = fig.add_axes((0.04, 0.2, 0.93, 0.7)); ax.plot(seq.t[ids_k], perr, color="#ff6b6b", lw=2, label="KISS-ICP pose input"); ax.set_xlabel("time (s)"); ax.set_ylabel("position error vs GT (m)\nafter Sim(3) alignment"); ax.legend(frameon=False); cache["kp"] = fig
            fig = cache["kp"]; [l.remove() for l in list(fig.axes[0].lines[1:])]; fig.axes[0].axvline(ff / 10, color="white", lw=1); C.put(fig_img(fig), 0, 750)
            C.text(14, 650, "scene: same camera, same colour scale (turbo 0-0.20 m).", 13, False, DIM)
        out.add(i, C.out())
    out.close()

if __name__ == "__main__":
    name = sys.argv[1]; qc = None
    if "--qc" in sys.argv: qc = set(int(x) for x in sys.argv[sys.argv.index("--qc") + 1].split(","))
    globals()[f"make_{name}"](qc); import os; sys.stdout.flush(); os._exit(0)          # several Open3D renderers abort at interpreter exit; the mp4 is already written
