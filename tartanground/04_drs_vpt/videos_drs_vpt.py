"""DRS-VPT research videos (bespoke designs, not the generic layout).   python3 videos_drs_vpt.py <demo|gt_comparison|ablation|failure_cases>   -> deliverables/<name>.mp4
demo: one registration problem, step by step (no pose prior -> transformer pose -> 3 alignment levels -> GT reveal), with the confidence heat map.
gt_comparison: all 295 pairs, projection under the GT extrinsic next to the projection under the predicted pose, image-space depth-consistency, where on the path it fails.
ablation: transformer-only vs full DRS-VPT side by side with running CDFs.  failure_cases: the failure regimes, case by case, then the quantified summary."""
import sys, os, pickle, subprocess, time
from pathlib import Path
import numpy as np, pandas as pd, cv2
from scipy.spatial.transform import Rotation as Rot, Slerp
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "common"))
import tg_data as T, tg_geom as G, tg_video as V
from PIL import Image, ImageDraw
HERE = Path(__file__).resolve().parent; DEL = HERE / "deliverables"; df = pd.read_csv(DEL / "metrics.csv"); I = pickle.load(open(ROOT / "runs/drs_vpt/internals.pkl", "rb")); NAME = sys.argv[1] if len(sys.argv) > 1 else "demo"
W, H = 1920, 1080; F, FB = V.F, V.FB; SC = ["#ff9f1c", "#e8c547", "#9bd24a", "#2ca02c"]; SN = ["transformer only", "alignment level 0", "alignment level 1", "alignment level 2 (final)"]
GTC = (255, 255, 255)
def err(Tm, Tg):
    R, t, Rg, tg = Tm[:3, :3], Tm[:3, 3], Tg[:3, :3], Tg[:3, 3]; return float(np.rad2deg(Rot.from_matrix(R @ Rg.T).magnitude())), float(np.linalg.norm(-(R.T @ t) + Rg.T @ tg))
def interp(Ta, Tb, a):
    Ra, Rb = Ta[:3, :3].T, Tb[:3, :3].T; ca, cb = -Ra @ Ta[:3, 3], -Rb @ Tb[:3, 3]; R = Slerp([0, 1], Rot.from_matrix(np.stack([Ra, Rb])))(a).as_matrix(); c = (1 - a) * ca + a * cb
    Tm = np.eye(4); Tm[:3, :3] = R.T; Tm[:3, 3] = -R.T @ c; return Tm
def overlay(it, Tm, color="depth", size=500, r=2, dim=0.55):
    im = cv2.cvtColor((it["img"] * dim).astype(np.uint8), cv2.COLOR_RGB2BGR); Xc = it["X"] @ Tm[:3, :3].T + Tm[:3, 3]; K = it["K"]; ok = Xc[:, 2] > 0.5
    u = K[0, 0] * Xc[ok, 0] / Xc[ok, 2] + K[0, 2]; v = K[1, 1] * Xc[ok, 1] / Xc[ok, 2] + K[1, 2]; h, w = im.shape[:2]; vv = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    val = Xc[ok, 2][vv] if color == "depth" else it["conf"][ok][vv]; lo, hi = (1, 25) if color == "depth" else (float(it["conf"].min()), float(it["conf"].max() + 1e-9))
    cols = (V.turbo(np.clip((val - lo) / (hi - lo), 0, 1))[:, :3] * 255).astype(np.uint8)
    for a_, b_, c in zip(u[vv].astype(int), v[vv].astype(int), cols): cv2.circle(im, (a_, b_), r, (int(c[2]), int(c[1]), int(c[0])), -1)
    return cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
def text(cv, items):
    pil = Image.fromarray(cv[:, :, ::-1]); d = ImageDraw.Draw(pil)
    for (x, y, s, f, col) in items: d.text((x, y), s, font=f, fill=col)
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
def blank(title, sub): cv = np.full((H, W, 3), (14, 12, 10), np.uint8); cv[:70] = (8, 9, 14); return cv, [(20, 8, title, FB[24], (240, 240, 240)), (20, 44, sub, F[13], (160, 165, 175))]
def put(cv, im, x, y): cv[y:y + im.shape[0], x:x + im.shape[1]] = im
def scene3d(S, it, poses, gt=False, az=40.0, ptcol="height"):
    S.clear(); X = it["X"]; z = X[:, 2]; col = V.zcolor(z, np.percentile(z, 2), np.percentile(z, 98)) if ptcol == "height" else V.turbo((it["conf"] - it["conf"].min()) / max(np.ptp(it["conf"]), 1e-9))[:, :3]
    S.points("scan", X, col, 2.2)
    for k, (Tm, c, sc, w) in enumerate(poses): S.frustum(f"p{k}", np.linalg.inv(Tm), sc, c, w)
    if gt: S.frustum("gt", np.linalg.inv(it["Tg"]), 1.7, [1, 1, 1], 5.0)
    return S.render(*V.orbit_cam(np.zeros(3), az, dist=16.0, elev=30.0))
def writer(name):
    tmp = DEL / f"{name}.tmp.mp4"; return tmp, cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
def finish(name, tmp, vw):
    vw.release(); out = DEL / f"{name}.mp4"; subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "slow", str(out)], check=True); tmp.unlink(); print("wrote", out, flush=True)
row = {int(r.frame): r for r in df.itertuples()}; byframe = {it["idx"]: it for it in I}
rgb = lambda c: tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))

# =============================================================== demo
if NAME == "demo":
    sel = []; ok = df[(df["mode"].str.startswith("success")) & (df.rte_final < 0.06)].sort_values("rte_final"); sel += [int(f) for f in ok.frame.iloc[[0, len(ok) // 3, 2 * len(ok) // 3]]]
    sel += [int(df[(df.sky_frac > 0.4) & (df.ground_frac > 0.4) & df.success].sort_values("rte_final").frame.iloc[0])]
    sel += [int(df[df["mode"].str.startswith("rotation flip")].sort_values("rre_final").frame.iloc[-1])]; sel += [int(df[(df.median_scene_depth < 2) & (df.sky_frac < .02)].sort_values("rre_final").frame.iloc[-1])]
    S = V.Scene3D(); tmp, vw = writer("demo"); t0 = time.time()
    for ei, fr in enumerate(sel):
        it = byframe[fr]; r = row[fr]; st = it["stages"]; Tg = it["Tg"]; label = "SUCCESS" if r.success else "FAILURE"
        for f in range(100):
            cv, items = blank("DRS-VPT — registering one image against an unaligned LiDAR scan (no pose prior)", f"episode {ei + 1}/{len(sel)} · TartanGround P0000 frame {fr} · scene: sky {100 * r.sky_frac:.0f}% ground {100 * r.ground_frac:.0f}% · median LiDAR depth {r.median_scene_depth:.1f} m")
            if f < 15: ph, poses, cur = "1. THE PROBLEM: the scan is in an arbitrary frame; where is the camera?", [], None
            elif f < 30: a = (f - 15) / 14; ph = "2. TRANSFORMER: predicts a coarse camera pose in the scan frame"; cur = st[0]; poses = [(cur, np.array(rgb(SC[0])) / 255, 1.5, 4.0)]
            elif f < 75: s = (f - 30) // 15; a = ((f - 30) % 15 + 1) / 15; cur = interp(st[s], st[s + 1], a); ph = f"3. DIRECT ALIGNMENT, {SN[s + 1]}"; poses = [(cur, np.array(rgb(SC[s + 1])) / 255, 1.5, 4.0)]
            else: ph = "4. GROUND TRUTH revealed (white) against the final estimate"; cur = st[3]; poses = [(cur, np.array(rgb(SC[3])) / 255, 1.5, 4.0)]
            gt = f >= 75; img3 = scene3d(S, it, poses, gt=gt, az=40 + 1.2 * f)
            if cur is None: left = [np.full((470, 470, 3), (24, 22, 20), np.uint8)] * 2; left[0] = cv2.resize(cv2.cvtColor((it["img"] * 0.8).astype(np.uint8), cv2.COLOR_RGB2BGR), (470, 470)); e = None
            else: left = [overlay(it, cur, "depth", 470), overlay(it, cur, "conf", 470)]; e = err(cur, Tg)
            put(cv, left[0], 20, 110); put(cv, left[1], 20, 595); put(cv, cv2.resize(img3, (1360, 800)), 540, 150)
            col = rgb(SC[3] if e is None or e[1] < 0.1 else "#d62728")
            items += [(20, 84, "query RGB" if cur is None else "scan projected with the current pose (colour = depth)", F[13], (220, 220, 220)), (20, 573, "per-point confidence of the model (blue low, red high)" if cur is not None else "", F[13], (220, 220, 220)),
                      (545, 84, ph, FB[18], (255, 255, 255)), (545, 960, f"error vs GT: " + ("-" if e is None else f"{e[1]:.3f} m  ·  {e[0]:.2f} deg"), FB[24], col), (1500, 960, f"final: {r.rte_final:.3f} m / {r.rre_final:.2f} deg → {label}", FB[15], (255, 255, 255) if r.success else (255, 90, 90))]
            if f >= 75: items += [(545, 1000, "white frustum = ground truth · coloured frustum = estimate", F[13], (200, 205, 215))]
            vw.write(text(cv, items))
        print(f"episode {ei + 1}/{len(sel)} {time.time() - t0:.0f}s", flush=True)
    finish("demo", tmp, vw)

# =============================================================== gt_comparison
if NAME == "gt_comparison":
    n = len(I); tmp, vw = writer("gt_comparison"); P = G.T_world_body(T.TartanGroundSeq().pose7())[:, :3, 3]; ps = P[df.frame.values]; import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.facecolor": "#0d1017", "figure.facecolor": "#0a0c12", "axes.edgecolor": "#444", "text.color": "#ddd", "axes.labelcolor": "#bbb", "xtick.color": "#aaa", "ytick.color": "#aaa", "font.size": 8, "grid.color": "#2a2e38"})
    fig = plt.figure(figsize=(19.2, 3.5), dpi=100); a1 = fig.add_axes((0.04, 0.2, 0.28, 0.68)); a2 = fig.add_axes((0.37, 0.2, 0.28, 0.68)); a3 = fig.add_axes((0.70, 0.2, 0.28, 0.68))
    for i in range(n):
        it = I[i]; r = df.iloc[i]; eg = it["err"][3]; cv, items = blank("DRS-VPT vs ground truth — projection with the GT extrinsic and with the predicted pose", f"{n} image/scan pairs of P0000 (every 2nd frame) · paper protocol: scan randomly moved ±10 m, any yaw, no pose prior")
        put(cv, overlay(it, it["Tg"], "depth", 560), 20, 100); put(cv, overlay(it, it["stages"][3], "depth", 560), 600, 100)
        ok = bool(r.success); items += [(20, 78, "scan projected with the GROUND-TRUTH extrinsic", F[13], (255, 255, 255)), (600, 78, "scan projected with the PREDICTED pose (full DRS-VPT)", F[13], (255, 255, 255)),
            (20, 668, f"depth-consistency vs rendered depth: {100 * r.depth_inlier_gt:.0f}% of points within 10 cm", F[13], (200, 205, 215)), (600, 668, f"depth-consistency: {100 * r.depth_inlier_final:.0f}% within 10 cm", F[13], (200, 205, 215)),
            (1200, 100, f"frame {int(r.frame)}  (pair {i + 1}/{n})", FB[18], (255, 255, 255)), (1200, 140, f"camera-centre error {r.rte_final:.3f} m   rotation error {r.rre_final:.2f} deg", FB[15], (44, 200, 44) if ok else (255, 90, 90)),
            (1200, 172, "SUCCESS (< 5 deg, < 2 m)" if ok else "FAILURE (paper recall criterion)", FB[15], (44, 200, 44) if ok else (255, 90, 90)), (1200, 204, f"regime: {r['mode']}", F[13], (200, 205, 215))]
        sub = df.iloc[:i + 1]; run = 100 * sub.success.mean(); items += [(1200, 250, f"running recall {run:.1f}%   strict (<1 deg,<5 cm) {100 * sub.precise.mean():.1f}%", F[15], (235, 235, 235)), (1200, 280, f"median error so far {sub.rte_final.median():.2f} m / {sub.rre_final.median():.2f} deg", F[15], (235, 235, 235))]
        for a in (a1, a2, a3): a.clear(); a.grid(alpha=.4, lw=.5)
        x = np.arange(i + 1); a1.semilogy(x, df.rte_final[:i + 1], ".", ms=3, color="#2ca02c"); a1.set_xlim(0, n); a1.set_ylim(0.005, 30); a1.axhline(2, color="#d62728", lw=.6, ls="--"); a1.axhline(.05, color="#888", lw=.6, ls="--"); a1.set_title("camera-centre error (m)", fontsize=9)
        a2.semilogy(x, np.maximum(df.rre_final[:i + 1], 1e-3), ".", ms=3, color="#2ca02c"); a2.set_xlim(0, n); a2.set_ylim(0.01, 200); a2.axhline(5, color="#d62728", lw=.6, ls="--"); a2.axhline(1, color="#888", lw=.6, ls="--"); a2.set_title("rotation error (deg)", fontsize=9)
        a3.scatter(ps[:, 0], ps[:, 1], s=6, c="#333"); a3.scatter(ps[:i + 1, 0], ps[:i + 1, 1], s=12, c=np.where(df.success[:i + 1], "#2ca02c", "#d62728")); a3.scatter(ps[i, 0], ps[i, 1], s=60, facecolors="none", edgecolors="w"); a3.set_aspect("equal"); a3.set_title("where on the path (green success, red failure)", fontsize=9)
        put(cv, V.fig_to_bgr(fig)[:, :], 0, 730); vw.write(text(cv, items))
        if i % 50 == 0: print(f"frame {i}/{n}", flush=True)
    finish("gt_comparison", tmp, vw)

# =============================================================== ablation
if NAME == "ablation":
    n = len(I); tmp, vw = writer("ablation"); import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.facecolor": "#0d1017", "figure.facecolor": "#0a0c12", "axes.edgecolor": "#444", "text.color": "#ddd", "axes.labelcolor": "#bbb", "xtick.color": "#aaa", "ytick.color": "#aaa", "font.size": 8, "grid.color": "#2a2e38"})
    fig = plt.figure(figsize=(19.2, 4.0), dpi=100); c1 = fig.add_axes((0.04, 0.18, 0.28, 0.72)); c2 = fig.add_axes((0.37, 0.18, 0.28, 0.72)); c3 = fig.add_axes((0.70, 0.18, 0.28, 0.72))
    for i in range(n):
        it = I[i]; r = df.iloc[i]; cv, items = blank("Ablation — the iterative alignment refinement of DRS-VPT", "same image, same scan, same transformer: pose from the transformer alone (left) vs after the three direct-alignment levels (right)")
        put(cv, overlay(it, it["stages"][0], "depth", 520), 20, 100); put(cv, overlay(it, it["stages"][3], "depth", 520), 580, 100)
        items += [(20, 78, "TRANSFORMER ONLY", FB[15], rgb(SC[0])), (580, 78, "FULL DRS-VPT (+ 3 alignment levels)", FB[15], rgb(SC[3])), (20, 626, f"{r.rte_transformer:.3f} m · {r.rre_transformer:.2f} deg · depth inliers {100 * r.depth_inlier_transformer:.0f}%", F[15], (235, 235, 235)),
                  (580, 626, f"{r.rte_final:.3f} m · {r.rre_final:.2f} deg · depth inliers {100 * r.depth_inlier_final:.0f}%", F[15], (235, 235, 235)), (1160, 100, f"frame {int(r.frame)} ({i + 1}/{n})", FB[18], (255, 255, 255))]
        sub = df.iloc[:i + 1]; rec_t = 100 * ((sub.rre_transformer < 5) & (sub.rte_transformer < 2)).mean(); rec_f = 100 * sub.success.mean(); st_t = 100 * ((sub.rre_transformer < 1) & (sub.rte_transformer < .05)).mean(); st_f = 100 * sub.precise.mean()
        items += [(1160, 150, "running metrics", FB[15], (255, 255, 255)), (1160, 185, f"recall (<5 deg, <2 m):  {rec_t:5.1f} %  →  {rec_f:5.1f} %", F[15], (235, 235, 235)), (1160, 215, f"strict (<1 deg, <5 cm):  {st_t:5.1f} %  →  {st_f:5.1f} %", F[15], (235, 235, 235)),
                  (1160, 245, f"median error: {sub.rte_transformer.median():.2f} m → {sub.rte_final.median():.2f} m", F[15], (235, 235, 235)), (1160, 275, f"median rotation: {sub.rre_transformer.median():.1f} deg → {sub.rre_final.median():.2f} deg", F[15], (235, 235, 235)),
                  (1160, 320, "refinement improves translation in", F[13], (200, 205, 215)), (1160, 342, f"{100 * (sub.rte_final < sub.rte_transformer).mean():.0f}% of frames and rotation in {100 * (sub.rre_final < sub.rre_transformer).mean():.0f}%", F[13], (200, 205, 215))]
        for a in (c1, c2, c3): a.clear(); a.grid(alpha=.4, lw=.5)
        for col, (k, lab, cc) in zip(("rte", "rre"), [("rte", "camera-centre error (m)", "#d62728"), ("rre", "rotation error (deg)", "#d62728")]):
            a = c1 if col == "rte" else c2
            for kk, c_ in (("transformer", SC[0]), ("final", SC[3])): xs = np.sort(sub[f"{col}_{kk}"].values); a.plot(xs, np.arange(1, len(xs) + 1) / len(xs), drawstyle="steps-post", color=c_, lw=1.8, label={"transformer": "transformer only", "final": "full DRS-VPT"}[kk])
            a.set_xscale("log"); a.set_xlim(0.005 if col == "rte" else 0.01, 30 if col == "rte" else 200); a.set_ylim(0, 1.02); a.set_title("cumulative distribution: " + lab, fontsize=9); a.legend(fontsize=7, loc="lower right", facecolor="#161a22", edgecolor="#333")
            for t_ in ((.05, 2) if col == "rte" else (1, 5)): a.axvline(t_, color="#888", lw=.6, ls="--")
        c3.bar([0, 1, 2, 3], [rec_t, rec_f, st_t, st_f], color=[SC[0], SC[3], SC[0], SC[3]]); c3.set_xticks([0, 1, 2, 3]); c3.set_xticklabels(["recall\ntransformer", "recall\nfull", "strict\ntransformer", "strict\nfull"]); c3.set_ylim(0, 100); c3.set_title("registration recall (%)", fontsize=9)
        put(cv, V.fig_to_bgr(fig), 0, 676); vw.write(text(cv, items))
        if i % 50 == 0: print(f"frame {i}/{n}", flush=True)
    finish("ablation", tmp, vw)

# =============================================================== failure_cases
if NAME == "failure_cases":
    pick = []; d = df[~df.success]
    for sel_, k in ((d[(d.sky_frac > .4) & (d.ground_frac > .4)].sort_values("rte_final", ascending=False), 3), (d[(d.median_scene_depth < 2) & (d.sky_frac < .02)].sort_values("rre_final", ascending=False), 3), (d[d["mode"].str.startswith("rotation flip")].sort_values("rre_final", ascending=False), 3), (d[d["mode"].str.startswith("translation")].sort_values("rte_final", ascending=False), 2), (df[df["mode"].str.startswith("degraded")].sort_values("rte_final", ascending=False), 1)):
        for f in sel_.frame.tolist():
            if int(f) not in pick and sum(1 for _ in pick) < 12: pick.append(int(f))
            if len(pick) >= sum([3, 3, 3, 2, 1][:([3, 3, 3, 2, 1].index(k) + 1)] if False else [0]) + 0 and False: break
    pick = pick[:12]; S = V.Scene3D(); tmp, vw = writer("failure_cases"); t0 = time.time(); fig4 = cv2.imread(str(DEL / "figures/fig4_failure_vs_scene.png"))
    for ci, fr in enumerate(pick):
        it = byframe[fr]; r = row[fr]; st = it["stages"]
        for f in range(60):
            cv, items = blank("Failure cases — where and how DRS-VPT registration fails", f"case {ci + 1}/{len(pick)} · frame {fr} · {r.mode} · sky {100 * r.sky_frac:.0f}%  ground {100 * r.ground_frac:.0f}%  median LiDAR depth {r.median_scene_depth:.1f} m  points in FOV {int(r.n_fov)}")
            put(cv, overlay(it, it["Tg"], "depth", 520), 20, 110); put(cv, overlay(it, st[3], "depth", 520), 560, 110)
            poses = [(st[0], np.array(rgb(SC[0])) / 255, 1.3, 2.5), (st[3], np.array(rgb(SC[3])) / 255, 1.6, 4.5)]; img3 = scene3d(S, it, poses, gt=True, az=40 + 1.5 * f); put(cv, cv2.resize(img3, (800, 520)), 1100, 110)
            items += [(20, 86, "scan with the GROUND-TRUTH extrinsic", F[13], (255, 255, 255)), (560, 86, "scan with the PREDICTED pose", F[13], (255, 255, 255)), (1100, 86, "3D: GT white · transformer orange · final green", F[13], (255, 255, 255)),
                      (20, 650, f"final error: {r.rte_final:.2f} m · {r.rre_final:.1f} deg   (transformer only: {r.rte_transformer:.2f} m · {r.rre_transformer:.1f} deg)", FB[18], (255, 90, 90)),
                      (20, 690, f"stage errors (m / deg):  L0 {r.rte_L0:.2f}/{r.rre_L0:.1f}   L1 {r.rte_L1:.2f}/{r.rre_L1:.1f}   final {r.rte_final:.2f}/{r.rre_final:.1f}", F[15], (220, 220, 220)),
                      (20, 725, f"depth-consistency of the PREDICTED pose: {100 * r.depth_inlier_final:.0f}% of projected points within 10 cm of the rendered depth (GT extrinsic: {100 * r.depth_inlier_gt:.0f}%)", F[15], (220, 220, 220)),
                      (20, 760, f"model confidence (mean per point): {r.mean_conf:.2f}   (success frames median {df[df.success].mean_conf.median():.2f})", F[15], (220, 220, 220))]
            reg = "open field: flat ground + sky, few distinctive structures" if (r.sky_frac > .4 and r.ground_frac > .4) else "close wall: median depth about 1 m, no ground or sky" if (r.median_scene_depth < 2 and r.sky_frac < .02) else "other"
            items += [(20, 805, f"regime: {reg}", FB[15], (255, 200, 80)), (20, 845, "Registration cannot be rescued by refinement when the transformer starts from a wrong basin" if r.rre_transformer > 5 else "The transformer pose was close; refinement drifted away from the GT basin", F[13], (200, 205, 215))]
            vw.write(text(cv, items))
        print(f"case {ci + 1}/{len(pick)} {time.time() - t0:.0f}s", flush=True)
    # closing slide: quantified regimes
    reg = [("open field (sky>40%, ground>40%)", (df.sky_frac > .4) & (df.ground_frac > .4)), ("close wall (depth<2 m, no sky/ground)", (df.median_scene_depth < 2) & (df.sky_frac < .02) & (df.ground_frac < .02)), ("all other scenes", ~(((df.sky_frac > .4) & (df.ground_frac > .4)) | ((df.median_scene_depth < 2) & (df.sky_frac < .02) & (df.ground_frac < .02))))]
    for f in range(80):
        cv, items = blank("Failure cases — summary", f"{len(df)} registrations of P0000 · {int((~df.success).sum())} failures ({100 * (~df.success).mean():.0f}%)")
        put(cv, cv2.resize(fig4, (1200, int(1200 * fig4.shape[0] / fig4.shape[1]))), 20, 100); y = 120
        for nm, m in reg: d_ = df[m]; items += [(1260, y, nm, FB[15], (255, 255, 255)), (1260, y + 26, f"n = {len(d_)} · recall {100 * d_.success.mean():.0f}% · median {d_.rte_final.median():.2f} m / {d_.rre_final.median():.1f} deg", F[15], (220, 220, 220))]; y += 80
        items += [(1260, y + 20, "mean point confidence tracks the error:", FB[15], (255, 200, 80)), (1260, y + 48, f"Spearman rho = {df.mean_conf.corr(df.rte_final, method='spearman'):+.2f} (translation), {df.mean_conf.corr(df.rre_final, method='spearman'):+.2f} (rotation)", F[15], (220, 220, 220))]
        vw.write(text(cv, items))
    finish("failure_cases", tmp, vw)
