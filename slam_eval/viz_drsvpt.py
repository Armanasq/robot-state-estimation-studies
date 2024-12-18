"""DRS-VPT (ori-drs/drs-vpt) internals video + stage statistics on a KITTI raw drive.
Run with .venv_drsvpt/bin/python.
usage: viz_drsvpt.py <drive_dir> <calib_dir> <out_dir> <name> [--stride N] [--fps F] [--limit N]
For every frame (image_02 + its own Velodyne sweep) the sweep is moved by the paper's random rigid transform
(+-10 m ground plane, any yaw, seed = frame index), the model localizes the image in it with NO pose prior, and we keep
the model's internals: transformer-only pose, the 3 coarse-to-fine alignment poses, per-point learned confidence and the
model's own predicted camera-frame 3D position of every map point. Ground truth = factory calibration.
Outputs: <out_dir>/video_DRS-VPT_<name>.mp4, drsvpt_stages_<name>.json, three keyframe PNGs.
"""
import argparse, glob, json, subprocess, time
from pathlib import Path
import numpy as np, cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation
from drs_vpt.hub import load_model
from drs_vpt.inference import encode_map, localize, read_image, resize_to_model, _pose

ap = argparse.ArgumentParser()
for x in ("drive", "calib", "out", "name"): ap.add_argument(x)
ap.add_argument("--stride", type=int, default=1); ap.add_argument("--fps", type=float, default=10); ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args(); drive, calib, out = Path(a.drive), Path(a.calib), Path(a.out); out.mkdir(parents=True, exist_ok=True)

# ---------------- calibration (same derivation as run_drsvpt.py / drs-vpt export_demo_sample.py) ----------------
def cf(p):
    d = {}
    for l in open(p):
        k, _, v = l.partition(":")
        try: d[k] = np.array([float(x) for x in v.split()])
        except ValueError: pass
    return d
c2c, v2c = cf(calib / "calib_cam_to_cam.txt"), cf(calib / "calib_velo_to_cam.txt")
P2 = c2c["P_rect_02"].reshape(3, 4); K0 = P2[:, :3]
T_c0_v = np.eye(4); T_c0_v[:3, :3], T_c0_v[:3, 3] = v2c["R"].reshape(3, 3), v2c["T"]
Rr = np.eye(4); Rr[:3, :3] = c2c["R_rect_00"].reshape(3, 3)
T_c2_c0 = np.eye(4); T_c2_c0[:3, 3] = np.linalg.solve(K0, P2[:, 3])
T_c_v = T_c2_c0 @ Rr @ T_c0_v

def err(T, Tg):
    R, t, Rg, tg = T[:3, :3], T[:3, 3], Tg[:3, :3], Tg[:3, 3]
    return float(np.rad2deg(Rotation.from_matrix(R @ Rg.T).magnitude())), float(np.linalg.norm(-(R.T @ t) + Rg.T @ tg))

def perturb(idx):
    r = np.random.default_rng(idx); T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("z", r.uniform(-np.pi, np.pi)).as_matrix(); T[:2, 3] = r.uniform(-10, 10, 2); return T

# ---------------- pass 1: run the model, keep the internals ----------------
ids = sorted(int(Path(f).stem) for f in glob.glob(str(drive / "velodyne_points/data/*.bin")))[::a.stride]
if a.limit: ids = ids[:a.limit]
model = load_model(device="cuda"); R = []
STAGES = ["transformer only", "align level 0", "align level 1", "align level 2 (final)"]
for n, idx in enumerate(ids):
    img = read_image(drive / "image_02/data" / f"{idx:010d}.png")
    pts = np.fromfile(drive / "velodyne_points/data" / f"{idx:010d}.bin", np.float32).reshape(-1, 4)[:, :3].astype(np.float64)
    Tp = perturb(idx); cl = pts @ Tp[:3, :3].T + Tp[:3, 3]; cen = cl.mean(0); cl = cl - cen
    Ts = np.eye(4); Ts[:3, 3] = -cen; Tg = T_c_v @ np.linalg.inv(Ts @ Tp)  # input-cloud frame -> cam2
    t0 = time.perf_counter(); enc = encode_map(model, cl.astype(np.float32), 0.02); t1 = time.perf_counter()
    o = localize(model, img, enc, K0); t2 = time.perf_counter(); c = o["raw"]["cloud"]
    st = [o["T_w2c_coarse"]] + [_pose(c["cloud_quats_opt"][0][l], c["cloud_trans_opt"][0][l]) for l in range(3)]
    X = c["resampled_cloud_coords"][0].float().cpu().numpy(); P3 = c["cloud_pts3d"][0].float().cpu().numpy()
    conf = c["cloud_conf"].reshape(-1).float().cpu().numpy()
    res3d = np.linalg.norm(X @ Tg[:3, :3].T + Tg[:3, 3] - P3, axis=1)  # model's predicted cam-frame point vs GT-transformed point
    R.append(dict(idx=idx, img=resize_to_model(img)[0], K=o["K"].copy(), Tg=Tg, st=st, X=X, conf=conf, res3d=res3d, npts=len(pts),
                  e=[err(s, Tg) for s in st], ms_enc=1e3 * (t1 - t0), ms_loc=1e3 * (t2 - t1), cen_rel=[(Tg[:3, :3] @ (-(s[:3, :3].T @ s[:3, 3])) + Tg[:3, 3]) for s in st]))
    if n % 10 == 0: print(f"[{n + 1}/{len(ids)}] idx {idx}: " + " -> ".join(f"{e[1]:.3f} m/{e[0]:.2f} deg" for e in R[-1]["e"]), flush=True)
print("pass 1 done; sanity: median |predicted cam-frame pt - GT-transformed pt| =", round(float(np.median(np.concatenate([r["res3d"] for r in R]))), 3), "m")

E = np.array([[x for x in r["e"]] for r in R])  # (frames, 4 stages, [rre, rte])
stage_stats = [dict(stage=STAGES[s], rte_median=float(np.median(E[:, s, 1])), rte_mean=float(E[:, s, 1].mean()), rre_median=float(np.median(E[:, s, 0])), rre_mean=float(E[:, s, 0].mean())) for s in range(4)]
json.dump(dict(name=a.name, drive=str(drive), n=len(R), stage_stats=stage_stats, frames=[dict(idx=r["idx"], rre=[e[0] for e in r["e"]], rte=[e[1] for e in r["e"]], ms_enc=r["ms_enc"], ms_loc=r["ms_loc"],
          npts=r["npts"], conf_median=float(np.median(r["conf"])), res3d_median=float(np.median(r["res3d"]))) for r in R]), open(out / f"drsvpt_stages_{a.name}.json", "w"), indent=1)
print(json.dumps(stage_stats, indent=1))

# ---------------- pass 2: render ----------------
BG, FG, MUT = (14, 11, 11), (249, 241, 230), (160, 150, 140)  # BGR of #0b0e0e / #e6f1f9 etc.
W, H = 1920, 1080; PW, PH = 640, 207; BAR = 22; SC = PW / 518.0
COLS = ["#8b949e", "#58a6ff", "#3fb950", "#f0883e"]

def project(T, X, K):
    Xc = X @ T[:3, :3].T + T[:3, 3]; z = Xc[:, 2]; z_ = np.where(z > 1e-3, z, 1e-3)
    return np.stack([K[0, 0] * Xc[:, 0] / z_ + K[0, 2], K[1, 1] * Xc[:, 1] / z_ + K[1, 2]], 1), z

def cmap(v, lo, hi, cm=cv2.COLORMAP_TURBO):
    return cv2.applyColorMap((np.clip((v - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8).reshape(-1, 1), cm).reshape(-1, 3)

def canvas_of(r):  # model-resolution image, dimmed, upscaled to panel size
    im = cv2.cvtColor(r["img"], cv2.COLOR_RGB2BGR); im = cv2.resize(im, (PW, PH), interpolation=cv2.INTER_AREA)
    return (im * 0.55).astype(np.uint8)

def dots(im, uv, z, colors, size=2, zmin=2.0):
    u = (uv[:, 0] * SC).astype(int); v = (uv[:, 1] * SC).astype(int); ok = (z > zmin) & (u >= 0) & (u < PW - size) & (v >= 0) & (v < PH - size)
    order = np.argsort(-z[ok])  # far first so near points stay visible
    uu, vv, cc = u[ok][order], v[ok][order], colors[ok][order]
    for dy in range(size):
        for dx in range(size): im[vv + dy, uu + dx] = cc
    return im

def title(im, text, sub=""):
    p = np.full((BAR + PH, PW, 3), BG, np.uint8); p[BAR:] = im
    cv2.putText(p, text, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.46, FG, 1, cv2.LINE_AA)
    if sub:
        w = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)[0][0]; cv2.putText(p, sub, (PW - 8 - w, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 200, 255), 1, cv2.LINE_AA)
    return p

def legend(im, lo, hi, cm, label):
    g = cmap(np.linspace(lo, hi, 150), lo, hi, cm).reshape(1, 150, 3); g = np.repeat(g, 7, 0); y = PH - 22
    im[y:y + 7, 10:160] = g; cv2.putText(im, f"{label}", (10, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, FG, 1, cv2.LINE_AA)
    cv2.putText(im, f"{lo:g}", (10, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.36, MUT, 1, cv2.LINE_AA); cv2.putText(im, f"{hi:g}", (138, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.36, MUT, 1, cv2.LINE_AA)

def stage_panel(r, s, rng):
    """GT-projected points (grey) -> arrows to the points projected with stage s (coloured by depth); displacement x1."""
    im = canvas_of(r); uvg, zg = project(r["Tg"], r["X"], r["K"]); uv, z = project(r["st"][s], r["X"], r["K"])
    ok = np.where((zg > 3) & (uvg[:, 0] > 0) & (uvg[:, 0] < 518) & (uvg[:, 1] > 0) & (uvg[:, 1] < 168))[0]
    dots(im, uvg, zg, np.full((len(zg), 3), 150, np.uint8), 1)
    sel = rng.choice(ok, min(260, len(ok)), replace=False)
    for i in sel:
        p0 = (int(uvg[i, 0] * SC), int(uvg[i, 1] * SC)); p1 = (int(uv[i, 0] * SC), int(uv[i, 1] * SC))
        cv2.line(im, p0, p1, (60, 160, 255), 1, cv2.LINE_AA); cv2.circle(im, p1, 2, (60, 255, 120), -1, cv2.LINE_AA)
    d = np.linalg.norm(uv[ok] - uvg[ok], axis=1)
    return title(im, f"{STAGES[s].split(' (')[0]}: shift vs truth (x1)", f"{r['e'][s][1]:.3f} m  {r['e'][s][0]:.2f} deg  |  mean {d.mean():.1f} px")

def panels(r, i):
    rng = np.random.default_rng(i); Tf = r["st"][3]
    uvg, zg = project(r["Tg"], r["X"], r["K"]); uvf, zf = project(Tf, r["X"], r["K"])
    p1 = title(dots(canvas_of(r), uvg, zg, cmap(zg, 3, 50), 2), "TRUE factory calibration (LiDAR -> image)", f"{len(r['X'])} model pts")
    legend(p1, 3, 50, cv2.COLORMAP_TURBO, "depth (m)")
    p2 = title(dots(canvas_of(r), uvf, zf, cmap(zf, 3, 50), 2), "DRS-VPT estimated pose, no prior", f"{r['e'][3][1]:.3f} m  {r['e'][3][0]:.2f} deg")
    cr = np.argsort(np.argsort(r["conf"])) / len(r["conf"])  # percentile rank of learned point confidence
    p3 = title(dots(canvas_of(r), uvf, zf, cmap(cr, 0, 1, cv2.COLORMAP_INFERNO), 2), "learned point confidence (rank)", f"median {np.median(r['conf']):.3f}")
    legend(p3, 0, 1, cv2.COLORMAP_INFERNO, "confidence rank")
    p4 = title(dots(canvas_of(r), uvg, zg, cmap(np.minimum(r["res3d"], 1.0), 0, 1.0, cv2.COLORMAP_JET), 2), "transformer-head 3D prediction error", f"median {np.median(r['res3d']):.2f} m")
    legend(p4, 0, 1.0, cv2.COLORMAP_JET, "coarse-head 3D error (m, capped 1)")
    return p1, p2, p3, p4, [stage_panel(r, s, rng) for s in range(4)]

def charts(i):
    fig, ax = plt.subplots(1, 3, figsize=(19.2, 3.2), dpi=100, facecolor="#0b0e0e"); fig.subplots_adjust(left=0.045, right=0.99, bottom=0.2, top=0.86, wspace=0.17)
    for a_ in ax:
        a_.set_facecolor("#0d1117"); a_.tick_params(colors="#8b949e", labelsize=8); [s.set_color("#30363d") for s in a_.spines.values()]; a_.grid(alpha=0.15)
    # 1 stage convergence
    a_ = ax[0]; x = np.arange(4); med = E[:, :, 1].mean(0); cur = E[i, :, 1]
    a_.bar(x, np.median(E[:, :, 1], 0), color=COLS, alpha=0.75, width=0.6); a_.scatter(x, cur, color="white", zorder=5, s=26, label="this frame")
    a_.set_yscale("log"); a_.set_xticks(x); a_.set_xticklabels(["transformer\nonly", "level 0", "level 1", "level 2\n(final)"], fontsize=8, color="#c9d1d9")
    for k in x: a_.text(k, np.median(E[:, k, 1]) * 1.15, f"{np.median(E[:, k, 1]):.3f} m\n{np.median(E[:, k, 0]):.2f}°", ha="center", va="bottom", color="#e6edf3", fontsize=8)
    a_.set_ylim(0.01, 3); a_.set_ylabel("camera-centre error (m)", color="#8b949e", fontsize=8); a_.legend(fontsize=8, facecolor="#161b22", labelcolor="w", loc="upper right")
    a_.set_title("coarse-to-fine refinement: median over all frames (bars), this frame (dots)", color="#e6edf3", fontsize=9)
    # 2 timeline
    a_ = ax[1]; fr = np.arange(len(R)); tt = np.array([r["idx"] for r in R]) / 10.0
    a_.plot(tt, E[:, 0, 1], color=COLS[0], lw=1, ls="--", label="transformer only"); a_.plot(tt, E[:, 3, 1], color=COLS[3], lw=1.6, label="final")
    a_.axvline(tt[i], color="white", lw=1); a_.axhline(2.0, color="#f85149", lw=1, ls=":"); a_.text(tt[0], 2.1, "paper recall threshold 2 m", color="#f85149", fontsize=7)
    a_.set_yscale("log"); a_.set_ylim(0.01, 4); a_.set_xlabel("time in drive (s)", color="#8b949e", fontsize=8); a_.set_ylabel("RTE (m)", color="#8b949e", fontsize=8); a_.legend(fontsize=8, facecolor="#161b22", labelcolor="w")
    a_.set_title("translation error per frame (each frame independently localized)", color="#e6edf3", fontsize=9)
    # 3 rotation + bias scatter
    a_ = ax[2]; a_.plot(tt, E[:, 0, 0], color=COLS[0], lw=1, ls="--"); a_.plot(tt, E[:, 3, 0], color=COLS[3], lw=1.6); a_.axvline(tt[i], color="white", lw=1)
    a_.set_yscale("log"); a_.set_ylim(0.03, 8); a_.axhline(5.0, color="#f85149", lw=1, ls=":"); a_.text(tt[0], 5.2, "paper threshold 5°", color="#f85149", fontsize=7)
    a_.set_xlabel("time in drive (s)", color="#8b949e", fontsize=8); a_.set_ylabel("RRE (deg)", color="#8b949e", fontsize=8); a_.set_title("rotation error per frame", color="#e6edf3", fontsize=9)
    fig.canvas.draw(); im = cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba())[:, :, :3], cv2.COLOR_RGB2BGR); plt.close(fig); return im

def converge_plot(r, i):
    """camera-centre error of each stage relative to the true centre, in the TRUE camera's axes (lateral x, forward z), plus all frames' final errors."""
    fig, a_ = plt.subplots(figsize=(6.4, 2.29), dpi=100, facecolor="#0b0e0e"); fig.subplots_adjust(left=0.1, right=0.66, bottom=0.2, top=0.88)
    a_.set_facecolor("#0d1117"); a_.tick_params(colors="#8b949e", labelsize=7); [s.set_color("#30363d") for s in a_.spines.values()]; a_.grid(alpha=0.15)
    allf = np.array([rr["cen_rel"][3] for rr in R]); a_.scatter(allf[:, 0], allf[:, 2], s=7, color="#f0883e", alpha=0.35, label="final, all frames")
    c = np.array(r["cen_rel"]); a_.plot(c[:, 0], c[:, 2], color="white", lw=1, alpha=0.7)
    for s in range(4): a_.scatter(c[s, 0], c[s, 2], color=COLS[s], s=40, zorder=5, label=["transformer", "level 0", "level 1", "level 2"][s])
    a_.scatter(0, 0, marker="+", color="#3fb950", s=90, zorder=6, label="true centre"); m = max(0.15, np.abs(c[:, [0, 2]]).max() * 1.25)
    a_.set_xlim(-m, m); a_.set_ylim(-m, m); a_.set_aspect("equal", adjustable="box"); a_.set_xlabel("lateral error x (m)", color="#8b949e", fontsize=7); a_.set_ylabel("forward error z (m)", color="#8b949e", fontsize=7)
    a_.set_title("camera-centre convergence (true camera axes)", color="#e6edf3", fontsize=8); a_.legend(fontsize=6, facecolor="#161b22", labelcolor="w", loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.canvas.draw(); im = cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba())[:, :, :3], cv2.COLOR_RGB2BGR); plt.close(fig); return cv2.resize(im, (PW, PH + BAR))

def compose(i):
    r = R[i]; p1, p2, p3, p4, sp = panels(r, i); cv = np.full((H, W, 3), BG, np.uint8)
    cv2.putText(cv, "DRS-VPT (Fu & Fallon, Oxford DRS): image <-> raw LiDAR sweep, one feed-forward transformer + unrolled feature-metric alignment", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, FG, 2, cv2.LINE_AA)
    cv2.putText(cv, f"KITTI raw {drive.name} | frame {r['idx']} ({i + 1}/{len(R)}) | sweep {r['npts']} pts randomly moved (+-10 m, any yaw), NO pose prior | encode {r['ms_enc']:.0f} ms + localize {r['ms_loc']:.0f} ms (RTX 4090 laptop, fp16)",
                (14, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, MUT, 1, cv2.LINE_AA)
    grid = [[p1, p2, p3], [p4, sp[0], sp[1]], [sp[2], sp[3], converge_plot(r, i)]]
    for ri, row in enumerate(grid):
        for ci, p in enumerate(row): cv[72 + ri * (PH + BAR): 72 + (ri + 1) * (PH + BAR), ci * PW:(ci + 1) * PW] = p
    ch = charts(i); y0 = 72 + 3 * (PH + BAR); cv[y0:y0 + ch.shape[0]] = ch[:H - y0]; return cv

vw = None; tmp = out / f"_tmp_{a.name}.mp4"
for i in range(len(R)):
    fr = compose(i)
    if vw is None: vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (W, H))
    vw.write(fr)
    if i in (0, len(R) // 2, len(R) - 1): cv2.imwrite(str(out / f"drsvpt_{a.name}_frame{i:03d}.png"), fr)
    if i % 20 == 0: print("render", i, flush=True)
vw.release()
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out / f"video_DRS-VPT_{a.name}.mp4")], check=True); tmp.unlink()
print("wrote", out / f"video_DRS-VPT_{a.name}.mp4")
