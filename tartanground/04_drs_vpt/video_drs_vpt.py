"""DRS-VPT method video on TartanGround P0000 (paper protocol: scan randomly moved +-10 m / any yaw, no prior).   python3 video_drs_vpt.py  ->  videos/drs_vpt.mp4
Reads runs/drs_vpt/internals.pkl + metrics.json written by run_drs_vpt_tg.py. Each frame is an independent registration of one image against its own scan."""
import sys, os, json, pickle
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "common"))
import tg_video as V

I = pickle.load(open(ROOT / "runs/drs_vpt/internals.pkl", "rb")); met = json.load(open(ROOT / "runs/drs_vpt/metrics.json")); n = int(os.environ.get("TG_N", len(I)))
S_ = met["summary"]["paper"]; rows = [r for r in met["rows"] if r["mode"] == "paper"]
rte = np.array([r["rte"] for r in rows]); rre = np.array([r["rre"] for r in rows]); rte0 = np.array([r["rte_coarse"] for r in rows]); rre0 = np.array([r["rre_coarse"] for r in rows]); idx = np.array([r["idx"] for r in rows])
OUT = ROOT / "videos"; OUT.mkdir(exist_ok=True); fig, axs = V.new_strip(5)
STAGE_NAMES = ["transformer only", "align level 0", "align level 1", "align level 2 (final)"]; STAGE_COL = ["#ff9f1c", "#e8c547", "#9bd24a", "#2ca02c"]
inv = lambda T: np.linalg.inv(T)

def to_cam(X, T): return X @ T[:3, :3].T + T[:3, 3]
def project(it, T, minz=0.5):
    Xc = to_cam(it["X"], T); K = it["K"]; ok = Xc[:, 2] > minz; u = K[0, 0] * Xc[:, 0] / np.maximum(Xc[:, 2], 1e-6) + K[0, 2]; v = K[1, 1] * Xc[:, 1] / np.maximum(Xc[:, 2], 1e-6) + K[1, 2]
    h, w = it["img"].shape[:2]; ok &= (u >= 0) & (u < w) & (v >= 0) & (v < h); return u[ok].astype(int), v[ok].astype(int), Xc[ok, 2], ok
def overlay(it, layers, dim=0.6):
    im = cv2.cvtColor((it["img"] * dim).astype(np.uint8), cv2.COLOR_RGB2BGR)
    for T, color_fn, r in layers:
        u, v, z, ok = project(it, T)
        for a, b, c in zip(u, v, color_fn(z, ok)): cv2.circle(im, (int(a), int(b)), r, (int(c[2]), int(c[1]), int(c[0])), -1)
    return im
depthc = lambda z, ok: (V.turbo(np.clip((z - 1) / 25, 0, 1))[:, :3] * 255).astype(np.uint8)
const = lambda bgr_rgb: (lambda z, ok: np.tile(np.array(bgr_rgb, np.uint8), (len(z), 1)))

def panel_a(i):  # points projected with the FINAL estimate, coloured by the model's per-point confidence
    it = I[i]; conf = it["conf"]; cn = (conf - conf.min()) / max(conf.max() - conf.min(), 1e-9)
    return overlay(it, [(it["stages"][-1], lambda z, ok: (V.turbo(cn[ok])[:, :3] * 255).astype(np.uint8), 3)])
def panel_b(i):  # GT (white) vs transformer-only (orange) vs final (green)
    it = I[i]; return overlay(it, [(it["stages"][0], const((255, 159, 28)), 3), (it["Tg"], const((255, 255, 255)), 2), (it["stages"][-1], const((44, 200, 44)), 2)], dim=0.5)

def scene(i, S, final):
    j = n - 1 if final else i; it = I[j]; X = it["X"]; cn = (it["conf"] - it["conf"].min()) / max(np.ptp(it["conf"]), 1e-9)
    S.points("scan", X, V.turbo(cn)[:, :3], 2.4)
    S.frustum("gt", inv(it["Tg"]), 1.6, [1, 1, 1], 5.0)
    for k in range(4): S.frustum(f"s{k}", inv(it["stages"][k]), 1.6 if k == 3 else 1.2, np.array(V.hexrgb(STAGE_COL[k])) / 255, 4.0 if k == 3 else 2.5)
    cg = inv(it["Tg"])[:3, 3]; cf = inv(it["stages"][-1])[:3, 3]; S.sphere("cg", cg, 0.18, (1, 1, 1)); S.sphere("cf", cf, 0.18, (0.17, 0.78, 0.17)); S.lines("miss", cf[None], cg[None], [1, 0.3, 0.3], 4.0)
    ctr = np.array([0.0, 0.0, 0.0]); return V.orbit_cam(ctr, 40 + 0.7 * j, dist=17.0, elev=28.0)

def charts(i):
    for a in axs: a.clear(); a.grid(alpha=.5, lw=.5)
    x = np.arange(i + 1); a = axs[0]; a.set_title("camera-centre error per frame (m)", fontsize=9); a.semilogy(x, rte0[:i + 1], ".", ms=3, color="#ff9f1c", label="transformer only"); a.semilogy(x, rte[:i + 1], ".", ms=3.5, color="#2ca02c", label="final"); a.axhline(0.05, color="#888", lw=.6, ls="--"); a.axhline(2, color="#d62728", lw=.6, ls="--")
    a.set_xlim(0, n); a.set_ylim(0.005, 30); a.legend(fontsize=7, loc="upper left", facecolor="#161a22", edgecolor="#333"); a.set_xlabel("frame (every 2nd)")
    a = axs[1]; a.set_title("rotation error per frame (deg)", fontsize=9); a.semilogy(x, np.maximum(rre0[:i + 1], 1e-3), ".", ms=3, color="#ff9f1c"); a.semilogy(x, np.maximum(rre[:i + 1], 1e-3), ".", ms=3.5, color="#2ca02c"); a.axhline(1, color="#888", lw=.6, ls="--"); a.axhline(5, color="#d62728", lw=.6, ls="--")
    a.set_xlim(0, n); a.set_ylim(0.01, 200); a.set_xlabel("frame (every 2nd)")
    st = np.array([r["stage_err"] for r in rows[:i + 1]]); a = axs[2]; a.set_title("median translation error by stage (m)", fontsize=9); a.bar(range(4), np.median(st[:, :, 1], axis=0), color=STAGE_COL); a.set_xticks(range(4)); a.set_xticklabels(["trans.", "L0", "L1", "L2"]); a.set_ylim(0, 0.8)
    a = axs[3]; a.set_title("running success rate (%)", fontsize=9); ok1 = ((rre < 1) & (rte < 0.05)).astype(float); ok2 = ((rre < 5) & (rte < 2)).astype(float)
    a.plot(x, 100 * np.cumsum(ok2[:i + 1]) / (x + 1), color="#9bd24a", label="<5°, <2 m (paper recall)"); a.plot(x, 100 * np.cumsum(ok1[:i + 1]) / (x + 1), color="#2ca02c", label="<1°, <5 cm"); a.set_xlim(0, n); a.set_ylim(0, 105); a.legend(fontsize=7, loc="lower left", facecolor="#161a22", edgecolor="#333"); a.set_xlabel("frame (every 2nd)")
    a = axs[4]; a.set_title("mean point confidence vs error", fontsize=9); cm = np.array([it["conf"].mean() for it in I[:i + 1]]); a.semilogy(cm, rte[:i + 1], ".", ms=3, color="#2ca02c"); a.set_xlabel("mean per-point confidence"); a.set_ylabel("final RTE (m)")
    return V.fig_to_bgr(fig)

hooks = dict(time_of=lambda i: idx[i] / 10.0, scene=scene, orbit_center=lambda: np.zeros(3), charts=charts, panel_a=panel_a, panel_b=panel_b,
             label_a=lambda i: "scan projected with the FINAL pose · colour = model's per-point confidence", label_b=lambda i: "projection with GT (white) · transformer-only (orange) · final (green)",
             footer=lambda i: "3D: scan in its (randomly moved) frame, coloured by confidence · camera frustums: GT white, stages orange→green · red = remaining error",
             rows=lambda i: [f"image frame {idx[i]} · {rows[i]['n_pts']} LiDAR points", *(f"{STAGE_NAMES[k]:22s} {I[i]['err'][k][1]:7.3f} m   {I[i]['err'][k][0]:6.2f}°" for k in range(4))],
             card=lambda: [("protocol", "paper: scan moved ±10 m, any yaw, no prior"), ("frames", f"{S_['n']} (every 2nd of 589)"), ("recall (<5°, <2 m)", f"{S_['recall_pct']:.1f} %   (KITTI own run 100 %, paper 99.7 %)"), ("within 1° and 5 cm", f"{S_['recall_5cm_1deg_pct']:.1f} %"),
                           ("translation error median / mean", f"{S_['rte_median']:.3f} m / {S_['rte_mean']:.2f} m"), ("rotation error median / mean", f"{S_['rre_median']:.2f}° / {S_['rre_mean']:.1f}°"), ("worst frame", f"{S_['rte_max']:.1f} m · {S_['rre_max']:.0f}°"), ("transformer-only median", f"{S_['coarse_rte_median']:.2f} m · {S_['coarse_rre_median']:.1f}°"),
                           ("", ""), ("speed", f"{S_['ms_encode']:.0f} ms map encode + {S_['ms_localize']:.0f} ms localise"), ("", ""), ("reading", "refinement helps (0.64 → 0.18 m median) but"), ("  ", "zero-shot registration is far less reliable on"), ("   ", "rendered images than on KITTI")])
V.render_video(OUT / "drs_vpt.mp4", n, "DRS-VPT — zero-shot image ↔ LiDAR registration on TartanGround", "transformer predicts a coarse camera pose in the scan frame, three unrolled direct-alignment levels refine it; evaluated on 295 image/scan pairs, no pose prior",
               [("ground truth", V.WHITE), ("transformer only", STAGE_COL[0]), ("final", STAGE_COL[3])], hooks, fps=10.0, orbit=int(os.environ.get("TG_ORBIT", 36)))
