"""DRS-VPT figures + evaluation.md from deliverables/metrics.csv.   python3 make_report.py"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "common"))
import tg_data as T, tg_geom as G
DEL = Path(__file__).resolve().parent / "deliverables"; FIG = DEL / "figures"; FIG.mkdir(exist_ok=True); df = pd.read_csv(DEL / "metrics.csv")
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150, "savefig.dpi": 300, "legend.frameon": False})
C = {"final": "#1b7837", "transformer": "#d95f02", "L0": "#e6ab02", "L1": "#7fbf7b"}
def save(fig, name): fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight"); fig.savefig(FIG / f"{name}.png", bbox_inches="tight"); plt.close(fig)
def cdf(ax, x, **kw): x = np.sort(np.asarray(x)); ax.plot(x, np.arange(1, len(x) + 1) / len(x), drawstyle="steps-post", **kw)

# F1 error CDFs
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4))
for k, lab in (("transformer", "transformer only"), ("final", "full DRS-VPT")): cdf(ax[0], df[f"rte_{k}"], color=C[k], label=lab); cdf(ax[1], df[f"rre_{k}"], color=C[k], label=lab)
ax[0].set_xscale("log"); ax[1].set_xscale("log"); ax[0].set_xlabel("camera-centre error (m)"); ax[1].set_xlabel("rotation error (deg)"); ax[0].set_ylabel("fraction of frames")
for a, th in ((ax[0], (0.05, 2.0)), (ax[1], (1.0, 5.0))):
    for t in th: a.axvline(t, color="0.6", lw=.6, ls="--")
ax[0].legend(loc="lower right"); fig.suptitle("DRS-VPT on TartanGround P0000: error distributions (n = %d, paper protocol)" % len(df), y=1.02, fontsize=8); save(fig, "fig1_error_cdfs")
# F2 per-stage
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4)); st = [("transformer", "transformer"), ("L0", "L0"), ("L1", "L1"), ("final", "L2 (final)")]
for a, m, lab in ((ax[0], "rte", "camera-centre error (m)"), (ax[1], "rre", "rotation error (deg)")):
    data = [df[f"{m}_{k}"].values for k, _ in st]; bp = a.boxplot(data, widths=.55, patch_artist=True, showfliers=False, medianprops=dict(color="k", lw=1)); a.set_yscale("log"); a.set_xticklabels([l for _, l in st])
    for p, (k, _) in zip(bp["boxes"], st): p.set_facecolor(C[k]); p.set_alpha(.7)
    a.set_ylabel(lab)
fig.suptitle("Refinement stages (box = IQR, line = median)", y=1.02, fontsize=8); save(fig, "fig2_stage_errors")
# F3 recall surface
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6)); rt = np.array([.02, .05, .1, .2, .5, 1, 2, 5]); rr = np.array([.25, .5, 1, 2, 5, 10, 30])
for a, k, ttl in ((ax[0], "transformer", "transformer only"), (ax[1], "final", "full DRS-VPT")):
    Z = np.array([[((df[f"rre_{k}"] < r) & (df[f"rte_{k}"] < t)).mean() * 100 for t in rt] for r in rr]); im = a.imshow(Z, origin="lower", cmap="viridis", vmin=0, vmax=100, aspect="auto")
    a.set_xticks(range(len(rt))); a.set_xticklabels(rt); a.set_yticks(range(len(rr))); a.set_yticklabels(rr); a.set_xlabel("translation threshold (m)"); a.set_ylabel("rotation threshold (deg)"); a.set_title(ttl, fontsize=8)
    for i in range(len(rr)):
        for j in range(len(rt)): a.text(j, i, f"{Z[i, j]:.0f}", ha="center", va="center", color="w" if Z[i, j] < 60 else "k", fontsize=6)
fig.colorbar(im, ax=ax, label="registration recall (%)", shrink=.8); save(fig, "fig3_recall_surface")
# F4 failure analysis vs scene properties
props = [("median_scene_depth", "median LiDAR depth in FOV (m)"), ("fov_coverage", "image coverage by LiDAR points"), ("n_fov", "LiDAR points in FOV"), ("sky_frac", "sky fraction of the image"), ("ground_frac", "ground fraction (segmentation)"), ("mean_conf", "mean per-point confidence")]
fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.2)); rho = {}
for a, (c, lab) in zip(axs.ravel(), props):
    a.scatter(df[c], df.rte_final, s=5, c=np.where(df.success, C["final"], "#b2182b"), alpha=.7, lw=0); a.set_yscale("log"); a.set_xlabel(lab); r, p = spearmanr(df[c], df.rte_final, nan_policy="omit"); r2, _ = spearmanr(df[c], df.rre_final, nan_policy="omit"); rho[c] = (r, p, r2)
    a.set_title(f"Spearman rho = {r:+.2f} (RTE), {r2:+.2f} (RRE)", fontsize=7)
axs[0, 0].set_ylabel("camera-centre error (m)"); axs[1, 0].set_ylabel("camera-centre error (m)"); fig.suptitle("What predicts failure? (green = success, red = failure)", y=1.0, fontsize=8); fig.tight_layout(); save(fig, "fig4_failure_vs_scene")
# F5 error along the path (top-down)
Pw = G.T_world_body(T.TartanGroundSeq().pose7())[:, :3, 3]; ps = Pw[df.frame.values]; fig, ax = plt.subplots(figsize=(3.6, 3.4)); sc = ax.scatter(ps[:, 0], ps[:, 1], c=np.log10(df.rte_final), cmap="RdYlGn_r", s=14, vmin=-2, vmax=1)
bad = ~df.success.values; ax.scatter(ps[bad, 0], ps[bad, 1], s=40, facecolors="none", edgecolors="k", lw=.6, label="failure (>=5 deg or >=2 m)"); ax.set_aspect("equal"); ax.set_xlabel("x north (m)"); ax.set_ylabel("y east (m)"); ax.legend(loc="best", fontsize=6)
fig.colorbar(sc, label="log10 camera-centre error (m)"); ax.set_title("Where along the path registration fails", fontsize=8); save(fig, "fig5_error_along_path")
# F6 independent image-space validation
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.5)); bins = np.linspace(0, 1, 21)
for k, lab in (("gt", "ground-truth extrinsic"), ("final", "full DRS-VPT"), ("transformer", "transformer only")): ax[0].hist(df[f"depth_inlier_{k}"].dropna(), bins=bins, histtype="step", lw=1.2, label=lab, color={"gt": "k", "final": C["final"], "transformer": C["transformer"]}[k])
ax[0].set_xlabel("fraction of projected LiDAR points within 10 cm of the rendered depth"); ax[0].set_ylabel("frames"); ax[0].legend(fontsize=6)
ax[1].scatter(df.rte_final, df.depth_inlier_final, s=5, alpha=.7, c=C["final"], lw=0); ax[1].set_xscale("log"); ax[1].set_xlabel("camera-centre error (m)"); ax[1].set_ylabel("depth-consistency inliers (final pose)"); r, _ = spearmanr(df.rte_final, df.depth_inlier_final, nan_policy="omit"); ax[1].set_title(f"Spearman rho = {r:+.2f}", fontsize=7)
fig.suptitle("Ground-truth-independent validation against the PROVIDED rendered depth", y=1.03, fontsize=8); save(fig, "fig6_image_space_validation")
# F7 confidence as an uncertainty signal
fig, ax = plt.subplots(figsize=(3.4, 2.6)); ax.scatter(df.mean_conf, df.rte_final, s=5, c=np.where(df.success, C["final"], "#b2182b"), alpha=.7, lw=0); ax.set_yscale("log"); ax.set_xlabel("mean per-point confidence"); ax.set_ylabel("camera-centre error (m)")
r, p = spearmanr(df.mean_conf, df.rte_final); ax.set_title(f"confidence vs error: Spearman rho = {r:+.2f} (p = {p:.1e})", fontsize=7); save(fig, "fig7_confidence_vs_error")


# ---- two failure regimes (definitions fixed here, applied to all frames)
openf = (df.sky_frac > 0.4) & (df.ground_frac > 0.4); wall = (df.median_scene_depth < 2.0) & (df.sky_frac < 0.02) & (df.ground_frac < 0.02); other = ~(openf | wall)
def reg(m): d = df[m]; return dict(n=int(m.sum()), recall=100 * float(d.success.mean()) if len(d) else float('nan'), rte=float(d.rte_final.median()) if len(d) else float('nan'), rre=float(d.rre_final.median()) if len(d) else float('nan'))
R = {"open field (sky > 40 % and ground > 40 % of the image)": reg(openf), "close wall (median LiDAR depth < 2 m, no sky or ground visible)": reg(wall), "all other scenes": reg(other)}
regtxt = chr(10).join(f"- {k}: n = {v['n']}, recall {v['recall']:.0f} %, median error {v['rte']:.2f} m / {v['rre']:.1f} deg" for k, v in R.items())

# ---------------- evaluation.md
n = len(df); s = lambda c: float(df[c].median()); modes = df["mode"].value_counts()
t = lambda a, b: f"{a:.3g} / {b:.3g}"
md = f"""# DRS-VPT on TartanGround P0000: evaluation

## 1. Objective and what was tested
DRS-VPT (Fu and Fallon, arXiv 2609.12557, github.com/ori-drs/drs-vpt) estimates the camera pose relative to an existing LiDAR scan or point cloud **without an initial pose**: a transformer predicts a coarse camera pose in the scan frame, then three unrolled direct-alignment levels refine it. This experiment registers each left-camera RGB image of P0000 against its own LiDAR scan.
The principal contribution evaluated by the ablation is the **iterative alignment refinement** on top of the transformer prediction.

## 2. Protocol (reproducible)
- Data: TartanGround P0000 (omnidirectional wheeled robot, environment HQWesternSaloon, 589 frames at 10 Hz); every 2nd frame, n = {n} image/scan pairs. Images 640x640 pinhole (fx = fy = 320); the model resizes internally (518x518) and rescales intrinsics.
- Paper protocol (as in the repo's KITTI evaluation): the scan is moved by a random rigid transform (+-10 m in the ground plane, any yaw, seeded by frame index) and the model gets **no pose prior**.
- Success (the paper's recall): rotation error < 5 deg and camera-centre error < 2 m. Strict success: < 1 deg and < 5 cm.
- Model: released `fulkast/drs_vpt` weights, fp16 autocast, RTX 4090 Laptop (16 GB), GPU shared with other jobs (latency is an upper bound).
- Commands: `slam_eval/.venv_drsvpt/bin/python 04_drs_vpt/run_drs_vpt_tg.py --stride 2` then `python3 drs_analysis.py && python3 make_report.py && python3 videos_drs_vpt.py`.

## 3. Ground truth: provenance
| Quantity | Status | How obtained |
|---|---|---|
| Camera-LiDAR extrinsic `T_cam_lidar = [R_CAM_LIDAR | 0]` | **derived from provided data**, validated | dataset conventions measured in `00_data_audit`; LiDAR reprojected onto the PROVIDED rendered depth: median |dz| < 10 cm, and {100 * s('depth_inlier_gt'):.0f}% of projected points within 10 cm (median over frames) |
| Rendered depth, images, LiDAR scans | **provided** by TartanGround | `depth_lcam_front`, `image_lcam_front`, `lidar` |
| Segmentation ids (used only to describe scenes) | **provided** | `seg_lcam_front` |
| Predictions (poses, confidences) | **estimated** by DRS-VPT | never used as ground truth |
The image-space check (Fig. 6) projects each scan with a pose and compares the projected depth with the provided rendered depth. It does not use the GT extrinsic, so it validates both the ground truth and the estimates independently.

## 4. Results (paper protocol, n = {n})
| metric | transformer only | full DRS-VPT |
|---|---|---|
| camera-centre error median / mean (m) | {s('rte_transformer'):.3f} / {df.rte_transformer.mean():.2f} | {s('rte_final'):.3f} / {df.rte_final.mean():.2f} |
| rotation error median / mean (deg) | {s('rre_transformer'):.2f} / {df.rre_transformer.mean():.1f} | {s('rre_final'):.2f} / {df.rre_final.mean():.1f} |
| recall (<5 deg and <2 m) | {100 * ((df.rre_transformer < 5) & (df.rte_transformer < 2)).mean():.1f} % | {100 * df.success.mean():.1f} % |
| strict recall (<1 deg and <5 cm) | {100 * ((df.rre_transformer < 1) & (df.rte_transformer < .05)).mean():.1f} % | {100 * df.precise.mean():.1f} % |
| depth-consistency inliers (<10 cm), median | {s('depth_inlier_transformer'):.2f} | {s('depth_inlier_final'):.2f} (GT extrinsic: {s('depth_inlier_gt'):.2f}) |
| latency per frame | | map encode {df.ms_encode.mean():.0f} ms + localise {df.ms_localize.mean():.0f} ms |
Reference points: the paper reports 99.71% recall on KITTI; an earlier run of this same code on two KITTI raw drives (`slam_eval`) gave 100% recall with 0.3 deg / 3-7 cm median errors.

### Failure-mode breakdown (definition in `drs_analysis.py`)
{chr(10).join(f"- {k}: {v} frames ({100 * v / n:.1f} %)" for k, v in modes.items())}

### What predicts failure (Spearman rho against the final camera-centre error; Fig. 4)
{chr(10).join(f"- {lab}: rho = {rho[c][0]:+.2f} (RTE), {rho[c][2]:+.2f} (RRE)" for c, lab in props)}

### Two failure regimes (Fig. 4; definitions in `make_report.py`)
{regtxt}

## 5. Reading
- Refinement is the main contribution and it helps: median translation error {s('rte_transformer'):.2f} m to {s('rte_final'):.2f} m and rotation {s('rre_transformer'):.1f} to {s('rre_final'):.2f} deg (Fig. 1-3).
- Zero-shot registration on these rendered images is **much less reliable than on KITTI**: recall {100 * df.success.mean():.0f}% against 99.7% (paper) / 100% (own KITTI run). Rotation failures are the dominant failure mode; rotation flips of >= 90 deg occur in {int((df.rre_final >= 90).sum())} frames.
- The model's mean per-point confidence is **{'strongly' if abs(spearmanr(df.mean_conf, df.rte_final)[0]) > 0.6 else 'moderately' if abs(spearmanr(df.mean_conf, df.rte_final)[0]) > 0.3 else 'only weakly'} informative** about the error here (Fig. 7: Spearman rho = {spearmanr(df.mean_conf, df.rte_final)[0]:+.2f} for translation, {spearmanr(df.mean_conf, df.rre_final)[0]:+.2f} for rotation). In the earlier KITTI run of the same code the same summary carried essentially no signal (rho about -0.01, `slam_eval/`): on this harder data the confidence becomes a usable failure indicator. Whether that holds beyond one trajectory is untested.

## 6. Assumptions and limitations
- One trajectory in one environment (HQWesternSaloon), 295 frames: failure-mode shares are indicative, not generalisable; no between-environment claim.
- Cause of the domain gap is **not isolated**: rendered images, the sparse 16-ring (±15°) synthetic LiDAR (rings, no intensity), close-range scenes, and the scan being unclipped by the paper's pre-processing are all candidates (hypotheses, untested).
- GT extrinsic is derived (not a calibration file); its own error is bounded by the image-space check (88% within 10 cm).
- Latency measured while the GPU was shared: upper bound.
- `results.rrd` (Rerun) was not produced: the Rerun SDK is not installed here and was not downloaded.
"""
(DEL / "evaluation.md").write_text(md); print("wrote figures and evaluation.md"); print(regtxt); print(df[["rte_final", "rre_final"]].describe().loc[["50%", "mean"]].round(3).to_string())
for c, lab in props: print(f"{c}: rho_RTE {rho[c][0]:+.2f} p={rho[c][1]:.1e}  rho_RRE {rho[c][2]:+.2f}")
