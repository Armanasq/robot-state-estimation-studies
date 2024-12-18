"""FoundationVIO v2 publication figures (7.2 in wide, pdf vector + png 300 dpi) -> deliverables/v2/figures/. python fvio_v2_figs.py
Palette: Okabe-Ito (colour-blind safe), same hexes as the v2 videos. Intervals: bootstrap over batches / frames (indicative: one trajectory, one run per configuration, no seeds)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fvio_v2_engine as E
from fvio_v2_engine import Data, D
DEL = E.DEL; OUT = E.V2 / "figures"; OUT.mkdir(parents=True, exist_ok=True); CACHE = E.CACHE
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.2, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "lines.linewidth": 1.1, "pdf.fonttype": 42, "figure.dpi": 100})
BLUE, ORG, GRN, PUR, VER, YEL, INK = "#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#F0E442", "#222222"
COL = {"slam": "#0072B2", "odom": GRN, "noimu_slam": ORG, "noimu_odom": "#C9A227", "consumer_odom": PUR}; LAB = E.RUNLAB; ERR = LinearSegmentedColormap.from_list("err", ["#56B4E9", "#F0E442", "#D55E00"])
d = Data(); met = d.met; bt = d.bt; pf = pd.read_csv(DEL / "per_frame.csv"); ba = pd.read_csv(DEL / "before_after_fusion.csv"); rng = np.random.default_rng(0)
def letter(ax, s, x=-0.14, y=1.0): ax.text(x, y + .02, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")
def save(fig, name): fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight"); fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight"); plt.close(fig); print("saved", name)
def boot(x, f=np.median, n=2000):
    x = np.asarray(x); b = [f(rng.choice(x, len(x))) for _ in range(n)]; return np.percentile(b, [2.5, 97.5])
def callout(ax, xy, xytext, text, c=INK, **kw): ax.annotate(text, xy=xy, xytext=xytext, fontsize=6.3, color=c, arrowprops=dict(arrowstyle="-|>", color=c, lw=.7, shrinkA=0, shrinkB=1), ha="center", va="center", bbox=dict(boxstyle="round,pad=.25", fc="white", ec=c, lw=.5), **kw)
ref = np.load(CACHE / "ref.npz"); RX = ref["X"]; sl = d.runs["slam"]; gtp = d.gt.p; b1 = bt[bt.run == "slam"].reset_index(drop=True); b2 = bt[bt.run == "noimu_slam"].reset_index(drop=True)

# ---------------------------------------------------------------- Fig 1 overview + qualitative
fig = plt.figure(figsize=(7.2, 5.4)); gs = fig.add_gridspec(2, 3, height_ratios=[1.55, 1], hspace=.38, wspace=.32)
ax = fig.add_subplot(gs[0, :2]); sub = rng.choice(len(RX), 40000, replace=False); ax.scatter(RX[sub, 0], RX[sub, 1], s=.15, c="#cfcfcf", lw=0, rasterized=True); ax.plot(gtp[:, 0], gtp[:, 1], color=INK, lw=1.6, label="ground truth (provided)")
sc = ax.scatter(sl.p[:, 0], sl.p[:, 1], c=sl.err, cmap=ERR, vmin=0, vmax=5, s=7, zorder=3, lw=0); n_ = d.runs["noimu_slam"]; ax.plot(n_.p[:, 0], n_.p[:, 1], color=ORG, lw=1.0, ls="--", label="estimate, no IMU")
ax.plot(*gtp[0, :2], "o", color="w", mec=INK, ms=6, zorder=5); ax.text(gtp[0, 0] + .5, gtp[0, 1] + .5, "start", fontsize=6.5)
im = int(np.argmax(sl.err)); callout(ax, sl.p[im, :2], (sl.p[im, 0] + 6, sl.p[im, 1] - 6), f"max {sl.err[im]:.1f} m\n(t = {sl.ts[im]:.0f} s)", VER)
ax.set_aspect("equal"); ax.set_xlim(-14, 14); ax.set_ylim(-14, 14); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_title("top view, IMU + loop closure (colour = position error)"); cb = fig.colorbar(sc, ax=ax, fraction=.035, pad=.01); cb.set_label("position error (m)", fontsize=6.5); cb.ax.tick_params(labelsize=6); ax.legend(loc="lower left", frameon=False); letter(ax, "a", -.13)
sg = gs[0, 2].subgridspec(3, 1, hspace=.08)
for i_, (tt, lab) in enumerate(((3, "t = 3 s"), (27, "t = 27 s"), (50, "t = 50 s"))):
    a2 = fig.add_subplot(sg[i_]); a2.imshow(d.image(tt)[:, :, ::-1]); a2.set_xticks([]); a2.set_yticks([]); [sp.set_visible(False) for sp in a2.spines.values()]; a2.text(.03, .08, lab, transform=a2.transAxes, color="w", fontsize=6.5, fontweight="bold", bbox=dict(fc="k", alpha=.45, lw=0, pad=1.5))
    if i_ == 0: a2.set_title("input frames", fontsize=7); letter(a2, "b", -.04)
ax = fig.add_subplot(gs[1, :]); ax.plot(sl.ts, sl.err, color=BLUE, label="position error (m)"); ax2 = ax.twinx(); ax2.spines["right"].set_visible(True); ax2.plot(sl.ts, sl.rot, color=ORG, lw=.9, label="orientation error (deg)"); ax2.set_ylabel("orientation error (deg)", color=ORG); ax.set_ylabel("position error (m)", color=BLUE)
for r in d.lc.itertuples(): ax.axvline(r.t_query, color=VER, lw=.8, ls=":"); ax.text(r.t_query - .3, ax.get_ylim()[1] * .92, "loop\nclosure" if r.batch == 30 else "", color=VER, fontsize=6, ha="right")
for k in range(0, 32, 2): ax.axvspan(d.graph.t_start[k], d.graph.t_end[k], color="#eeeeee", lw=0, zorder=0)
ax.set_xlabel("time (s); grey bands = factor-graph batches"); ax.set_xlim(0, 57.6); ax.set_title(f"error over time: ATE {sl.m['ate_se3_rmse']:.2f} m, orientation {sl.m['rot_err_mean']:.1f} deg (mean), path ratio {sl.m['path_ratio']:.2f}"); letter(ax, "c", -.05); save(fig, "fig1_overview")

# ---------------------------------------------------------------- Fig 2 metric-scale recovery
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.55), gridspec_kw=dict(wspace=.42)); ax = axs[0]; x = np.arange(len(ba)); w = .38
ax.bar(x - w / 2, ba.before_median, w, color=VER, label="before (model units)"); ax.bar(x + w / 2, ba.after_median, w, color=BLUE, label="after fusion (metric)"); ax.set_xticks(x); ax.set_xticklabels([f"b{int(b[-4:])}\nx{1 / s:.1f}" for b, s in zip(ba.batch, ba.scale_model_per_m)]); ax.set_ylabel("median distance to reference (m)"); ax.legend(frameon=False, loc="upper left", fontsize=5.8); ax.set_ylim(0, 2.0)
ax.set_title("cloud vs reference scan"); ax.text(.5, -.34, "x = inflation 1/S from model units to metres", transform=ax.transAxes, fontsize=5.8, ha="center", color="#555"); callout(ax, (5 + w / 2, ba.after_median.iloc[-1]), (3.6, 1.55), "batch 30: no gain\n(S = 0.05)", VER); letter(ax, "a")
ax = axs[1]
for r_, c, lab in ((b1, BLUE, "IMU + loop closure"), (b2, ORG, "no IMU + loop closure")):
    ax.plot(r_.t_start, r_.scale_ratio, "o-", ms=2.2, color=c, label=lab); lo, hi = boot(r_.scale_ratio); m_ = r_.scale_ratio.median(); ax.errorbar([61 + (3 if c == BLUE else 6)], [m_], yerr=[[m_ - lo], [hi - m_]], fmt="s", ms=3.5, color=c, capsize=2, lw=.9)
ax.axhline(1, color=INK, ls="--", lw=.7); ax.set_xlim(0, 68); ax.set_xlabel("time (s)"); ax.set_ylabel("fused / true step length per batch"); ax.set_title("scale per batch (1 = metric)"); ax.text(64.5, 1.02, "median\n95% CI", fontsize=5.5, ha="center", va="bottom", color="#555"); ax.legend(frameon=False, loc="upper left", fontsize=5.8); letter(ax, "b")
ax = axs[2]
for r_, c in ((b1, BLUE), (b2, ORG)): ax.plot(np.cumsum(r_.gt_m), np.cumsum(r_.fused_m), color=c, lw=1.4)
ax.plot([0, 110], [0, 110], color=INK, ls="--", lw=.7); ax.set_xlabel("true path length (m)"); ax.set_ylabel("estimated path length (m)"); ax.set_title("accumulated path length"); ax.set_aspect("equal"); ax.set_xlim(0, 112); ax.set_ylim(0, 112)
ax.text(100, 106, "metric", fontsize=6, ha="right"); callout(ax, (np.cumsum(b1.gt_m).iloc[-1], np.cumsum(b1.fused_m).iloc[-1]), (70, 95), f"IMU: {sl.m['path_ratio']:.2f}", BLUE); callout(ax, (np.cumsum(b2.gt_m).iloc[-1], np.cumsum(b2.fused_m).iloc[-1]), (85, 25), f"no IMU: {d.runs['noimu_slam'].m['path_ratio']:.2f}", ORG); letter(ax, "c"); save(fig, "fig2_metric_scale")

# ---------------------------------------------------------------- Fig 3 quantitative
runs = ["slam", "odom", "noimu_slam", "noimu_odom", "consumer_odom"]; fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.1), gridspec_kw=dict(hspace=.62, wspace=.42))
def bars(ax, key, title, ylabel, fmt="{:.2f}", ci=None, h=None, hl=None):
    v = [met.loc[r, key] for r in runs]; err = None
    if ci is not None: err = np.array([[met.loc[r, key] - ci[r][0], ci[r][1] - met.loc[r, key]] for r in runs]).T
    ax.bar(range(5), v, color=[COL[r] for r in runs], yerr=err, capsize=1.8, error_kw=dict(lw=.6)); ax.set_xticks(range(5)); ax.set_xticklabels(["IMU\n+LC", "IMU\nodom.", "none\n+LC", "none\nodom.", "cons.\nodom."], fontsize=5.5); ax.set_title(title); ax.set_ylabel(ylabel)
    for i_, val in enumerate(v): ax.text(i_, val * (1.02 if err is None else 1.02) + (0 if err is None else err[1, i_]), fmt.format(val), ha="center", va="bottom", fontsize=5.8)
    if h is not None: ax.axhline(h, color=VER, ls="--", lw=.8); ax.text(4.45, h, hl, color=VER, fontsize=5.8, ha="right", va="bottom", bbox=dict(fc="white", ec="none", alpha=.85, pad=.6))
ci_ate = {r: boot(pf[pf.run == r].pos_err ** 2, np.mean) ** .5 for r in runs}; ci_rot = {r: boot(pf[pf.run == r].rot_err, np.mean) for r in runs}
bars(axs[0, 0], "ate_se3_rmse", "ATE (SE(3) fit)", "m", ci=ci_ate, h=0.02 * met.loc["slam", "path_gt"], hl="H1: 2 % of path"); letter(axs[0, 0], "a")
bars(axs[0, 1], "scale_error_pct", "scale error |s - 1|", "%", "{:.0f}", h=5, hl="H1: 5 %"); letter(axs[0, 1], "b")
bars(axs[0, 2], "path_ratio", "path length est / true", "ratio", h=1, hl="metric"); letter(axs[0, 2], "c")
bars(axs[1, 0], "rot_err_mean", "orientation error (mean)", "deg", "{:.1f}", ci=ci_rot); letter(axs[1, 0], "d")
bars(axs[1, 1], "rpe_trans_rmse_1s", "RPE over 1 s", "m"); letter(axs[1, 1], "e")
bars(axs[1, 2], "recon_median_m", "reconstruction median", "m"); letter(axs[1, 2], "f")
fig.text(.5, -.02, "none = no IMU; cons. = consumer-grade IMU noise. Single run per configuration; error bars = bootstrap over 289 frames (autocorrelated: indicative only). H1 (scale < 5 %, ATE < 2 % of the 109 m path) is refuted.", ha="center", fontsize=5.8, color="#444"); save(fig, "fig3_quantitative")

# ---------------------------------------------------------------- Fig 4 ablation
fig = plt.figure(figsize=(7.2, 4.6)); gs = fig.add_gridspec(2, 5, height_ratios=[1.1, 1], hspace=.3, wspace=.25)
for i_, r in enumerate(runs):
    ax = fig.add_subplot(gs[0, i_]); ax.plot(gtp[:, 0], gtp[:, 1], color="#999", lw=.8); t_ = d.runs[r]; ax.plot(t_.p[:, 0], t_.p[:, 1], color=COL[r], lw=1.3); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(f"{LAB[r].replace(' + ', chr(10) + '+ ').replace(', odom', chr(10) + 'odom')}\nATE {t_.m['ate_se3_rmse']:.2f} m  s {t_.m['scale_sim3']:.2f}", fontsize=5.8, color=COL[r])
    if i_ == 0: letter(ax, "a", 0, 1.22)
ax = fig.add_subplot(gs[1, :3])
for r in runs: t_ = d.runs[r]; ax.plot(t_.ts, t_.err, color=COL[r], lw=1.0 if r != "consumer_odom" else 1.6, ls="-" if r != "consumer_odom" else ":", label=LAB[r])
ax.set_xlabel("time (s)"); ax.set_ylabel("position error (m)"); ax.set_ylim(0, 12); ax.legend(frameon=False, ncol=2, fontsize=5.4, loc="upper right"); ax.set_title("error over time"); letter(ax, "b", -.1)
ax = fig.add_subplot(gs[1, 3:]); a_, c_ = met.loc["odom", "ate_se3_rmse"], met.loc["consumer_odom", "ate_se3_rmse"]; ax.bar([0, 1, 2], [a_, c_, met.loc["noimu_odom", "ate_se3_rmse"]], color=[GRN, PUR, "#C9A227"]); ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["clean IMU", "consumer-\ngrade noise", "no IMU"], fontsize=6)
for i_, v in enumerate([a_, c_, met.loc["noimu_odom", "ate_se3_rmse"]]): ax.text(i_, v + .08, f"{v:.3f} m", ha="center", fontsize=6)
ax.set_ylabel("ATE, odom. (m)"); ax.set_ylim(0, 8.5); ax.set_title("IMU noise test: no effect"); callout(ax, (.5, 4.2), (1.0, 7.3), "3.930 vs 3.930 m: noise far below\ndataset accel spikes (p99 36 m/s^2)\n= uninformative about IMU quality", VER); letter(ax, "c", -.14); save(fig, "fig4_ablation")

# ---------------------------------------------------------------- Fig 5 failure analysis
fig = plt.figure(figsize=(7.2, 4.9)); gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=.55, wspace=.4); b1 = b1.copy(); b1["abs_err"] = (b1.scale_ratio - 1).abs()
for i_, (c, lab) in enumerate((("gyro_mean", "mean |yaw rate| (rad/s)"), ("acc_std", "IMU |a| std (m/s^2)"), ("speed_gt", "true speed (m/s)"))):
    ax = fig.add_subplot(gs[0, i_]); rho, p = spearmanr(b1[c], b1.abs_err); bs = [spearmanr(*(lambda ii: (b1[c].values[ii], b1.abs_err.values[ii]))(rng.integers(0, len(b1), len(b1))))[0] for _ in range(600)]; lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    ax.scatter(b1[c], b1.abs_err, s=9, color=BLUE, lw=0); zz = np.polyfit(b1[c], b1.abs_err, 1); xx = np.linspace(b1[c].min(), b1[c].max(), 20); ax.plot(xx, np.polyval(zz, xx), color=INK, lw=.7, ls="--"); ax.set_xlabel(lab); ax.set_ylabel("|scale ratio - 1|"); ptxt = "< 0.01" if p < 0.01 else "= %.2f" % p; ax.set_title(f"rho = {rho:+.2f} [{lo:+.2f}, {hi:+.2f}], p {ptxt}", fontsize=6.5); letter(ax, "abc"[i_])
ax = fig.add_subplot(gs[1, :2]); colr = [VER if (r < .5 or r > 1.3) else BLUE for r in b1.scale_ratio]; ax.bar(b1.batch, b1.scale_ratio, color=colr); ax.axhline(1, color=INK, ls="--", lw=.7); ax.set_xlabel("batch (10 images each)"); ax.set_ylabel("fused / true step length"); ax.set_title("per-batch scale ratio, IMU + loop closure"); letter(ax, "d", -.07)
callout(ax, (0, .30), (4.5, 1.15), "batch 0: start-up\n0.30", VER); callout(ax, (11, .34), (14.5, 1.1), "batch 11: slow turn at the\nloop-closure match, 0.34", VER); callout(ax, (31, 1.65), (24, 1.62), "loop-closure batches 30, 31\n1.46, 1.65", VER)
sg = gs[1, 2].subgridspec(2, 1, hspace=.08)
for j, (bb, tt) in enumerate(((0, 0.9), (31, 56.7))):
    a2 = fig.add_subplot(sg[j]); a2.imshow(d.image(tt)[:, :, ::-1]); a2.axis("off")
    if j == 0: a2.set_title("frames at the batch mid-point", fontsize=6.5); letter(a2, "e", -.1, 1.1)
    a2.text(.03, .08, f"batch {bb}", transform=a2.transAxes, color="w", fontsize=6, bbox=dict(fc="k", alpha=.5, lw=0, pad=1))
fig.text(.5, .01, "32 batches of a single run; Spearman correlations are indicative only (bootstrap 95 % CI in brackets). Causes of the early under-estimate are hypotheses, not isolated.", ha="center", fontsize=5.8, color="#444"); save(fig, "fig5_failure_analysis")

# ---------------------------------------------------------------- Fig 6 reconstruction
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw=dict(wspace=.65, width_ratios=[1, 1.15, 1]))
ax = axs[0]; ax.bar(x - w / 2, 100 * ba.before_p10, w, color=VER); ax.bar(x + w / 2, 100 * ba.after_p10, w, color=BLUE); ax.set_xticks(x); ax.set_xticklabels([f"b{int(b[-4:])}" for b in ba.batch]); ax.set_ylabel("points within 10 cm of reference (%)"); ax.set_title("accuracy, before vs after"); ax.text(.98, .96, "red: before\nblue: after fusion", transform=ax.transAxes, fontsize=5.8, va="top", ha="right"); letter(ax, "a", -.2)
ax = axs[1]; heat = np.load(CACHE / "ref_heat_slam.npy"); ii = rng.choice(len(RX), 60000, replace=False); sc = ax.scatter(RX[ii, 0], RX[ii, 1], c=np.clip(heat[ii], 0, 1.5), cmap=ERR, s=.4, lw=0, vmin=0, vmax=1.5, rasterized=True); ax.plot(gtp[:, 0], gtp[:, 1], color=INK, lw=.7); ax.set_aspect("equal"); ax.set_xlim(-14, 14); ax.set_ylim(-14, 14); ax.set_title("coverage: reference scan coloured by\ndistance to nearest reconstructed point", fontsize=6.5); ax.set_xticks([]); ax.set_yticks([])
cb = fig.colorbar(sc, ax=ax, fraction=.04, pad=.01); cb.set_label("m", fontsize=6, labelpad=1); cb.ax.tick_params(labelsize=5.5); letter(ax, "b", -.0, 1.12)
ax = axs[2]
for r, c, lab in (("slam", BLUE, "IMU + LC"), ("noimu_slam", ORG, "no IMU + LC")):
    z = np.load(CACHE / f"cloud_{r}.npz")["dist"]; s_ = np.sort(z); ax.plot(s_, np.arange(1, len(s_) + 1) / len(s_), color=c, label=lab)
ax.set_xlim(0, 2); ax.axvline(.1, color="#888", lw=.6, ls=":"); ax.text(.11, .05, "10 cm", fontsize=5.8, color="#555"); ax.set_xlabel("distance to reference (m)"); ax.set_ylabel("fraction of display points"); ax.set_title("cumulative distance\n(12 cm voxel subsample)", fontsize=6.5); ax.legend(frameon=False, loc="lower right"); letter(ax, "c", -.22, 1.1)
fig.text(.5, -.03, f"point-weighted evaluation: median {met.loc['slam', 'recon_median_m']:.2f} m (IMU+LC) vs {met.loc['noimu_slam', 'recon_median_m']:.2f} m (no IMU); the voxel-subsample curves weight sparse far points more.", ha="center", fontsize=5.8, color="#444"); save(fig, "fig6_reconstruction")
