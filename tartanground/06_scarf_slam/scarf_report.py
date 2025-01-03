"""ScaRF-SLAM figures (publication style: serif, light background, pdf + png) from scarf_analysis.py outputs.   python3 scarf_report.py [fig_name ...]
Every panel carries its numbers. Provenance: GT depth / poses / reference cloud PROVIDED; 12 m region and class labels DERIVED; predictions ESTIMATED."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "common")); sys.path.insert(0, str(Path(__file__).resolve().parent))
import tg_data as T, tg_geom as G
import scarf_analysis as A
DEL, CACHE, E = A.DEL, A.CACHE, A.E; FIG = DEL / "figures"; FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8, "figure.facecolor": "white", "axes.facecolor": "white",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5, "savefig.dpi": 220, "mathtext.fontset": "dejavuserif"})
C = dict(gt_main="#1f4e79", gt_no_submap_scale="#d9822b", gt_no_scale_opt="#2a7f62", **{"pert_0.1m_1deg": "#7b5ea7", "pert_0.3m_3deg": "#b8608a", "kiss": "#b23a48"}, oracle_gt_depth="#555555")
LAB = {"gt_main": "frame+submap scale", "gt_no_submap_scale": "frame scale only", "gt_no_scale_opt": "no scale opt.", "pert_0.1m_1deg": "GT+noise 0.1 m/1°", "pert_0.3m_3deg": "GT+noise 0.3 m/3°", "kiss": "KISS-ICP", "oracle_gt_depth": "GT-depth oracle"}
EMAX = 0.20                                                         # colour scale of every error heat map: distance to the official reference, 0-20 cm, turbo, clipped
met = pd.read_csv(DEL / "metrics.csv").set_index("run"); kd = pd.read_csv(DEL / "per_keyframe_depth.csv"); sm = pd.read_csv(DEL / "per_submap.csv"); lk = pd.read_csv(DEL / "per_link.csv")
fc = pd.read_csv(DEL / "f_curves.csv"); dbr = pd.read_csv(DEL / "depth_by_range.csv"); cls = pd.read_csv(DEL / "error_by_class.csv") if (DEL / "error_by_class.csv").exists() else None
seq = A.seq; Tcam = A.Tcam; path = A.path; pz = path[:, 2]; ptree = cKDTree(path)

def save(fig, name): fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight"); fig.savefig(FIG / f"{name}.png", bbox_inches="tight"); plt.close(fig); print("wrote", name, flush=True)
def slab(X, half=0.5): i = ptree.query(X, workers=-1)[1]; return np.abs(X[:, 2] - pz[i]) < half
def bev(ax, X, c, s=0.35, order=None, **kw):
    o = np.argsort(-X[:, 2]) if order is None else order; r = ax.scatter(X[o, 1], X[o, 0], c=c[o], s=s, marker=".", linewidths=0, rasterized=True, **kw); ax.set_aspect("equal"); ax.set_xlabel("east y (m)"); ax.set_ylabel("north x (m)"); ax.grid(False); return r
def bev_path(ax): ax.plot(path[:, 1], path[:, 0], "k-", lw=0.6, alpha=0.7)
def rrun(run): return np.load(CACHE / f"recon_{run}.npz")
def sub_pts(run): d = A.submap_sample(run); return d["before"], d["after"], d["idx"], d["scales"], d["rgb"]
def kf_arrays(run, key):
    f = next(E.joinpath(run, "depth").glob(f"depth_{key[:10]}_{key[11:]}*.npz")) if False else None
    return np.load(E / run / "depth" / f"depth_{key}.npz")

def fig1_depth_gallery():
    d = kd[kd.run == "gt_main"].sort_values("absrel").reset_index(drop=True); picks = [("best", d.iloc[0]), ("25th pct", d.iloc[len(d) // 4]), ("median", d.iloc[len(d) // 2]), ("75th pct", d.iloc[3 * len(d) // 4]), ("worst", d.iloc[-1])]
    fig, ax = plt.subplots(len(picks), 4, figsize=(11.5, 2.7 * len(picks)), constrained_layout=True)
    for r, (nm, row) in enumerate(picks):
        k = int(row.frame); z = kf_arrays("gt_main", row.key); p = z["depth"].astype(np.float32) * A.fscale(z); g = A.cv2.resize(seq.depth(k), (504, 504), interpolation=A.cv2.INTER_NEAREST); valid = (g > .3) & (g < A.SKY)
        rgb = A.cv2.cvtColor(A.cv2.resize(seq.image(k), (504, 504)), A.cv2.COLOR_BGR2RGB); err = np.where(valid, np.abs(p - g) / np.maximum(g, .3), np.nan)
        pm = np.where(valid, p, np.nan); gm = np.where(valid, g, np.nan); cm = plt.get_cmap("turbo").copy(); cm.set_bad("#e8e8e8"); em = plt.get_cmap("magma_r").copy(); em.set_bad("#e8e8e8")
        ax[r, 0].imshow(rgb); ax[r, 1].imshow(pm, cmap=cm, vmin=0, vmax=15); im = ax[r, 2].imshow(gm, cmap=cm, vmin=0, vmax=15); ie = ax[r, 3].imshow(err, cmap=em, vmin=0, vmax=0.5)
        ax[r, 0].set_ylabel(f"{nm}\nframe {k}", fontsize=9)
        for c, t in enumerate(["RGB (input)", "DA3-BASE x frame scale", "PROVIDED GT depth", "|pred - GT| / GT"]):
            ax[r, c].set_xticks([]); ax[r, c].set_yticks([]); ax[r, c].grid(False)
            if r == 0: ax[r, c].set_title(t, fontsize=8)
        ax[r, 3].text(0.02, 0.03, f"AbsRel {row.absrel:.3f}  RMSE {row.rmse:.2f} m\n$\\delta<1.25$: {row.delta125:.3f}  sky {100 * row.sky_frac:.0f}%\nframe scale {row.frame_scale:.3f}", transform=ax[r, 3].transAxes, fontsize=7.5, va="bottom", bbox=dict(fc="white", ec="none", alpha=0.85))
    fig.colorbar(im, ax=ax[:, 1:3], shrink=0.5, location="bottom", pad=0.01, aspect=40, label="depth (m), clipped at 15; grey = sky / far field > 100 m (masked)"); fig.colorbar(ie, ax=ax[:, 3], shrink=0.5, location="bottom", pad=0.01, aspect=20, label="relative error, clipped at 0.5")
    save(fig, "fig1_depth_gallery")

def fig2_depth_stats():
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.1)); d = kd[kd.run == "gt_main"]; mm = met.loc["gt_main"]
    ax[0].plot(d.t, d.absrel_raw, color="#999", lw=1, label=f"raw DA3 (mean {d.absrel_raw.mean():.3f})"); ax[0].plot(d.t, d.absrel, color=C["gt_main"], lw=1.2, label=f"x frame scale (mean {d.absrel.mean():.3f})"); ax[0].plot(d.t, d.absrel_medaligned, color=C["gt_no_submap_scale"], lw=1, label=f"median-aligned (mean {d.absrel_medaligned.mean():.3f})")
    ax[0].set_xlabel("time (s)"); ax[0].set_ylabel("AbsRel per keyframe"); ax[0].legend(frameon=False); ax[0].set_title("(a) depth error along the trajectory")
    b = dbr[dbr.run == "gt_main"]; lab = [f"{int(a)}-{int(c)}" for a, c in zip(b.range_lo_m, b.range_hi_m)]; ax[1].bar(range(len(b)), b.absrel, color=C["gt_main"]); ax[1].set_xticks(range(len(b))); ax[1].set_xticklabels(lab, fontsize=7)
    [ax[1].text(i, v, f"{n / 1e6:.1f}M", ha="center", va="bottom", fontsize=6.5) for i, (v, n) in enumerate(zip(b.absrel, b.n))]; ax[1].set_xlabel("GT depth bin (m); label = pixels"); ax[1].set_ylabel("AbsRel"); ax[1].set_title("(b) error grows with range")
    ax[2].scatter(d.scale_oracle, d.frame_scale, s=8, c=C["gt_main"]); lo, hi = 0.8, 1.5; ax[2].plot([lo, hi], [lo, hi], "k--", lw=0.7, label="frame scale = oracle"); ax[2].axhline(1, color="#999", lw=0.7); ax[2].set_xlabel("oracle scale (median GT/pred)"); ax[2].set_ylabel("frame scale applied by ScaRF")
    imp = float(np.mean(np.abs(d.frame_scale - d.scale_oracle) < np.abs(1 - d.scale_oracle))); rho = spearmanr(d.scale_oracle, d.frame_scale)[0]; ax[2].set_title(f"(c) frame scale vs oracle: Spearman {rho:.2f}"); ax[2].legend(frameon=False, loc="upper left")
    ax[2].text(0.97, 0.05, f"closer to oracle than scale 1\nin {100 * imp:.0f}% of keyframes", transform=ax[2].transAxes, ha="right", fontsize=7.5)
    for r in ("gt_main", "gt_no_submap_scale", "gt_no_scale_opt"): ax[3].hist(kd[kd.run == r].absrel, bins=np.linspace(0, 0.5, 26), histtype="step", color=C[r], lw=1.4, label=f"{LAB[r]}: {kd[kd.run == r].absrel.mean():.3f}")
    ax[3].set_xlabel("AbsRel per keyframe"); ax[3].set_ylabel("keyframes"); ax[3].legend(frameon=False); ax[3].set_title("(d) depth error with scale steps on/off*"); fig.text(0.72, -0.04, "*frame scale is the only stage that rescales depth maps; with it off AbsRel = raw DA3.", fontsize=7)
    fig.tight_layout(); save(fig, "fig2_depth_stats")

def fig3_submaps_before_after():
    d_ = A.submap_sample("gt_main"); B, Aft, idx, eb, ea = d_["before"], d_["after"], d_["idx"], d_["eb"], d_["ea"]; near = np.ones(len(B), bool); sel = np.ones(len(B), bool)
    rng = np.random.default_rng(1); ii = np.flatnonzero(sel); ii = rng.choice(ii, min(len(ii), 600_000), replace=False); cyc = plt.get_cmap("tab20")(idx[ii] % 20)
    fig, ax = plt.subplots(2, 2, figsize=(11, 9.4))
    for c, (P, e, tt) in enumerate(((B, eb, "BEFORE submap scale correction"), (Aft, ea, "AFTER submap scale correction"))):
        bev(ax[0, c], P[ii], cyc, order=np.arange(len(ii))); bev_path(ax[0, c]); ax[0, c].set_title(f"{tt}\ncolour = submap id (20 hues cycle), top-down, all heights")
        r = bev(ax[1, c], P[ii], np.clip(e[ii], 0, EMAX), cmap="turbo", vmin=0, vmax=EMAX, order=np.argsort(e[ii])); bev_path(ax[1, c]); ax[1, c].set_title(f"distance to reference: median {np.nanmedian(e) * 100:.2f} cm, mean {np.nanmean(e) * 100:.1f} cm", fontsize=9)
    fig.colorbar(r, ax=ax[1, :], shrink=0.6, label="distance to reference (m), turbo, clipped at 0.20"); fig.suptitle("Submaps of the GT-pose run (unfiltered every-8th-point dumps, <= 30k per submap, <= 12 m); scale step = per-submap scale about its anchor camera", y=0.99, fontsize=9.5); save(fig, "fig3_submaps_before_after")

def fig4_scale_ledger():
    d = sm[sm.run == "gt_main"]; fig, ax = plt.subplots(1, 4, figsize=(15, 3.4)); x = d.submap.values
    ax[0].bar(x - 0.2, d.scale_applied - 1, 0.4, color=C["gt_main"], label="applied by ScaRF"); ax[0].bar(x + 0.2, d.scale_oracle - 1, 0.4, color="#cc9a2e", label="oracle (best vs reference)"); ax[0].axhline(0, color="k", lw=0.6); ax[0].set_xlabel("submap"); ax[0].set_ylabel("scale - 1"); ax[0].legend(frameon=False); ax[0].set_title("(a) per-submap scale")
    rho, p = spearmanr(d.scale_applied, d.scale_oracle); ax[1].scatter(d.scale_oracle, d.scale_applied, c=C["gt_main"], s=18); ax[1].plot([.85, 1.2], [.85, 1.2], "k--", lw=.7); ax[1].set_xlabel("oracle scale"); ax[1].set_ylabel("applied scale"); ax[1].set_title(f"(b) Spearman {rho:.2f} (p = {p:.3f}, n = 29)")
    dm = (d.med_err_after - d.med_err_before) * 100; ax[2].bar(x, dm, color=np.where(dm < 0, "#2a7f62", "#b23a48")); ax[2].axhline(0, color="k", lw=.6); ax[2].set_xlabel("submap"); ax[2].set_ylabel("median error after - before (cm)"); ax[2].set_title(f"(c) improved {int((dm < 0).sum())}/29, worsened {int((dm > 0).sum())}/29; net {np.median(dm):+.2f} cm (median)")
    ax[3].scatter(d.med_err_at1_sub * 100, d.med_err_oracle_sub * 100, c="#cc9a2e", s=16, label="oracle scale"); ax[3].scatter(d.med_err_at1_sub * 100, d.med_err_after * 100, c=C["gt_main"], s=16, label="applied scale"); m = max(d.med_err_at1_sub.max(), d.med_err_after.max()) * 100; ax[3].plot([0, m], [0, m], "k--", lw=.7)
    ax[3].set_xlabel("median error at scale 1 (cm)"); ax[3].set_ylabel("median error (cm)"); ax[3].legend(frameon=False); ax[3].set_title(f"(d) headroom: oracle {d.med_err_oracle_sub.mean() * 100:.2f} vs 1.0 {d.med_err_at1_sub.mean() * 100:.2f} cm"); fig.tight_layout(); save(fig, "fig4_scale_ledger")

def fig5_covisibility():
    P = np.loadtxt(E / "gt_main/recon/gt/poses_da.txt"); fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw=dict(width_ratios=[1.35, 1]))
    anc = {}; keys = list(np.load(E / "gt_main/submaps.npz")["submap_keys"])
    for j, k in enumerate(keys): anc[k] = P[np.argmin(np.abs(P[:, 0] - A.key_t(k))), 1:4]
    ax[0].plot(path[:, 1], path[:, 0], color="#bbb", lw=3, zorder=1, label="GT trajectory (input, never changed)")
    for _, r in lk.iterrows(): a, b = anc[r.submap_a], anc[r.submap_b]; ax[0].plot([a[1], b[1]], [a[0], b[0]], color="#b23a48" if abs(r.t_b - r.t_a) > 4 else "#1f4e79", lw=0.6 + r.inliers_total / 120, alpha=0.8, zorder=2)
    a = np.array([anc[k] for k in keys]); sc = ax[0].scatter(a[:, 1], a[:, 0], c=np.load(E / "gt_main/submaps.npz")["scales"], cmap="coolwarm", vmin=0.85, vmax=1.15, s=55, edgecolor="k", linewidth=.5, zorder=3); fig.colorbar(sc, ax=ax[0], shrink=0.7, label="submap scale")
    [ax[0].text(a[j, 1], a[j, 0], f" {j}", fontsize=6.5) for j in range(len(a))]; ax[0].set_aspect("equal"); ax[0].set_xlabel("east y (m)"); ax[0].set_ylabel("north x (m)"); ax[0].grid(False)
    far = lk[(lk.t_b - lk.t_a) > 4]; ax[0].set_title(f"Covisibility graph that replaces loop closure (file mode, use_slam = false)\n{len(lk)} submap links ({len(far)} between submaps > 4 s apart, red), width ~ matched inliers")
    ax[1].bar(range(len(lk)), lk.inliers_total, color=np.where((lk.t_b - lk.t_a) > 4, "#b23a48", "#1f4e79")); ax[1].set_xlabel("submap link (time order)"); ax[1].set_ylabel("inlier matches summed over frame pairs (SuperPoint+LightGlue)")
    ax[1].set_title(f"{int(lk.n_frame_pairs.sum())} frame pairs matched; min inliers {int(lk.inliers_max.min())}, max {int(lk.inliers_total.max())}"); fig.tight_layout(); save(fig, "fig5_covisibility")

def fig6_error_heatmap():
    r = rrun("gt_main"); X, e = r["xyz"], r["err"].astype(np.float32); m = met.loc["gt_main"]; fig, ax = plt.subplots(1, 3, figsize=(16, 5.4), gridspec_kw=dict(width_ratios=[1.15, 1.1, 0.8])); s1 = slab(X, 1.0); sel = np.flatnonzero(s1)
    im = bev(ax[0], X[sel], np.clip(e[sel], 0, EMAX), cmap="turbo", vmin=0, vmax=EMAX, order=np.argsort(e[sel])); bev_path(ax[0]); ax[0].set_title("(a) accuracy heat map, top-down, all heights")
    sel2 = np.random.default_rng(2).choice(len(X), 600_000, replace=False); bev(ax[1], X[sel2], np.clip(e[sel2], 0, EMAX), cmap="turbo", vmin=0, vmax=EMAX); bev_path(ax[1]); ax[1].set_title("(b) top-down, all heights (highest point on top)")
    fig.colorbar(im, ax=ax[:2], shrink=0.7, pad=0.01, label="distance to official reference (m); turbo, clipped at 0.20 m")
    ee = np.sort(e); ax[2].plot(ee, np.arange(1, len(ee) + 1) / len(ee), color=C["gt_main"]); [ax[2].axvline(t, color="#999", lw=.6, ls=":") for t in (.03, .05, .10)]; ax[2].set_xlim(0, .3); ax[2].set_xlabel("distance to reference (m)"); ax[2].set_ylabel("fraction of recon points (= precision at that threshold)")
    ax[2].set_title("(c) accuracy CDF"); ax[2].text(0.97, 0.05, f"P@3/5/10 cm = {m.precision_3cm:.3f} / {m.precision_5cm:.3f} / {m.precision_10cm:.3f}\nmedian {m.accuracy_median_m * 100:.1f} cm, mean {m.accuracy_mean_m * 100:.1f} cm\n(2.5 M of {int(m.n_recon / 1e6)} M points shown)", transform=ax[2].transAxes, ha="right", fontsize=8); save(fig, "fig6_reconstruction_error_heatmap")

def fig7_final_vs_gt():
    ref = A.ref_data(); r = rrun("gt_main"); X = r["xyz"]; m = met.loc["gt_main"]; fig, ax = plt.subplots(2, 3, figsize=(15, 9.2)); sr = np.flatnonzero(slab(ref["xyz"], 1.0)); sx = np.flatnonzero(slab(X, 1.0))
    bev(ax[0, 0], ref["xyz"][sr], ref["rgb"][sr] / 255.0 * 0.8, s=0.6); ax[0, 0].set_title("(a) OFFICIAL reference (observable region), slice $\\pm$1 m"); bev(ax[0, 1], X[sx], np.ones((len(sx), 3)) * 0.0 + 0.5, s=0.3)
    ax[0, 1].cla(); import open3d as o3d
    sub = np.load(E / "gt_main/submaps.npz"); Xs = sub["pts_after"].astype(np.float64); cs = sub["colors"] / 255.0; ss = np.flatnonzero(A.cKDTree(path).query(Xs, workers=-1)[0] <= 12)
    ss = ss[slab(Xs[ss], 1.0)]; bev(ax[0, 1], Xs[ss], cs[ss] * 0.8, s=0.6); ax[0, 1].set_xlim(ax[0, 0].get_xlim()); ax[0, 1].set_ylim(ax[0, 0].get_ylim()); ax[0, 1].set_title("(b) ScaRF reconstruction (colour = DA3 input RGB), same slice")
    vis, dC = r["vis"], r["dC"].astype(np.float32); Xr = ref["xyz"]; ii = np.flatnonzero(slab(Xr))[::2]; col = np.where(vis[ii, None], plt.get_cmap("turbo")(np.clip(dC[ii] / EMAX, 0, 1))[:, :3], np.array([[0.78, 0.78, 0.78]])); o = np.argsort(vis[ii])
    bev(ax[0, 2], Xr[ii], col, order=o, s=0.3); bev_path(ax[0, 2]); ax[0, 2].set_title(f"(c) completeness: reference -> recon distance\nviewed region {100 * m.viewed_frac:.0f}% of reference (grey = never in view)")
    sm_ = plt.cm.ScalarMappable(norm=Normalize(0, EMAX), cmap="turbo"); fig.colorbar(sm_, ax=ax[0, 2], shrink=0.6, label="distance (m), clipped at 0.20")
    for run in ("gt_main", "oracle_gt_depth"):
        c = fc[fc.run == run]; ax[1, 0].plot(c.thr_m * 100, c.precision, color=C[run], ls="-" if run == "gt_main" else "--", label=f"{LAB[run]} precision"); ax[1, 0].plot(c.thr_m * 100, c.recall_whole, color=C[run], ls=":" if run == "gt_main" else "-.", label=f"{LAB[run]} recall (whole)"); ax[1, 0].plot(c.thr_m * 100, c.recall_viewed, color=C[run], lw=2.2 if run == "gt_main" else 1, alpha=.5 if run != "gt_main" else 1, label=f"{LAB[run]} recall (viewed)")
    [ax[1, 0].axvline(t, color="#999", lw=.6, ls=":") for t in (3, 5, 10)]; ax[1, 0].set_xlabel("threshold (cm)"); ax[1, 0].set_ylabel("fraction"); ax[1, 0].legend(frameon=False, fontsize=6.5); ax[1, 0].set_title("(d) precision / recall vs threshold")
    cols = ["f1_3cm", "f1_5cm", "f1_10cm"]; w = 0.27
    for i, (run, hat) in enumerate((("gt_main", ""), ("oracle_gt_depth", ""))):
        pass
    xx = np.arange(3); ax[1, 1].bar(xx - 0.27, [met.loc["gt_main", c] for c in cols], .27, color=C["gt_main"], label="ScaRF, whole region"); ax[1, 1].bar(xx, [met.loc["gt_main", c + "_viewed"] for c in cols], .27, color="#6fa3d6", label="ScaRF, viewed region")
    ax[1, 1].bar(xx + 0.27, [met.loc["oracle_gt_depth", c + "_viewed"] for c in cols], .27, color="#999", label="GT-depth oracle, viewed")
    for i, c in enumerate(cols): [ax[1, 1].text(i + dx, met.loc["gt_main" if k < 2 else "oracle_gt_depth", c + ("" if k == 0 else "_viewed")] + .01, f"{met.loc['gt_main' if k < 2 else 'oracle_gt_depth', c + ('' if k == 0 else '_viewed')]:.2f}", ha="center", fontsize=7) for k, dx in enumerate((-.27, 0, .27))]
    ax[1, 1].set_xticks(xx); ax[1, 1].set_xticklabels(["F1@3 cm", "F1@5 cm", "F1@10 cm"]); ax[1, 1].legend(frameon=False, loc="upper left", ncol=1, fontsize=7); ax[1, 1].set_ylim(0, 1.25); ax[1, 1].set_title("(e) F-score: coverage vs fidelity")
    ax[1, 2].axis("off"); rows = [("accuracy mean / median", f"{m.accuracy_mean_m:.3f} / {m.accuracy_median_m:.3f} m"), ("completeness whole", f"{m.completeness_mean_m:.3f} / {m.completeness_median_m:.3f} m"), ("completeness viewed", f"{m.completeness_mean_m_viewed:.3f} / {m.completeness_median_m_viewed:.3f} m"),
                                   ("Chamfer-L1 whole / viewed", f"{m.chamfer_l1_m:.3f} / {m.chamfer_l1_m_viewed:.3f} m"), ("Chamfer-L1 median-based", f"{m.chamfer_l1_median_m:.3f} / {m.chamfer_l1_median_m_viewed:.3f} m"), ("recon points (<= 12 m)", f"{int(m.n_recon):,}"), ("reference points whole / viewed", f"{int(m.n_ref_whole):,} / {int(m.n_ref_viewed):,}"),
                                   ("oracle GT-depth P@3 / F1@5 viewed", f"{met.loc['oracle_gt_depth', 'precision_3cm']:.3f} / {met.loc['oracle_gt_depth', 'f1_5cm_viewed']:.3f}")]
    ax[1, 2].table(cellText=rows, colLabels=["GT-pose run, official reference", "value"], loc="center", cellLoc="left", colWidths=[.62, .38]).scale(1, 1.6); ax[1, 2].set_title("(f) numbers"); fig.tight_layout(); save(fig, "fig7_final_vs_reference")

def fig8_scale_ablation():
    runs = ["gt_main", "gt_no_submap_scale", "gt_no_scale_opt"]; fig, ax = plt.subplots(1, 4, figsize=(15.5, 3.6)); xx = np.arange(3); w = 0.26
    for i, r in enumerate(runs):
        v = [met.loc[r, f"f1_{t}cm_viewed"] for t in (3, 5, 10)]; ax[0].bar(xx + (i - 1) * w, v, w, color=C[r], label=LAB[r]); [ax[0].text(x + (i - 1) * w, y + .008, f"{y:.3f}", ha="center", fontsize=6.3, rotation=90) for x, y in zip(xx, v)]
    ax[0].set_xticks(xx); ax[0].set_xticklabels(["F1@3", "F1@5", "F1@10"]); ax[0].set_ylim(0, 1); ax[0].legend(frameon=False, fontsize=7, loc="upper left"); ax[0].set_title("(a) F-score, viewed region (GT poses)")
    for i, r in enumerate(runs):
        v = [met.loc[r, f"precision_{t}cm"] for t in (3, 5, 10)]; ax[1].bar(xx + (i - 1) * w, v, w, color=C[r]); [ax[1].text(x + (i - 1) * w, y + .008, f"{y:.3f}", ha="center", fontsize=6.3, rotation=90) for x, y in zip(xx, v)]
    ax[1].set_xticks(xx); ax[1].set_xticklabels(["P@3", "P@5", "P@10"]); ax[1].set_ylim(0, 1.05); ax[1].set_title("(b) precision (accuracy) at three thresholds")
    for r in runs: c = fc[fc.run == r]; ax[2].plot(c.thr_m * 100, c.precision, color=C[r], label=LAB[r])
    ax[2].set_xlim(0, 20); ax[2].set_xlabel("threshold (cm)"); ax[2].set_ylabel("precision"); ax[2].set_title("(c) precision vs threshold (curves nearly coincide)")
    ts = ["t_da3_s", "t_featmatch_s", "t_frame_scale_s", "t_submap_scale_s", "t_fusion_s"]; cc = ["#6fa3d6", "#cc9a2e", "#2a7f62", "#b23a48", "#999"]; bot = np.zeros(3)
    for t, c_ in zip(ts, cc): v = np.array([met.loc[r, t] for r in runs]); ax[3].bar(range(3), v, bottom=bot, color=c_, label=t[2:-2]); bot += v
    ax[3].set_xticks(range(3)); ax[3].set_xticklabels(["frame+submap", "frame only", "none"]); ax[3].set_ylabel("time in stage (s), shared GPU"); ax[3].legend(frameon=False, fontsize=7); ax[3].set_title("(d) cost of the scale steps")
    fig.tight_layout(); save(fig, "fig8_scale_ablation")

def fig9_pose_source():
    runs = ["gt_main", "pert_0.1m_1deg", "pert_0.3m_3deg", "kiss"]; ate = [met.loc[r, "ate_sim3_m"] for r in runs]; fig, ax = plt.subplots(1, 4, figsize=(15.5, 3.6)); xs = np.arange(4); xl = [f"{n}\nATE {a:.2f} m" for n, a in zip(["GT poses", "GT+noise\n0.1 m/1°", "GT+noise\n0.3 m/3°", "KISS-ICP"], ate)]
    for t, c_ in zip((3, 5, 10), ("#6fa3d6", "#1f4e79", "#0c2740")): ax[0].plot(xs, [met.loc[r, f"f1_{t}cm_viewed"] for r in runs], "o-", color=c_, label=f"F1@{t} cm viewed"); ax[0].plot(xs, [met.loc[r, f"f1_{t}cm"] for r in runs], "s--", color=c_, alpha=.5, ms=3, lw=.8)
    ax[0].set_xticks(xs); ax[0].set_xticklabels(xl, fontsize=6.5); ax[0].set_ylabel("F1"); ax[0].legend(frameon=False, fontsize=7); ax[0].set_title("(a) F1 vs pose source (dashed = whole region)")
    ax[1].plot(xs, [met.loc[r, "precision_5cm"] for r in runs], "o-", color="#b23a48", label="precision@5"); ax[1].plot(xs, [met.loc[r, "recall_5cm_viewed"] for r in runs], "o-", color="#2a7f62", label="recall@5 (viewed)"); ax[1].plot(xs, [met.loc[r, "recall_5cm"] for r in runs], "s--", color="#2a7f62", alpha=.5, ms=3, label="recall@5 (whole)")
    ax[1].set_xticks(xs); ax[1].set_xticklabels(xl, fontsize=6.5); ax[1].legend(frameon=False, fontsize=7); ax[1].set_title("(b) noise costs precision, not recall")
    floor = met.loc["gt_main", "accuracy_median_m"] * 100; inc = [met.loc[r, "accuracy_median_m"] * 100 - floor for r in runs]; ax[2].bar(xs, [floor] * 4, color="#6fa3d6", label=f"mapping floor (GT poses): {floor:.1f} cm"); ax[2].bar(xs, inc, bottom=floor, color="#b23a48", label="added by the pose source")
    [ax[2].text(i, floor + v + .5, f"{floor + v:.1f}", ha="center", fontsize=7) for i, v in enumerate(inc)]; ax[2].set_xticks(xs); ax[2].set_xticklabels(xl, fontsize=6.5); ax[2].set_ylabel("median accuracy (cm)"); ax[2].legend(frameon=False, fontsize=7, loc="upper left"); ax[2].set_title("(c) mapping vs tracking error (H3)")
    ax[3].bar(xs, [met.loc[r, "submap_scale_std"] for r in runs], color=[C[r] for r in runs]); [ax[3].text(i, met.loc[r, "submap_scale_std"] + .004, f"{met.loc[r, 'submap_scale_std']:.3f}", ha="center", fontsize=7) for i, r in enumerate(runs)]
    ax[3].set_xticks(xs); ax[3].set_xticklabels(xl, fontsize=6.5); ax[3].set_ylabel("std of submap scales"); ax[3].set_title("(d) scale step absorbs pose error as scale"); fig.tight_layout(); save(fig, "fig9_pose_source")

def fig10_failure_cases():
    fig, ax = plt.subplots(2, 3, figsize=(15, 9)); d = kd[kd.run == "gt_main"].sort_values("absrel", ascending=False).head(10)
    ax[0, 0].barh(range(10), d.absrel[::-1], color="#b23a48"); ax[0, 0].set_yticks(range(10)); ax[0, 0].set_yticklabels([f"frame {int(f)} (t {t:.1f} s)" for f, t in zip(d.frame[::-1], d.t[::-1])], fontsize=7); ax[0, 0].set_xlabel("AbsRel (frame-scaled)"); ax[0, 0].set_title(f"(a) 10 worst depth keyframes (mean over all {kd[kd.run == 'gt_main'].absrel.mean():.3f})")
    if cls is not None:
        c = cls.sort_values("accuracy_median_m", ascending=True).tail(12); ax[0, 1].barh(range(len(c)), c.accuracy_median_m * 100, color="#cc9a2e", label="median accuracy (cm)"); ax[0, 1].set_yticks(range(len(c))); ax[0, 1].set_yticklabels([f"{n} ({v / 1e3:.0f}k)" for n, v in zip(c.name, c.n_ref_viewed)], fontsize=7)
        ax[0, 1].set_xlabel("median recon->reference distance (cm)"); ax[0, 1].set_title("(b) accuracy by semantic class (DERIVED label transfer; viewed ref. pts)")
    r = rrun("gt_main"); X, e = r["xyz"], r["err"].astype(np.float32); gx, gy = np.floor(X[:, 0] / 2).astype(int), np.floor(X[:, 1] / 2).astype(int); df = pd.DataFrame(dict(gx=gx, gy=gy, e=e)); g = df.groupby(["gx", "gy"]).e.agg(["median", "count"]).reset_index(); g = g[g["count"] > 1500].sort_values("median", ascending=False)
    sel = np.flatnonzero(slab(X))[::3]; bev(ax[0, 2], X[sel], np.clip(e[sel], 0, EMAX), cmap="turbo", vmin=0, vmax=EMAX, order=np.argsort(e[sel])); bev_path(ax[0, 2])
    for i, (_, rr) in enumerate(g.head(5).iterrows()): ax[0, 2].add_patch(plt.Rectangle((rr.gy * 2, rr.gx * 2), 2, 2, fill=False, ec="k", lw=1.4)); ax[0, 2].text(rr.gy * 2 + 1, rr.gx * 2 + 1, str(i + 1), ha="center", va="center", fontsize=8, weight="bold", bbox=dict(fc="w", ec="none", alpha=.7))
    ax[0, 2].set_title("(c) worst 2 m cells by median error: " + ", ".join(f"#{i + 1} {x * 100:.0f} cm" for i, x in enumerate(g.head(5)["median"])), fontsize=8)
    k = met.loc["kiss"]; Pk = A.load_poses("kiss"); _, ids, Tm = Pk; al = A.sim3_align(Tm, ids); pe = A.apply(Tm[:, :3, 3], al); err = np.linalg.norm(pe - path[ids], axis=1); ax[1, 0].plot(seq.t[ids], err, color=C["kiss"], label="KISS-ICP (after Sim(3) alignment)")
    for rn in ("pert_0.3m_3deg", "pert_0.1m_1deg"):
        _, i2, T2 = A.load_poses(rn); a2 = A.sim3_align(T2, i2); ax[1, 0].plot(seq.t[i2], np.linalg.norm(A.apply(T2[:, :3, 3], a2) - path[i2], axis=1), color=C[rn], lw=.7, label=LAB[rn])
    ax[1, 0].set_xlabel("time (s)"); ax[1, 0].set_ylabel("position error of the pose input (m)"); ax[1, 0].legend(frameon=False); ax[1, 0].set_title(f"(d) pose-source error: KISS ATE {k.ate_sim3_m:.2f} m, path x{k.path_ratio:.2f}, scale {k.sim3_scale:.2f}")
    rk = rrun("kiss"); Xk, ek = rk["xyz"], rk["err"].astype(np.float32); sel = np.flatnonzero(slab(Xk))[::3]; bev(ax[1, 1], Xk[sel], np.clip(ek[sel], 0, EMAX), cmap="turbo", vmin=0, vmax=EMAX, order=np.argsort(ek[sel])); bev_path(ax[1, 1])
    ax[1, 1].set_title(f"(e) KISS-pose run: precision@5 cm {k.precision_5cm:.3f} (GT poses {met.loc['gt_main', 'precision_5cm']:.3f}), median err {k.accuracy_median_m * 100:.1f} cm")
    d2 = sm[sm.run == "gt_main"]; dm = (d2.med_err_after - d2.med_err_before) * 100; ax[1, 2].scatter(d2.scale_applied, dm, c=np.where(dm > 0, "#b23a48", "#2a7f62"), s=22); ax[1, 2].axhline(0, color="k", lw=.6); ax[1, 2].axvline(1, color="#999", lw=.6)
    for _, rr in d2.iloc[np.argsort(-dm.values)[:3]].iterrows(): ax[1, 2].annotate(f"submap {int(rr.submap)}", (rr.scale_applied, (rr.med_err_after - rr.med_err_before) * 100), fontsize=7, xytext=(4, 3), textcoords="offset points")
    ax[1, 2].set_xlabel("scale applied to the submap"); ax[1, 2].set_ylabel("median error change after scale step (cm)"); ax[1, 2].set_title(f"(f) scale-step failures: {int((dm > 0).sum())}/29 submaps got worse (max {dm.max():+.2f} cm)"); fig.tight_layout(); save(fig, "fig10_failure_cases")

def verdicts():
    g = met.loc["gt_main"]; n = met.loc["gt_no_submap_scale"]; z = met.loc["gt_no_scale_opt"]; out = {}
    d1, d2 = g.f1_5cm_viewed - n.f1_5cm_viewed, g.f1_5cm_viewed - z.f1_5cm_viewed
    out["H1"] = ("REFUTED" if (d1 < 0.01 and d2 < 0.01) and (d1 <= 0 or d2 <= 0) else ("SUPPORTED" if d1 >= 0.01 and d2 >= 0.01 else "INCONCLUSIVE"), d1, d2)
    ps = ["gt_main", "pert_0.1m_1deg", "pert_0.3m_3deg", "kiss"]; mono = {}
    for k in ("f1_3cm_viewed", "f1_5cm_viewed", "f1_10cm_viewed", "f1_3cm", "f1_5cm", "f1_10cm"): v = [met.loc[r_, k] for r_ in ps]; mono[k] = all(np.diff(v) < 0)
    out["H2"] = ("SUPPORTED" if mono["f1_5cm_viewed"] else "REFUTED", mono, spearmanr([met.loc[r_, "ate_sim3_m"] for r_ in ps], [met.loc[r_, "f1_5cm_viewed"] for r_ in ps])[0])
    fl = g.accuracy_median_m; inc = {r_: met.loc[r_, "accuracy_median_m"] - fl for r_ in ps[1:]}; fi = {r_: g.f1_5cm_viewed - met.loc[r_, "f1_5cm_viewed"] for r_ in ps[1:]}
    out["H3"] = (inc, fl, fi, {r_: inc[r_] > fl for r_ in inc}); d = sm[sm.run == "gt_main"]; rho, p = spearmanr(d.scale_applied, d.scale_oracle); out["H4"] = (rho, p, int((d.med_err_after < d.med_err_before).sum()), float(np.median((d.med_err_after - d.med_err_before) * 100)))
    return out

def write_evaluation():
    V_ = verdicts(); g = met.loc["gt_main"]; n_ = met.loc["gt_no_submap_scale"]; z = met.loc["gt_no_scale_opt"]; o = met.loc["oracle_gt_depth"]; k = met.loc["kiss"]; p1 = met.loc["pert_0.1m_1deg"]; p3 = met.loc["pert_0.3m_3deg"]; dg = kd[kd.run == "gt_main"]
    cl = cls.sort_values("accuracy_median_m", ascending=False) if cls is not None else None; rs = {r_: met.loc[r_] for r_ in met.index}
    def row(r_, extra=""): x = met.loc[r_]; return f"| {r_} | {x.ate_sim3_m:.3f} | {x.precision_3cm:.3f} / {x.precision_5cm:.3f} / {x.precision_10cm:.3f} | {x.recall_3cm_viewed:.3f} / {x.recall_5cm_viewed:.3f} / {x.recall_10cm_viewed:.3f} | {x.f1_3cm_viewed:.3f} / {x.f1_5cm_viewed:.3f} / {x.f1_10cm_viewed:.3f} | {x.f1_3cm:.3f} / {x.f1_5cm:.3f} / {x.f1_10cm:.3f} | {x.accuracy_median_m * 100:.1f} / {x.accuracy_mean_m * 100:.1f} | {x.chamfer_l1_m:.3f} / {x.chamfer_l1_m_viewed:.3f} |"
    rec = "\n".join(row(r_) for r_ in ["gt_main", "gt_no_submap_scale", "gt_no_scale_opt", "pert_0.1m_1deg", "pert_0.3m_3deg", "kiss"]); ro = f"| oracle_gt_depth (not a method) | 0 | {o.precision_3cm:.3f} / {o.precision_5cm:.3f} / {o.precision_10cm:.3f} | {o.recall_3cm_viewed:.3f} / {o.recall_5cm_viewed:.3f} / {o.recall_10cm_viewed:.3f} | {o.f1_3cm_viewed:.3f} / {o.f1_5cm_viewed:.3f} / {o.f1_10cm_viewed:.3f} | {o.f1_3cm:.3f} / {o.f1_5cm:.3f} / {o.f1_10cm:.3f} | {o.accuracy_median_m * 100:.1f} / {o.accuracy_mean_m * 100:.1f} | {o.chamfer_l1_m:.3f} / {o.chamfer_l1_m_viewed:.3f} |"
    run_tab = "\n".join(f"| {r_} | {met.loc[r_, 'run_time_s']:.0f} | {met.loc[r_, 't_da3_s']:.1f} | {met.loc[r_, 't_featmatch_s']:.1f} | {met.loc[r_, 't_frame_scale_s']:.1f} | {met.loc[r_, 't_submap_scale_s']:.1f} | {met.loc[r_, 't_fusion_s']:.1f} | {met.loc[r_, 'peak_gpu_allocated_mib']:.0f} / {met.loc[r_, 'peak_gpu_reserved_mib']:.0f} |" for r_ in ["gt_main", "gt_no_submap_scale", "gt_no_scale_opt", "pert_0.1m_1deg", "pert_0.3m_3deg", "kiss"])
    dep_tab = "\n".join(f"| {r_} | {met.loc[r_, 'depth_absrel_raw_mean']:.3f} | {met.loc[r_, 'depth_absrel_mean']:.3f} | {met.loc[r_, 'depth_absrel_medaligned_mean']:.3f} | {met.loc[r_, 'depth_absrel_near12_mean']:.3f} | {met.loc[r_, 'depth_rmse_mean_m']:.2f} | {met.loc[r_, 'depth_delta125_mean']:.3f} | {met.loc[r_, 'submap_scale_std']:.3f} |" for r_ in ["gt_main", "gt_no_submap_scale", "gt_no_scale_opt", "pert_0.1m_1deg", "pert_0.3m_3deg", "kiss"])
    b = dbr[dbr.run == "gt_main"]; rng_tab = " | ".join(f"{int(a)}-{int(c)} m: {v:.3f}" for a, c, v in zip(b.range_lo_m, b.range_hi_m, b.absrel)); worst = dg.sort_values("absrel", ascending=False).head(3)
    d1, d2 = V_["H1"][1], V_["H1"][2]; h2 = V_["H2"]; inc, fl, fi, dom = V_["H3"]; rho, pv, nimp, medd = V_["H4"]; sub = sm[sm.run == "gt_main"]; fs_imp = float(np.mean(np.abs(dg.frame_scale - dg.scale_oracle) < np.abs(1 - dg.scale_oracle))); rho_f = spearmanr(dg.scale_oracle, dg.frame_scale)[0]
    mono_txt = ", ".join(f"{k_.replace('_', ' ')} {'monotone' if v else 'NOT monotone'}" for k_, v in h2[1].items())
    md = f"""# ScaRF-SLAM on TartanGround P0000: evaluation

## 1. Objective
ScaRF-SLAM (github.com/ori-drs/ScaRF-SLAM) decouples robust camera tracking from learned dense mapping (Depth-Anything-3, DA3) and enforces geometric (scale) consistency between reconstruction submaps. This experiment asks, on one TartanGround trajectory and against the dataset's **official** reference geometry, (i) how accurate the dense map and the DA3 depth are, (ii) whether the two scale-consistency steps (frame scale, submap scale) improve the map, and (iii) how much of the map error is mapping error and how much is inherited from the pose source.

## 2. Protocol
- **Data**: P0000 (omnidirectional wheeled robot, environment HQWesternSaloon: an outdoor western street with sand, wooden buildings and porches), 589 frames at 10 Hz; every 4th frame is a keyframe (146 keyframes, sec_skip 0.32 s), 29 submaps of 6 views (stride 5). Pinhole 640x640, fx = fy = 320; DA3 runs at 504x504.
- **Mode**: file mode, `use_slam: false`. ScaRF consumes **given** camera poses and RGB; poses are never changed (output = input to 1e-6 m). **There is no loop closure and no pose-graph optimisation in this mode.** What the pipeline does instead: it builds a covisibility graph (SuperPoint + LightGlue matches between keyframes seen from nearby poses, <= 3 m, <= 30 deg), uses it to link submaps, and solves one scale per submap in a final global pass (`submap_scale_opt`); a per-frame scale inside each 6-view batch (`frame_scale_opt`) is applied earlier. Figure 5 and the `demo.mp4` link sequence show this graph ({len(lk)} submap links from {int(lk.n_frame_pairs.sum())} matched frame pairs, real match counts, from the first run `out/` whose configuration is identical to `gt_main`; its submap scales equal those of `gt_main`, max |diff| = 0).
- **Model**: DA3-BASE (541 MB), not the repository default DA3NESTED-GIANT-LARGE (6.76 GB; it did not download on the shared link). BASE has no sky output, so ScaRF falls back to its p99-depth sky filter. Quality may be below the published setting.
- **Runs** (single run per row, no seeds): `gt_main` (GT poses, frame + submap scale), `gt_no_submap_scale` (frame scale only), `gt_no_scale_opt` (neither), `pert_0.1m_1deg` and `pert_0.3m_3deg` (GT + i.i.d. per-frame noise, seed 0, measured RMS 0.0998 m / 1.005 deg and 0.296 m / 3.01 deg), `kiss` (KISS-ICP poses converted to the camera frame, 141 keyframes). The scale switches are the repository's own config booleans; the repository is unmodified.
- **Reconstruction metrics** (all recomputed here from the dumped clouds by `scarf_analysis.py`; they agree with the experiment's own `metrics_all.csv` to <= {met.max_abs_diff_vs_experiment_csv.max():.1e}): the pose-source world is aligned to GT by Sim(3) fitted on camera centres + axis points (identity for GT poses); recon points are restricted to <= 12 m of the trajectory; accuracy = recon -> nearest reference point, completeness = reference -> nearest recon point; precision / recall = fraction below 3 / 5 / 10 cm; F1 = 2PR/(P+R); **Chamfer-L1 = 0.5 (mean accuracy + mean completeness)** in metres. Two completeness variants: **whole** (all {int(g.n_ref_whole):,} reference points of the observable region) and **viewed** ({int(g.n_ref_viewed):,} points, {100 * g.viewed_frac:.0f}%: those visible in at least one mapped keyframe, projected with the GT pose, |GT depth - z| < 0.15 m, z <= 12 m). F1 "viewed" is the fidelity-of-what-was-seen score; "whole" also charges the method for geometry no keyframe observed (behind the camera, > 12 m, occluded faces). Primary comparison metric below: **F1@5 cm, viewed**. Mean values are heavy-tailed; medians are given alongside.
- **Depth metrics** (146 keyframes per run): DA3 depth (after DA3's own pose-scale alignment, times ScaRF's frame scale) vs the PROVIDED planar depth resized (nearest) to 504; mask = GT in (0.3, 100) m, sky / far field > 100 m excluded ({100 * dg.sky_frac.mean():.0f}% of pixels on average); AbsRel, RMSE, delta < 1.25. Also raw (no frame scale) and per-frame median-aligned variants.
- **Submap diagnostics**: `submaps.npz` holds every 8th fused point before the submap step (scale 1) and after; scaling is about the anchor camera centre (verified to 1.2e-5 m). An **oracle scale** per submap (the scale about the anchor that minimises the median distance to the reference; 4000 points, bounded scalar search 0.8-1.3) is a diagnostic that uses the reference and is never an input.
- **GT-depth oracle row**: the PROVIDED depth back-projected with GT poses (every 3rd pixel, <= 12 m), scored with the same code: it is what a perfect-depth cloud scores on this metric, i.e. the floor set by the reference and by the depth/reference mismatch, not a method.

## 3. Ground-truth provenance
| Quantity | Status | Note |
|---|---|---|
| Camera poses (GT) | **PROVIDED** | `pose_lcam_front.txt`, body NED, converted with the measured camera rotation (`00_data_audit`) |
| Metric depth | **PROVIDED** | `depth_lcam_front` planar depth, float32 in PNG; sky / far field > 100 m masked |
| Reference geometry | **PROVIDED** | official global RGB point cloud of HQWesternSaloon (byte-exact archive match); same world as the poses |
| Observable region (<= 12 m of the trajectory, {int(g.n_ref_whole):,} points) | **DERIVED** | subset of the provided cloud |
| Viewed-region mask | **DERIVED** | visibility of reference points in the mapped keyframes (provided depth + poses) |
| Semantic class of reference / recon points | **DERIVED** | reference points take the class of the nearest provided semantic point (< 5 cm); recon points take the class of their nearest reference point |
| KISS-ICP poses | **ESTIMATED** | LiDAR odometry, ATE Sim(3) {k.ate_sim3_m:.2f} m, path x{k.path_ratio:.2f}, Sim(3) scale {k.sim3_scale:.2f} |
| Perturbed poses | **ESTIMATED (synthetic)** | GT + i.i.d. Gaussian noise, seed 0 |
| DA3 depth, ScaRF clouds, scales | **ESTIMATED** | never used as ground truth |
| Oracle submap / frame scales | **DERIVED diagnostics** | computed against the reference or the provided depth; not inputs |
| Loop closure, pose-graph correction | **UNAVAILABLE** | not used in file mode (`use_slam: false`); poses are fixed |
| Ground-truth scale per submap | **UNAVAILABLE** | no such quantity exists; only the oracle above |
| `results.rrd` | **not produced** | Rerun is not installed here and was not downloaded |
| Official `scripts/eval_utils/compare_pts.py` | **not run** | own implementation with the same definitions (cross-check against that script not done) |

## 4. Results
### 4.1 Reconstruction vs the official reference (observable region; P = precision, R = recall, thresholds 3 / 5 / 10 cm)
| run | pose ATE Sim(3) (m) | P | R viewed | F1 viewed | F1 whole | accuracy median / mean (cm) | Chamfer-L1 whole / viewed (m) |
|---|---|---|---|---|---|---|---|
{rec}
{ro}

Figures: `fig6_reconstruction_error_heatmap` (error heat map, colour scale **0-0.20 m, turbo, clipped**), `fig7_final_vs_reference` (reconstruction vs reference, viewed region, P/R curves, oracle).

### 4.2 Depth (PROVIDED depth, sky masked; mean over 146 keyframes)
| run | AbsRel raw DA3 | AbsRel x frame scale | AbsRel median-aligned | AbsRel GT <= 12 m | RMSE (m) | delta < 1.25 | std of submap scales |
|---|---|---|---|---|---|---|---|
{dep_tab}

AbsRel by GT range (gt_main): {rng_tab}. Worst keyframes: {', '.join(f"frame {int(r_.frame)} (AbsRel {r_.absrel:.3f})" for _, r_ in worst.iterrows())}. The frame scale moves the scale towards the per-frame oracle (median GT/pred) in {100 * fs_imp:.0f}% of keyframes (Spearman between applied and oracle frame scale {rho_f:.2f}). Figures 1-2.

### 4.3 Submap scale correction (gt_main)
Scales found: {sub.scale_applied.min():.3f} .. {sub.scale_applied.max():.3f} (std {sub.scale_applied.std(ddof=0):.3f}); oracle scales {sub.scale_oracle.min():.2f} .. {sub.scale_oracle.max():.2f}. Median distance to the reference over all submap points: {g.submap_med_err_before_m * 100:.2f} cm before, {g.submap_med_err_after_m * 100:.2f} cm after (mean {g.submap_mean_err_before_m * 100:.2f} -> {g.submap_mean_err_after_m * 100:.2f} cm). Per submap the step lowers the median error in {nimp}/29 submaps (median change {medd:+.2f} cm); Spearman(applied, oracle) = {rho:.2f} (p = {pv:.3f}, n = 29). The submap dumps are unfiltered (the global cloud is filtered by ScaRF), hence the heavier tail (mean {g.submap_mean_err_before_m * 100:.0f} cm) than the global-cloud mean accuracy of {g.accuracy_mean_m * 100:.1f} cm. Figures 3-5.

### 4.4 Runtime and GPU memory (shared GPU, flock: wall times are NOT a benchmark)
| run | wall (s) | DA3 (s) | feature match (s) | frame scale (s) | submap scale (s) | fusion (s) | GPU alloc / reserved (MiB) |
|---|---|---|---|---|---|---|---|
{run_tab}

## 5. Hypotheses, refutation criteria and verdicts
| # | Hypothesis | Refuted if | Result | Verdict |
|---|---|---|---|---|
| H1 | The scale optimisation improves F1 (GT poses) | F1@5 cm viewed of `gt_main` does not exceed **both** ablations by >= 0.01 (a priori margin; no seed variance was measured) | `gt_main` {g.f1_5cm_viewed:.3f} vs frame-only {n_.f1_5cm_viewed:.3f} ({d1:+.3f}) and none {z.f1_5cm_viewed:.3f} ({d2:+.3f}); F1@3 {g.f1_3cm_viewed:.3f} / {n_.f1_3cm_viewed:.3f} / {z.f1_3cm_viewed:.3f}; whole-region F1@5 {g.f1_5cm:.3f} / {n_.f1_5cm:.3f} / {z.f1_5cm:.3f} | **{V_['H1'][0]}** |
| H2 | F1 falls monotonically with pose error (GT, 0.1 m/1 deg, 0.3 m/3 deg, KISS-ICP ordered by ATE) | any increase along that order in F1@5 cm viewed | F1@5 viewed {g.f1_5cm_viewed:.3f} > {p1.f1_5cm_viewed:.3f} > {p3.f1_5cm_viewed:.3f} > {k.f1_5cm_viewed:.3f}; {mono_txt}; Spearman(ATE, F1@5) = {h2[2]:.2f} (n = 4) | **{h2[0]}** |
| H3 | The pose source adds more error than the mapper's own floor ("tracking error dominates mapping error") | increment of the median accuracy over the GT-pose run (the mapping floor, {fl * 100:.1f} cm) is smaller than the floor | 0.1 m/1 deg: +{inc['pert_0.1m_1deg'] * 100:.1f} cm; 0.3 m/3 deg: +{inc['pert_0.3m_3deg'] * 100:.1f} cm; KISS-ICP: +{inc['kiss'] * 100:.1f} cm. F1@5 viewed lost: {fi['pert_0.1m_1deg']:.3f} / {fi['pert_0.3m_3deg']:.3f} / {fi['kiss']:.3f} of a mapping-only shortfall of {1 - g.f1_5cm_viewed:.3f} | **{'SUPPORTED' if dom['pert_0.3m_3deg'] and dom['kiss'] else 'REFUTED'} for 0.3 m/3 deg and KISS-ICP; {'refuted' if not dom['pert_0.1m_1deg'] else 'supported'} for 0.1 m/1 deg** (crossover between ATE 0.1 and 0.3 m) |
| H4 (added) | The submap scales ScaRF finds track the oracle scales | Spearman(applied, oracle) < 0.5 | Spearman {rho:.2f} (p = {pv:.3f}); step improves {nimp}/29 submaps | **{'SUPPORTED' if rho >= 0.5 else 'REFUTED'}** |

Figures 8-9 (ablations), 10 (failure cases).

## 6. Reading, surprises
- **The scale steps do not help on GT poses.** Removing the submap step raises F1@5 (viewed) from {g.f1_5cm_viewed:.3f} to {n_.f1_5cm_viewed:.3f}; removing both gives {z.f1_5cm_viewed:.3f}. Differences of 0.02-0.03 are about what one run per row cannot separate from run-to-run effects (not measured), so the defensible statement is "no benefit shown", with a point estimate that leans against the step. The per-submap picture is mixed: the applied scales are positively rank-correlated with the oracle scales (Spearman {rho:.2f}, so the sign of the correction carries information), but applying them lowers the median error in {nimp}/29 submaps (about half) and on average raises it ({sub.med_err_at1_sub.mean() * 100:.2f} cm at scale 1, {sub.med_err_applied_sub.mean() * 100:.2f} cm applied, {sub.med_err_oracle_sub.mean() * 100:.2f} cm at the oracle scale, same 4000-point subsample): the headroom exists (-{100 * (1 - sub.med_err_oracle_sub.mean() / sub.med_err_at1_sub.mean()):.0f}%) but the step does not capture it, and one submap (10, scale 1.128 against an oracle of {sub.scale_oracle.iloc[10]:.2f}) is made {(sub.med_err_after.iloc[10] - sub.med_err_before.iloc[10]) * 100:+.1f} cm worse. Possible reason (my inference, untested): DA3 receives the GT extrinsics and aligns its depth to them, so little scale inconsistency is left to correct and the match-based step mostly fits noise. The benefit claimed for the method concerns SLAM / monocular scale drift and the NESTED-GIANT model; neither is tested here.
- **Half of the map is within 5 cm; the rest is a long tail, and recall is the weak side.** P@5 cm {g.precision_5cm:.3f}, P@10 cm {g.precision_10cm:.3f}; recall@5 cm is {g.recall_5cm_viewed:.3f} on the viewed region and {g.recall_5cm:.3f} on the whole region (the whole-region deficit is mostly geometry no keyframe saw: viewed = {100 * g.viewed_frac:.0f}% of the reference). The GT-depth oracle row (PROVIDED depth + GT poses through the same code) reaches P@3 cm {o.precision_3cm:.3f} and F1@5 viewed {o.f1_5cm_viewed:.3f}, so the metric and the reference are not what limits ScaRF's 3 cm precision ({g.precision_3cm:.3f}); the gap is real depth / fusion noise.
- **Depth quality depends on the pose input.** AbsRel rises {g.depth_absrel_mean:.3f} (GT poses) -> {p1.depth_absrel_mean:.3f} (0.1 m/1 deg) -> {p3.depth_absrel_mean:.3f} (0.3 m/3 deg) -> {k.depth_absrel_mean:.3f} (KISS-ICP), delta<1.25 {g.depth_delta125_mean:.3f} -> {k.depth_delta125_mean:.3f}, while the per-frame median-aligned AbsRel barely moves ({g.depth_absrel_medaligned_mean:.3f} -> {k.depth_absrel_medaligned_mean:.3f}): wrong poses mostly corrupt the depth scale. DA3 receives the poses as conditioning, so pose error is not confined to the fusion step; the decoupling of tracking and mapping is partial in this setup (my inference from the pose-conditioned interface plus these numbers).
- **Noise costs precision, not recall** (Fig. 9b): from GT to 0.3 m/3 deg precision@5 falls {g.precision_5cm:.3f} -> {p3.precision_5cm:.3f} while whole-region recall@5 is {g.recall_5cm:.3f} -> {p3.recall_5cm:.3f}; at 0.1 m/1 deg viewed recall@5 is even slightly higher ({p1.recall_5cm_viewed:.3f} vs {g.recall_5cm_viewed:.3f}, noise spreads points; within single-run noise). **Chamfer-L1 whole is not monotone in pose noise** ({g.chamfer_l1_m:.3f}, {p1.chamfer_l1_m:.3f}, {p3.chamfer_l1_m:.3f}, KISS {k.chamfer_l1_m:.3f}) because it is dominated by the completeness term over unobserved geometry; F-scores and viewed-region Chamfer ({g.chamfer_l1_m_viewed:.3f}, {p1.chamfer_l1_m_viewed:.3f}, {p3.chamfer_l1_m_viewed:.3f}, {k.chamfer_l1_m_viewed:.3f}) are the usable ones.
- **The KISS-ICP collapse is a pose collapse, not a mapping one**: with the same DA3 depth and scale steps, F1@5 viewed falls {g.f1_5cm_viewed:.3f} -> {k.f1_5cm_viewed:.3f}; the pose input has ATE {k.ate_sim3_m:.2f} m and path length x{k.path_ratio:.2f} over the mapped keyframes (x1.29 over all frames in `08_baselines`). ScaRF has no mechanism to correct poses in file mode, and the submap scale step is pulled to {k.submap_scale_min:.2f}-{k.submap_scale_max:.2f} (std {k.submap_scale_std:.3f} vs {g.submap_scale_std:.3f}): it absorbs pose error as depth scale.
- **Depth is mostly right where it matters**: AbsRel {g.depth_absrel_mean:.3f}, delta<1.25 {g.depth_delta125_mean:.3f} (mean over keyframes); error grows with range ({rng_tab}); the frame scale is ~neutral on AbsRel ({g.depth_absrel_raw_mean:.3f} raw vs {g.depth_absrel_mean:.3f}).
- **Error is concentrated** (Fig. 10, DERIVED class labels): large surfaces are accurate (building {cl[cl.name == 'building'].accuracy_median_m.iloc[0] * 100:.1f} cm, ground {cl[cl.name == 'ground'].accuracy_median_m.iloc[0] * 100:.1f} cm median), thin or small objects and points without a nearby semantic surface are not ({'; '.join(f"{r_['name']} {r_.accuracy_median_m * 100:.1f} cm" for _, r_ in cl.head(4).iterrows())}), plus a few 2 m cells (Fig. 10c). Three of the four worst depth keyframes are glazed windows: the GT depth sees through the glass into the room, DA3 predicts the pane (identified by looking at the images; the fourth is a close wall/door). Failure videos: `failure_cases.mp4`.

## 7. Assumptions and limitations
- One trajectory, one run per configuration, no seeds: F1 differences of ~0.02 between the three GT-pose rows are indicative only. The perturbation is i.i.d. per frame (not a random walk), which is harsher for local fusion than a smooth drift of the same size.
- DA3-BASE, not the default NESTED-GIANT; no sky output. GPU was shared: wall times are contended and not comparable to a benchmark; peak GPU = torch `max_memory_allocated` during mapping only.
- Map points beyond 12 m of the trajectory are not scored (the reference does not exist there); thin / far structure is therefore largely outside the metric. The oracle row shows that the reference and the depth/reference mismatch leave a precision@3 cm of {o.precision_3cm:.3f}, i.e. they are not the limiting factor.
- `viewed` completeness uses a depth-test visibility with a 0.15 m tolerance; the label-transfer classes (Fig. 10b, `error_by_class.csv`) are DERIVED and only reliable where the official semantic and RGB clouds coincide (< 5 cm).
- The submap before / after clouds are the dumped every-8th-point samples (`submaps.npz`) thinned to <= 30,000 points per submap for the error statistics; the global-cloud metrics use all points. The "before" cloud has submap scale 1 but keeps the frame scale; in the online pipeline the submap step is also run on the latest 3 submaps during the sequence, so the "scale pass" morph in `demo.mp4` is a reconstruction from the dumps, not a recording.
- The covisibility graph shown comes from the first run (`out/`), identical configuration to `gt_main`; the ablation runs did not dump their graphs.
- Stage-ribbon timing in `demo.mp4` is schematic; geometry, images and numbers are real.
- Loop closure is not part of this experiment; no claims are made about ScaRF with a live SLAM front end.

## 8. Reproduce
```
cd /home/arman/project/slam_paper/tartanground/06_scarf_slam
python3 scarf_analysis.py            # all runs (~20 min on a loaded CPU) -> deliverables/*.csv, cache/   (per run: python3 scarf_analysis.py <run>; then --merge)
python3 scarf_report.py              # figures/*.pdf|png and this file
python3 scarf_videos.py demo         # also: gt_comparison | ablation | failure_cases  (--qc i,j,k renders single frames to PNG)
```
Experiment outputs (not modified): `runs/scarf_slam/e/<run>/` and `runs/scarf_slam/NOTES.md`.

## 9. Files
`demo.mp4`, `gt_comparison.mp4`, `ablation.mp4`, `failure_cases.mp4` (1920x1080 H.264 yuv420p, 10 fps); `metrics.csv` + `metrics_definitions.csv`; `per_keyframe_depth.csv`, `depth_by_range.csv`, `per_submap.csv`, `per_link.csv`, `error_by_class.csv`, `f_curves.csv`; `figures/fig1..fig10` (pdf + png).
"""
    (DEL / "evaluation.md").write_text(md); print("wrote evaluation.md", flush=True)

if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("fig") and callable(f) and (len(sys.argv) < 2 or n.split("_")[0] in sys.argv[1:] or n in sys.argv[1:]): f()
    if len(sys.argv) < 2 or "eval" in sys.argv[1:]: write_evaluation()
