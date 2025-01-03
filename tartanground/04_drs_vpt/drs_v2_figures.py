"""DRS-VPT v2 publication figures (7.2 in wide, pdf + png 300 dpi). Data: deliverables/metrics.csv, runs/drs_vpt/{metrics.json,internals.pkl} (read-only).
Bootstrap CIs are over frames (one perturbation seed per frame exists; no repeated runs)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, roc_curve
sys.path.insert(0, str(Path(__file__).resolve().parent))
import drs_v2_data as D
FIG = D.V2 / "figures"; df = D.load_df(); MJ = D.metrics_json(); rng = np.random.default_rng(0); n = len(df)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "savefig.dpi": 300, "figure.dpi": 150, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.titlesize": 7.5, "axes.titleweight": "bold"})
C = dict(transformer="#E69F00", L0="#F0E442", L1="#56B4E9", final="#009E73", gt="#222222", bad="#D55E00", flip="#CC79A7", deg="#F0E442", trans="#56B4E9")
OC = D.OUT_COL
def save(fig, name): fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight"); fig.savefig(FIG / f"{name}.png", bbox_inches="tight", dpi=300); plt.close(fig); print("wrote", name)
def letter(ax, s, dx=-0.02, dy=1.04): ax.text(dx, dy, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")
def boot(fn, idx_n=n, B=2000): ii = rng.integers(0, idx_n, (B, idx_n)); v = np.array([fn(i) for i in ii]); return np.percentile(v, [2.5, 97.5])
ST = ["transformer", "L0", "L1", "final"]; SL = ["transformer", "L0", "L1", "L2\n(final)"]
rt = {k: df[f"rte_{k}"].values for k in ST}; rr = {k: df[f"rre_{k}"].values for k in ST}
rec = lambda k, i=slice(None): ((rr[k][i] < 5) & (rt[k][i] < 2)).mean() * 100; strict = lambda k, i=slice(None): ((rr[k][i] < 1) & (rt[k][i] < .05)).mean() * 100
def callout(ax, xy, xytext, text, **kw): ax.annotate(text, xy=xy, xytext=xytext, fontsize=6.5, arrowprops=dict(arrowstyle="->", lw=.7, color="0.2"), ha=kw.get("ha", "left"), va="center", color="0.1", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.6", lw=.5))
def cdf(ax, x, **kw): x = np.sort(np.asarray(x)); ax.plot(x, np.arange(1, len(x) + 1) / len(x), drawstyle="steps-post", **kw)

# ---------------------------------------------------------------- Fig 1: overview + qualitative
def fig1():
    I = D.internals(); fig = plt.figure(figsize=(7.2, 4.9)); gs = fig.add_gridspec(2, 4, height_ratios=[0.8, 1.1], hspace=0.5, wspace=0.18)
    ax = fig.add_subplot(gs[0, :]); ax.set_xlim(0, 10); ax.set_ylim(0, 2); ax.axis("off"); letter(ax, "a", 0.0, 0.92)
    boxes = [(0.1, "RGB image\n(PROVIDED)", "#cfe3f7"), (0.1, "", None), (2.5, "transformer\ncoarse pose\n(ESTIMATED)", "#fbe3b0"), (4.6, "align L0\n(coarse-to-fine)", "#f6f0a8"), (6.2, "align L1", "#bfe3f7"), (7.8, "align L2\nfinal pose", "#b9e6d6")]
    ax.add_patch(Rectangle((0.1, 1.05), 1.9, 0.7, fc="#cfe3f7", ec="0.3", lw=.6)); ax.text(1.05, 1.4, "RGB image\n(PROVIDED)", ha="center", va="center")
    ax.add_patch(Rectangle((0.1, 0.1), 1.9, 0.7, fc="#cfe3f7", ec="0.3", lw=.6)); ax.text(1.05, 0.45, "LiDAR scan, moved\n(PROVIDED)", ha="center", va="center")
    for x, t, c in ((2.8, "transformer\ncoarse pose", C["transformer"]), (4.7, "align L0", C["L0"]), (6.3, "align L1", C["L1"]), (7.9, "align L2\n(final pose)", C["final"])):
        ax.add_patch(Rectangle((x, 0.5), 1.35, 0.8, fc=c, ec="0.3", lw=.6, alpha=.75)); ax.text(x + 0.675, 0.9, t, ha="center", va="center")
    for x0, x1 in ((2.0, 2.8), (4.15, 4.7), (6.05, 6.3), (7.65, 7.9)): ax.add_patch(FancyArrowPatch((x0, 0.9), (x1, 0.9), arrowstyle="-|>", mutation_scale=8, lw=.7, color="0.2"))
    ax.text(5.0, 1.82, "DRS-VPT: no initial pose  ->  coarse pose  ->  three unrolled direct-alignment levels", ha="center", fontsize=7.5, fontweight="bold")
    ax.text(8.58, 0.2, "median error  %.2f m / %.1f deg  ->  %.2f m / %.2f deg" % (MJ["summary"]["paper"]["coarse_rte_median"], MJ["summary"]["paper"]["coarse_rre_median"], MJ["summary"]["paper"]["rte_median"], MJ["summary"]["paper"]["rre_median"]), ha="center", va="center", fontsize=6.5)
    ex = [(176, "success"), (252, "success (strict)"), (570, "rotation flip"), (88, "close wall")]
    for j, (fr, lab) in enumerate(ex):
        i = idx = int(np.flatnonzero(df.frame.values == fr)[0]); it = I[i]; img = it["img"]; a = fig.add_subplot(gs[1, j]); a.imshow(img); a.axis("off")
        for T, col, z in ((it["Tg"], "white", 2), (it["stages"][3], C["final"] if df["mode"].iloc[i].startswith("success") else C["bad"], 3)):
            Xc = it["X"] @ T[:3, :3].T + T[:3, 3]; m = Xc[:, 2] > 0.5; u = it["K"][0, 0] * Xc[m, 0] / Xc[m, 2] + it["K"][0, 2]; v = it["K"][1, 1] * Xc[m, 1] / Xc[m, 2] + it["K"][1, 2]; ok = (u >= 0) & (u < 518) & (v >= 0) & (v < 518)
            a.scatter(u[ok], v[ok], s=0.8 if z == 3 else 1.4, c=col, lw=0, zorder=z, alpha=.9)
        r = df.iloc[i]; a.set_title(f"{lab}\nRTE {r.rte_final:.2f} m, RRE {r.rre_final:.1f} deg", fontsize=6.5, pad=2)
        if j == 0: letter(a, "b", 0.0, 1.22)
    fig.text(0.5, 0.06, "scan projected with the GT pose (white) and the final DRS-VPT pose (green = success, vermillion = failure); X = resampled model input cloud", ha="center", fontsize=6, color="0.3")
    save(fig, "fig1_overview_qualitative")

# ---------------------------------------------------------------- Fig 2: quantitative
def fig2():
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.6), gridspec_kw=dict(hspace=0.55, wspace=0.42))
    for j, (d, th, lab) in enumerate(((rt, (0.05, 2.0), "camera-centre error (m)"), (rr, (1.0, 5.0), "rotation error (deg)"))):
        a = axs[0, j]
        for k, c, l in (("transformer", C["transformer"], "transformer only"), ("final", C["final"], "full DRS-VPT")): cdf(a, d[k], color=c, lw=1.4, label=l)
        a.set_xscale("log"); a.set_xlabel(lab); a.set_ylabel("fraction of frames")
        for t in th: a.axvline(t, color="0.6", lw=.5, ls="--")
        if j == 0: a.legend(loc="lower right", fontsize=6)
        letter(a, "ab"[j])
    # recall bars with bootstrap CI (calib vs paper vs transformer)
    a = axs[0, 2]; vals = {"transformer only": (rec("transformer"), boot(lambda i: rec("transformer", i)), C["transformer"]), "full DRS-VPT": (rec("final"), boot(lambda i: rec("final", i)), C["final"])}
    vals2 = {"transformer only": (strict("transformer"), boot(lambda i: strict("transformer", i))), "full DRS-VPT": (strict("final"), boot(lambda i: strict("final", i)))}
    x = np.arange(2); w = .36
    for k, (nm, (v, ci, c)) in enumerate(vals.items()):
        a.bar(k - w / 2, v, w, color=c, yerr=[[v - ci[0]], [ci[1] - v]], capsize=2, error_kw=dict(lw=.6)); a.text(k - w / 2, ci[1] + 2, f"{v:.1f}", ha="center", fontsize=6)
        v2, ci2 = vals2[nm]; a.bar(k + w / 2, v2, w, color=c, alpha=.45, hatch="//", yerr=[[v2 - ci2[0]], [ci2[1] - v2]], capsize=2, error_kw=dict(lw=.6)); a.text(k + w / 2, ci2[1] + 2, f"{v2:.1f}", ha="center", fontsize=6)
    a.set_xticks(x); a.set_xticklabels(["transformer\nonly", "full\nDRS-VPT"]); a.set_ylabel("recall (%), 95% bootstrap CI"); a.set_ylim(0, 90); letter(a, "c")
    a.set_title("solid <5 deg,<2 m; hatched <1 deg,<5 cm", fontsize=5.8, pad=3, loc="right")
    # perturbed vs unperturbed
    a = axs[1, 0]; S = MJ["summary"]; ks = ["calib", "paper"]; v1 = [S[k]["recall_pct"] for k in ks]; v2 = [S[k]["recall_5cm_1deg_pct"] for k in ks]
    a.bar(np.arange(2) - .18, v1, .36, color="#7f7f7f"); a.bar(np.arange(2) + .18, v2, .36, color="#bdbdbd", hatch="//")
    for k in range(2): a.text(k - .18, v1[k] + 1.5, f"{v1[k]:.1f}", ha="center", fontsize=6); a.text(k + .18, v2[k] + 1.5, f"{v2[k]:.1f}", ha="center", fontsize=6)
    a.set_xticks([0, 1]); a.set_xticklabels(["unperturbed\n(calib)", "moved +-10 m\n(paper)"]); a.set_ylabel("recall (%)"); a.set_ylim(0, 90); letter(a, "d")
    # median errors per stage w/ CI
    for j, (d, lab, a) in enumerate(((rt, "median camera-centre error (m)", axs[1, 1]), (rr, "median rotation error (deg)", axs[1, 2]))):
        med = [np.median(d[k]) for k in ST]; ci = np.array([boot(lambda i, k=k: np.median(d[k][i]), B=1000) for k in ST]); a.errorbar(range(4), med, yerr=[np.array(med) - ci[:, 0], ci[:, 1] - np.array(med)], fmt="o-", color="k", ms=3, lw=.8, capsize=2)
        for k in range(4): a.plot(k, med[k], "o", color=C[ST[k]], ms=5, zorder=3)
        a.set_yscale("log"); a.set_xticks(range(4)); a.set_xticklabels(SL); a.set_ylabel(lab); letter(a, "ef"[j])
        callout(a, (3, med[3]), (1.4, med[3] * 0.8 if j == 0 else med[3] * 0.55), f"{med[0]:.2f} -> {med[3]:.2f}", ha="left")
    save(fig, "fig2_quantitative")

# ---------------------------------------------------------------- Fig 3: ablation
def fig3():
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.6), gridspec_kw=dict(hspace=0.55, wspace=0.45))
    a = axs[0, 0]; r1 = [rec(k) for k in ST]; ci = np.array([boot(lambda i, k=k: rec(k, i), B=1000) for k in ST]); a.bar(range(4), r1, color=[C[k] for k in ST], yerr=[np.array(r1) - ci[:, 0], ci[:, 1] - np.array(r1)], capsize=2, error_kw=dict(lw=.6))
    for k in range(4): a.text(k, ci[k, 1] + 2, f"{r1[k]:.1f}", ha="center", fontsize=6)
    a.set_xticks(range(4)); a.set_xticklabels(SL); a.set_ylabel("recall <5 deg, <2 m (%)"); a.set_ylim(0, 90); letter(a, "a"); callout(a, (1, r1[1]), (1.2, 18), "L0 does the\nrecall gain", ha="left")
    a = axs[0, 1]; s1 = [strict(k) for k in ST]; ci = np.array([boot(lambda i, k=k: strict(k, i), B=1000) for k in ST]); a.bar(range(4), s1, color=[C[k] for k in ST], yerr=[np.maximum(np.array(s1) - ci[:, 0], 0), ci[:, 1] - np.array(s1)], capsize=2, error_kw=dict(lw=.6))
    for k in range(4): a.text(k, ci[k, 1] + 1.5, f"{s1[k]:.1f}", ha="center", fontsize=6)
    a.set_xticks(range(4)); a.set_xticklabels(SL); a.set_ylabel("strict recall <1 deg, <5 cm (%)"); a.set_ylim(0, 55); letter(a, "b"); callout(a, (2, s1[2]), (-0.2, 22), "L1 and L2 buy\nthe precision", ha="left")
    a = axs[0, 2]; st0 = (rr["transformer"] < 5) & (rt["transformer"] < 2); st1 = df.success.values; cats = [("gained", (~st0) & st1, C["final"]), ("lost", st0 & ~st1, C["bad"]), ("stay ok", st0 & st1, "#999999"), ("stay failed", (~st0) & ~st1, "#555555")]
    a.bar(range(4), [c[1].sum() for c in cats], color=[c[2] for c in cats])
    for k, c in enumerate(cats): a.text(k, c[1].sum() + 3, str(int(c[1].sum())), ha="center", fontsize=6.5)
    a.set_xticks(range(4)); a.set_xticklabels([c[0] for c in cats], rotation=20); a.set_ylabel("frames"); letter(a, "c"); a.set_xlabel("success state, transformer -> final")
    # paired slope: log RTE
    a = axs[1, 0]; x0 = np.log10(rt["transformer"]); x1 = np.log10(rt["final"]); col = np.where(st1, C["final"], C["bad"])
    for i in range(n): a.plot([0, 1], [x0[i], x1[i]], color=col[i], lw=.35, alpha=.5)
    a.set_xticks([0, 1]); a.set_xticklabels(["transformer", "final"]); a.set_ylabel("log10 RTE (m); green = final success"); letter(a, "d")
    a = axs[1, 1]; imp = rt["transformer"] / rt["final"]; a.scatter(rt["transformer"], imp, s=4, c=col, lw=0, alpha=.8); a.set_xscale("log"); a.set_yscale("log"); a.axhline(1, color="0.5", lw=.5, ls="--")
    a.set_xlabel("transformer-only RTE (m)"); a.set_ylabel("RTE improvement factor"); letter(a, "e"); callout(a, (rt["transformer"][np.argmax(imp)], imp.max()), (0.2, imp.max() * 0.15), "largest gain\n%.0fx" % imp.max(), ha="left")
    a = axs[1, 2]; med = [np.median(rt[k]) for k in ST]; a.plot(range(4), med, "o-", color="k", lw=.8, ms=3); a.set_yscale("log"); a.set_xticks(range(4)); a.set_xticklabels(SL); a.set_ylabel("median RTE (m)")
    a2 = a.twinx(); medr = [np.median(rr[k]) for k in ST]; a2.plot(range(4), medr, "s--", color="0.45", lw=.8, ms=3); a2.set_yscale("log"); a2.set_ylabel("median RRE (deg)", color="0.45"); a2.spines["right"].set_visible(True); letter(a, "f")
    save(fig, "fig3_ablation")

# ---------------------------------------------------------------- Fig 4: failure analysis
def fig4():
    fig = plt.figure(figsize=(7.2, 5.0)); gs = fig.add_gridspec(2, 3, hspace=0.55, wspace=0.45)
    a = fig.add_subplot(gs[0, 0]); vc = df["mode"].value_counts().reindex(D.OUTCOMES); a.barh(range(5), vc.values, color=[OC[o] for o in D.OUTCOMES]); a.set_yticks(range(5)); a.set_yticklabels(["success", "degraded\n0.5-2 m", "translation\n>=2 m", "rotation\n5-90 deg", "rotation flip\n>=90 deg"]); a.invert_yaxis()
    for k, v in enumerate(vc.values): a.text(v + 3, k, f"{v} ({100 * v / n:.1f}%)", va="center", fontsize=6)
    a.set_xlim(0, 240); a.set_xlabel("frames"); letter(a, "a", -0.45, 1.04)
    a = fig.add_subplot(gs[0, 1]); regs = [("open field", df.open_field), ("close wall", df.close_wall), ("other", df.regime == "other")]; vals = [(nm, 100 * df[m].success.mean(), boot(lambda i, m=m: df[m].success.values[i % m.sum()] .mean() * 100 if False else 0, 1) if False else None, m.sum()) for nm, m in regs]
    for k, (nm, m) in enumerate(regs):
        s_ = df[m].success.values; v = s_.mean() * 100; ci = np.percentile([rng.choice(s_, len(s_)).mean() * 100 for _ in range(1500)], [2.5, 97.5]); a.bar(k, v, color=["#E69F00", "#CC79A7", "#009E73"][k], yerr=[[v - ci[0]], [ci[1] - v]], capsize=2, error_kw=dict(lw=.6)); a.text(k, ci[1] + 3, f"{v:.0f}%\nn={len(s_)}", ha="center", fontsize=6)
    a.set_xticks(range(3)); a.set_xticklabels(["open\nfield", "close\nwall", "other"]); a.axhline(df.success.mean() * 100, color="0.4", lw=.6, ls="--"); a.text(2.45, df.success.mean() * 100 + 2, "all: 59.7%*" if False else "", fontsize=5); a.set_ylabel("success (%), 95% CI"); a.set_ylim(0, 110); letter(a, "b")
    a = fig.add_subplot(gs[0, 2]); props = [("mean_conf", "confidence"), ("fov_coverage", "coverage"), ("n_fov", "pts in FOV"), ("ground_frac", "ground frac"), ("sky_frac", "sky frac"), ("median_scene_depth", "median depth")]
    rows = []
    for c, lab in props:
        r0 = spearmanr(df[c], df.rte_final, nan_policy="omit")[0]; bs = [spearmanr(df[c].values[i], df.rte_final.values[i], nan_policy="omit")[0] for i in [rng.integers(0, n, n) for _ in range(300)]]; rows.append((lab, r0, np.percentile(bs, [2.5, 97.5])))
    rows.sort(key=lambda r: r[1]); a.errorbar([r[1] for r in rows], range(6), xerr=[[r[1] - r[2][0] for r in rows], [r[2][1] - r[1] for r in rows]], fmt="o", color="k", ms=3, lw=.7, capsize=2); a.set_yticks(range(6)); a.set_yticklabels([r[0] for r in rows]); a.axvline(0, color="0.5", lw=.5)
    a.set_xlabel("Spearman rho vs RTE (95% CI)"); letter(a, "c", -0.5, 1.04); callout(a, (rows[0][1], 0), (0.0, 0.7), "confidence is the\nstrongest predictor", ha="left")
    a = fig.add_subplot(gs[1, 0]); I = D.internals(); a.scatter(df.mean_conf, df.rte_final, s=5, c=[OC[m] for m in df["mode"]], lw=0, alpha=.85); a.set_yscale("log"); a.set_xlabel("mean per-point confidence"); a.set_ylabel("final RTE (m)"); a.axhline(2, color="0.5", lw=.5, ls="--"); letter(a, "d")
    fl = df[df["mode"].str.contains("flip")]; callout(a, (fl.mean_conf.mean(), fl.rte_final.median()), (0.2, 8), "9 flips: confidence\n<= 0.07", ha="left")
    a = fig.add_subplot(gs[1, 1]); a.scatter(df.depth_inlier_final, df.rre_final, s=5, c=[OC[m] for m in df["mode"]], lw=0, alpha=.85); a.set_yscale("log"); a.set_xlabel("depth-consistent points <10 cm (final pose)"); a.set_ylabel("final RRE (deg)"); a.axhline(5, color="0.5", lw=.5, ls="--"); letter(a, "e")
    a = fig.add_subplot(gs[1, 2]); X = ["median_scene_depth", "fov_coverage", "mean_conf", "sky_frac", "ground_frac"]; xs = np.arange(5)
    for k, (m, c, lab) in enumerate(((df.success, "#009E73", "successes"), (~df.success, "#D55E00", "failures"))):
        d = df[m]; a.bar(xs + (k - .5) * .38, [d[c_].median() / df[c_].median() for c_ in X], .38, color=c, label=lab)
    a.axhline(1, color="0.4", lw=.5); a.set_xticks(xs); a.set_xticklabels(["depth", "coverage", "conf.", "sky", "ground"], rotation=25); a.set_ylabel("median / overall median"); a.set_ylim(0, 2.0); a.legend(fontsize=6, loc="upper right"); letter(a, "f")
    handles = [plt.Line2D([], [], marker="o", ls="", color=OC[o], ms=4) for o in D.OUTCOMES]; fig.legend(handles, ["success", "degraded", "translation failure", "rotation failure", "rotation flip"], loc="lower center", ncol=5, fontsize=6.5, bbox_to_anchor=(0.5, -0.02))
    save(fig, "fig4_failure_analysis")

# ---------------------------------------------------------------- Fig 5: path map + regimes
def fig5():
    seq, Twb, path = D.world_path(); ps = path[df.frame.values]; fig = plt.figure(figsize=(7.2, 4.0)); gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1, 1], wspace=0.35)
    a = fig.add_subplot(gs[0, 0]); a.plot(path[:, 0], path[:, 1], color="0.8", lw=.8, zorder=1)
    a.scatter(ps[:, 0], ps[:, 1], s=14, c=[OC[m] for m in df["mode"]], lw=0, zorder=2)
    for nm, m, c in (("open field", df.open_field.values, "#E69F00"), ("close wall", df.close_wall.values, "#CC79A7")): a.scatter(ps[m, 0], ps[m, 1], s=46, facecolors="none", edgecolors=c, lw=.7, zorder=3, label=nm)
    a.set_aspect("equal"); a.set_xlabel("east (m)"); a.set_ylabel("north (m)"); a.legend(fontsize=6, loc="lower left", title="regime rings", title_fontsize=6, bbox_to_anchor=(0.0, 0.0)); letter(a, "a", 0.0, 1.02)
    handles = [plt.Line2D([], [], marker="o", ls="", color=OC[o], ms=4, label=l) for o, l in zip(D.OUTCOMES, ["success", "degraded", "translation f.", "rotation f.", "flip"])]; a.add_artist(a.legend(handles=handles, fontsize=5.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3))
    a2 = fig.add_subplot(gs[0, 1]); order = np.arange(n); a2.scatter(order, df.rte_final, s=4, c=[OC[m] for m in df["mode"]], lw=0); a2.set_yscale("log"); a2.set_xlabel("evaluated frame index"); a2.set_ylabel("final RTE (m)"); a2.axhline(2, color="0.5", lw=.5, ls="--")
    for nm, m, c in (("open", df.open_field.values, "#E69F00"), ("wall", df.close_wall.values, "#CC79A7")): a2.scatter(order[m], np.full(m.sum(), 0.0035), marker="|", s=18, color=c, lw=.8)
    a2.set_ylim(0.003, 30); letter(a2, "b"); a2.text(0.02, 0.97, "ticks: regime frames", transform=a2.transAxes, fontsize=5.5, va="top")
    a3 = fig.add_subplot(gs[0, 2]); sk = df.sky_frac; gr = df.ground_frac; a3.scatter(sk, df.median_scene_depth, s=6, c=[OC[m] for m in df["mode"]], lw=0); a3.set_yscale("log"); a3.set_xlabel("sky fraction"); a3.set_ylabel("median LiDAR depth in FOV (m)"); a3.axhline(2, color="0.5", lw=.5, ls="--"); a3.axvline(.4, color="0.5", lw=.5, ls="--"); letter(a3, "c")
    a3.text(0.97, 0.45, "open field (right of dashed line)\nrecall 48%", fontsize=6, color="#B07800", transform=a3.transAxes, ha="right"); a3.text(0.97, 0.2, "close wall (below dashed line,\nno sky) recall 12%", fontsize=6, color="#8A4A78", transform=a3.transAxes, ha="right")
    save(fig, "fig5_path_regimes")

# ---------------------------------------------------------------- Fig 6: confidence as failure detector + validation
def fig6():
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw=dict(wspace=0.5))
    y = df.success.values.astype(int); fpr, tpr, _ = roc_curve(y, df.mean_conf); auc = roc_auc_score(y, df.mean_conf); bs = [roc_auc_score(y[i], df.mean_conf.values[i]) for i in [rng.integers(0, n, n) for _ in range(400)] if 0 < y[i].sum() < n]; lo, hi = np.percentile(bs, [2.5, 97.5])
    a = axs[0]; a.plot(fpr, tpr, color="k", lw=1.2); a.plot([0, 1], [0, 1], color="0.6", lw=.5, ls="--"); a.set_xlabel("false positive rate"); a.set_ylabel("true positive rate"); a.text(0.55, 0.15, f"AUC {auc:.2f}\n95% CI [{lo:.2f}, {hi:.2f}]", fontsize=6.5); letter(a, "a")
    a = axs[1]; bins = np.linspace(0, 0.6, 25); a.hist(df.mean_conf[df.success], bins=bins, color="#009E73", alpha=.7, label="success"); a.hist(df.mean_conf[~df.success], bins=bins, color="#D55E00", alpha=.7, label="failure"); a.set_xlabel("mean per-point confidence"); a.set_ylabel("frames"); a.legend(fontsize=6); letter(a, "b")
    a = axs[2]; bins = np.linspace(0, 1, 21)
    for k, c, l in (("gt", "k", "GT extrinsic"), ("final", C["final"], "full DRS-VPT"), ("transformer", C["transformer"], "transformer only")): a.hist(df[f"depth_inlier_{k}"].dropna(), bins=bins, histtype="step", lw=1.1, color=c, label=l)
    a.set_xlabel("depth-consistent points <10 cm"); a.set_ylabel("frames"); a.legend(fontsize=5.8); letter(a, "c")
    save(fig, "fig6_detector_validation")

if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5, fig6): f()
