"""v2 publication figures (7.2 in wide, pdf + 300 dpi png, panel letters, Okabe-Ito palette). Data = existing CSVs / caches only.   python3 scarf_v2_figures.py"""
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import numpy as np, pandas as pd, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import spearmanr
import scarf_v2_data as S
A = S.A; seq, Tcam, path = S.seq, S.Tcam, S.path; m = S.met
OUT = S.V2 / "figures"; OUT.mkdir(parents=True, exist_ok=True)
C = {"gt_main": "#0072B2", "gt_no_submap_scale": "#009E73", "gt_no_scale_opt": "#E69F00", "pert_0.1m_1deg": "#999999", "pert_0.3m_3deg": "#D55E00", "kiss": "#CC79A7"}; BAD, GOOD, REF = "#D55E00", "#009E73", "#56B4E9"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "lines.linewidth": 1.1, "savefig.dpi": 300, "figure.dpi": 150})
def letters(axs, dx=-0.13, dy=1.07):
    for a, l in zip(np.ravel(axs), "abcdefgh"): a.text(dx, dy, l, transform=a.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")
def save(fig, name): fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight"); fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=300); plt.close(fig); print("saved", name, flush=True)
def callout(ax, xy, xytext, txt, col="k", **kw): ax.annotate(txt, xy=xy, xytext=xytext, fontsize=6.3, color=col, arrowprops=dict(arrowstyle="->", color=col, lw=0.7), ha=kw.get("ha", "left"), va=kw.get("va", "center"), textcoords=kw.get("tc", "data"))
g = m.loc["gt_main"]; o = m.loc["oracle_gt_depth"]; kdg = S.kd[S.kd.run == "gt_main"].sort_values("t").reset_index(drop=True); smg = S.smt[S.smt.run == "gt_main"].sort_values("submap").reset_index(drop=True)
rc = S.recon_cache("gt_main"); ref = S.ref()
def topdown(ax, X, c, s=0.15, **kw): o_ = np.argsort(c) if kw.pop("order", True) else None; ax.scatter(X[o_, 0] if o_ is not None else X[:, 0], X[o_, 1] if o_ is not None else X[:, 1], c=c[o_] if o_ is not None else c, s=s, linewidths=0, rasterized=True, **kw)
def ax_map(ax): ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); [ax.spines[s].set_visible(False) for s in ax.spines]
def img(ax, im, title=None): ax.imshow(im); ax.axis("off"); ax.set_title(title, fontsize=5.6, pad=2) if title else None
def dcm(d, vmax): return cv2.applyColorMap(np.clip(d / vmax * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)[:, :, ::-1]
# ============================================================ Fig 1 overview + qualitative
def fig1():
    fig = plt.figure(figsize=(7.2, 5.6)); gs = fig.add_gridspec(3, 6, height_ratios=[1.6, 1, 1], hspace=0.22, wspace=0.06, left=0.03, right=0.97, top=0.93, bottom=0.05)
    a = fig.add_subplot(gs[0, 0:2]); b = fig.add_subplot(gs[0, 2:4]); c = fig.add_subplot(gs[0, 4:6])
    k = S.ref_thin(); X = ref["xyz"][k]; rgb = ref["rgb"][k] / 255.0; ok = np.abs(X[:, 2] - np.median(X[:, 2])) < 6
    a.scatter(X[ok, 0], X[ok, 1], c=rgb[ok] * 0.75, s=0.2, linewidths=0, rasterized=True); ids = S.poses("gt_main")[1]; a.plot(path[:, 0], path[:, 1], color="w", lw=2.4); a.plot(path[:, 0], path[:, 1], color=C["gt_main"], lw=1.2)
    anc = path[ids[[5 * j + 3 for j in range(29)]]]; a.scatter(anc[:, 0], anc[:, 1], c=[matplotlib.colors.hsv_to_rgb([(j * .137) % 1, .55, 1]) for j in range(29)], s=9, edgecolors="k", linewidths=0.3, zorder=5)
    a.set_title("official reference, GT path,\n29 submap anchors", fontsize=6.3); ax_map(a); a.text(path[0, 0], path[0, 1] + 1.0, "start", fontsize=6, color="w", ha="center")
    e = rc["err"].astype(np.float32); Xr = rc["xyz"]; sel = np.random.default_rng(0).choice(len(e), 400000, replace=False); sc = None
    o_ = np.argsort(e[sel]); sc = b.scatter(Xr[sel][o_, 0], Xr[sel][o_, 1], c=np.clip(e[sel][o_] * 100, 0, 20), s=0.15, cmap="magma", vmin=0, vmax=20, linewidths=0, rasterized=True); ax_map(b); b.set_title(f"map accuracy error\nmedian {g.accuracy_median_m * 100:.1f}, mean {g.accuracy_mean_m * 100:.1f} cm", fontsize=6.3)
    cb = fig.colorbar(sc, ax=b, fraction=0.04, pad=0.0); cb.set_label("cm (clipped at 20)", fontsize=5.5); cb.ax.tick_params(labelsize=5.5)
    dC = rc["dC"].astype(np.float32); vis = rc["vis"]; kk = S.ref_thin(); d_ = np.where(vis[kk], np.clip(dC[kk] * 100, 0, 20), np.nan); okk = ~np.isnan(d_)
    c.scatter(X[~okk, 0], X[~okk, 1], c="#bbbbbb", s=0.15, linewidths=0, rasterized=True); o2 = np.argsort(d_[okk]); sc2 = c.scatter(X[okk][o2, 0], X[okk][o2, 1], c=d_[okk][o2], s=0.15, cmap="magma", vmin=0, vmax=20, linewidths=0, rasterized=True); ax_map(c)
    c.set_title(f"completeness (grey: never viewed,\n{100 * (1 - g.viewed_frac):.0f}% of reference)", fontsize=6.3)
    ks = kdg.sort_values("absrel").reset_index(drop=True); picks = [("best", ks.iloc[0]), ("median", ks.iloc[len(ks) // 2]), ("90th pct", ks.iloc[int(.9 * len(ks))]), ("worst", ks.iloc[-1])]
    # qualitative strip: 4 keyframes x (RGB / DA3 / PROVIDED / relative error) as 2 rows
    ax_rgb = [fig.add_subplot(gs[1, i]) for i in range(6)]; ax_d = [fig.add_subplot(gs[2, i]) for i in range(6)]
    for i, (nm, row) in enumerate(picks[:3]):
        k_ = int(row.frame); z = np.load(S.E / "gt_main/depth" / f"depth_{row.key}.npz"); p = z["depth"].astype(np.float32) * A.fscale(z); gd = cv2.resize(seq.depth(k_), (504, 504), interpolation=cv2.INTER_NEAREST); v = (gd > .3) & (gd < A.SKY); vm = float(np.clip(np.percentile(gd[v], 98), 2, 15))
        pc, gc = dcm(p, vm), dcm(gd, vm); pc[~v] = gc[~v] = 70; er = cv2.applyColorMap(np.clip(np.abs(p - gd) / np.maximum(gd, .3) / .5 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_MAGMA)[:, :, ::-1]; er[~v] = 70
        img(ax_rgb[2 * i], cv2.cvtColor(cv2.resize(seq.image(k_), (504, 504)), cv2.COLOR_BGR2RGB), f"{nm}: frame {k_}\nAbsRel {row.absrel:.3f}"); img(ax_rgb[2 * i + 1], pc, f"DA3 x scale\n(turbo 0-{vm:.0f} m)"); img(ax_d[2 * i], gc, "PROVIDED depth"); img(ax_d[2 * i + 1], er, "relative error 0-50%")
    letters([a, b, c], dx=0.0, dy=1.12); fig.text(0.03, 0.62, 'd', fontsize=9, fontweight='bold'); fig.text(0.03, 0.31, 'e', fontsize=9, fontweight='bold')
    fig.text(0.5, 0.005, "d, e: three keyframes (best, median, 90th percentile AbsRel) of 146; sky / far field > 100 m masked (grey). All depth and reference data PROVIDED; map and DA3 depth ESTIMATED; error maps DERIVED.", ha="center", fontsize=5.8, color="#444")
    save(fig, "v2_fig1_overview_qualitative")
# ============================================================ Fig 2 quantitative
def fig2():
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.4)); fig.subplots_adjust(hspace=0.42, wspace=0.32); a, b, c, d = ax.ravel()
    x = np.arange(3); w = 0.25; vals = {"ScaRF whole region": [g.f1_3cm, g.f1_5cm, g.f1_10cm], "ScaRF viewed region": [g.f1_3cm_viewed, g.f1_5cm_viewed, g.f1_10cm_viewed], "oracle: PROVIDED depth, viewed": [o.f1_3cm_viewed, o.f1_5cm_viewed, o.f1_10cm_viewed]}
    for i, (kname, v) in enumerate(vals.items()): bars = a.bar(x + (i - 1) * w, v, w, color=["#9bc4e2", C["gt_main"], "#bbbbbb"][i], label=kname); [a.text(r.get_x() + r.get_width() / 2, r.get_height() + .01, f"{h:.2f}", ha="center", fontsize=5.5) for r, h in zip(bars, v)]
    a.set_xticks(x); a.set_xticklabels(["F1@3 cm", "F1@5 cm", "F1@10 cm"]); a.set_ylim(0, 1.35); a.set_ylabel("F-score"); a.legend(frameon=False, loc="upper left", fontsize=5.8, ncol=1); a.set_title("F-score: the oracle row bounds what the metric can reach")
    callout(a, (1 + 0 * w, g.f1_5cm_viewed), (1.45, 1.17), "primary metric: F1@5 cm viewed = %.3f" % g.f1_5cm_viewed, C["gt_main"])
    f = S.fcur; fm = f[f.run == "gt_main"]; fo = f[f.run == "oracle_gt_depth"]; thr = fm.thr_m * 100
    b.plot(thr, fm.precision, color=C["gt_main"], label="precision (accuracy)"); b.plot(thr, fm.recall_viewed, color="#E69F00", label="recall, viewed"); b.plot(thr, fm.recall_whole, color="#E69F00", ls="--", label="recall, whole"); b.plot(fo.thr_m * 100, fo.precision, color="#999", ls=":", label="oracle precision")
    b.axvline(5, color="#888", lw=0.5, ls=":"); b.set_xlim(0, 30); b.set_xlabel("threshold (cm)"); b.set_ylabel("fraction"); b.legend(frameon=False, fontsize=5.8, loc="center right", bbox_to_anchor=(1.0, 0.3)); b.set_title("precision / recall vs threshold")
    callout(b, (5, g.precision_5cm), (8, 0.08), f"P@5 = {g.precision_5cm:.2f}\nR@5 viewed = {g.recall_5cm_viewed:.2f}", "k")
    e = np.sort(rc["err"].astype(np.float32)) * 100; q = np.arange(1, len(e) + 1) / len(e); c.plot(e[::2000], q[::2000], color=C["gt_main"]); c.set_xlim(0, 40); c.set_xlabel("accuracy error (cm)"); c.set_ylabel("CDF over map points"); c.set_title("heavy-tailed accuracy error")
    c.axvline(g.accuracy_median_m * 100, color=GOOD, lw=0.7, ls="--"); c.axvline(g.accuracy_mean_m * 100, color=BAD, lw=0.7, ls="--"); c.text(g.accuracy_median_m * 100 + .5, 0.12, f"median {g.accuracy_median_m * 100:.1f} cm", color=GOOD, fontsize=6); c.text(g.accuracy_mean_m * 100 + .5, 0.35, f"mean {g.accuracy_mean_m * 100:.1f} cm\n(tail)", color=BAD, fontsize=6)
    r = S.pd.read_csv(S.DEL / "depth_by_range.csv"); r = r[r.run == "gt_main"]; lab = [f"{int(a_)}-{int(b_)}" for a_, b_ in zip(r.range_lo_m, r.range_hi_m)]; bars = d.bar(range(len(r)), r.absrel, color=[C["gt_main"] if v < 0.2 else BAD for v in r.absrel]); d.set_xticks(range(len(r))); d.set_xticklabels(lab, rotation=40); d.set_xlabel("PROVIDED depth range (m)"); d.set_ylabel("AbsRel (DA3 x frame scale)")
    d.axhline(g.depth_absrel_mean, color="k", lw=0.6, ls=":"); d.text(len(r) - 0.5, g.depth_absrel_mean + .015, f"mean over keyframes {g.depth_absrel_mean:.3f}", ha="right", fontsize=6); d.set_title("depth error grows with range"); callout(d, (7, r.absrel.iloc[-1]), (-0.3, .5), "far field 40-100 m: %.2f\n(AbsRel x3 the near field)" % r.absrel.iloc[-1], BAD)
    letters(ax); fig.text(0.5, -0.01, f"GT poses, DA3-BASE, 146 keyframes, observable region <= 12 m of the path (official reference). One run, no seeds: no error bars on map metrics.", ha="center", fontsize=5.8, color="#444"); save(fig, "v2_fig2_quantitative")
# ============================================================ Fig 3 scale-step ablation
def fig3():
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.4)); fig.subplots_adjust(hspace=0.45, wspace=0.34); a, b, c, d = ax.ravel(); runs = ["gt_main", "gt_no_submap_scale", "gt_no_scale_opt"]; lab = ["frame + submap\nscale (default)", "frame scale\nonly", "no scale\noptimisation"]
    x = np.arange(3); w = 0.26
    for i, (col, nm) in enumerate([("f1_3cm_viewed", "F1@3"), ("f1_5cm_viewed", "F1@5"), ("f1_10cm_viewed", "F1@10")]):
        v = [m.loc[r, col] for r in runs]; bars = a.bar(x + (i - 1) * w, v, w, color=["#cfe3f3", "#4c9fd1", "#08507f"][i], label=nm); [a.text(r_.get_x() + r_.get_width() / 2, r_.get_height() + .008, f"{h:.2f}", ha="center", fontsize=5.3) for r_, h in zip(bars, v)]
    a.set_xticks(x); a.set_xticklabels(lab); a.set_ylim(0, 1.2); a.set_ylabel("F1, viewed region"); a.legend(frameon=False, ncol=3, loc="upper right", fontsize=5.8); a.set_title("H1 refuted: the submap step does not raise F1")
    callout(a, (0, m.loc["gt_main", "f1_5cm_viewed"]), (0.45, 0.95), "default 0.560 < 0.593 (frame only)", BAD)
    sc, orc = smg.scale_applied.values, smg.scale_oracle.values; rho, p = spearmanr(sc, orc); b.plot([.9, 1.15], [.9, 1.15], color="#aaa", lw=.6, ls="--"); b.scatter(sc, orc, s=10, color=C["gt_main"], edgecolors="w", linewidths=.3, zorder=3); b.set_xlabel("scale applied by ScaRF"); b.set_ylabel("oracle scale (uses reference)"); b.set_title(f"applied vs oracle: Spearman {rho:.2f} (p = {p:.3f}, n = 29)")
    j = int(np.argmax(sc)); callout(b, (sc[j], orc[j]), (0.92, 1.12), f"submap {j}: applied {sc[j]:.3f},\noracle {orc[j]:.3f}", BAD)
    dm = (smg.med_err_after - smg.med_err_before).values * 100; order = np.argsort(dm); c.bar(range(29), dm[order], color=[GOOD if v < 0 else BAD for v in dm[order]]); c.axhline(0, color="k", lw=.5); c.set_xlabel("submaps sorted by change"); c.set_ylabel("median error change (cm)"); c.set_title(f"scale step: better in {int((dm < 0).sum())}/29, worse in {int((dm > 0).sum())}/29")
    callout(c, (28, dm[order][-1]), (14, dm.max() * .8), f"submap {int(np.argmax(dm))}: {dm.max():+.1f} cm", BAD)
    for j in range(29): d.plot([0, 1], [smg.med_err_before[j] * 100, smg.med_err_after[j] * 100], color=(GOOD if dm[j] < 0 else BAD), alpha=.6, lw=.7)
    d.set_xticks([0, 1]); d.set_xticklabels(["scale 1\n(before)", "ScaRF scale\n(after)"]); d.set_ylabel("median distance to reference (cm)"); d.set_yscale("log"); d.set_title(f"per-submap median error: pooled {g.submap_med_err_before_m * 100:.2f} > {g.submap_med_err_after_m * 100:.2f} cm")
    letters(ax); fig.text(0.5, -0.01, "Single run per row, no seeds: F1 differences of 0.02-0.03 are indicative only. DA3 receives the GT extrinsics (my inference: little scale inconsistency is left). Oracle scale is a diagnostic, never an input.", ha="center", fontsize=5.6, color="#444"); save(fig, "v2_fig3_scale_ablation")
# ============================================================ Fig 4 pose source
def fig4():
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.4)); fig.subplots_adjust(hspace=0.45, wspace=0.34); a, b, c, d = ax.ravel(); runs = ["gt_main", "pert_0.1m_1deg", "pert_0.3m_3deg", "kiss"]; nm = {"gt_main": "GT", "pert_0.1m_1deg": "0.1 m / 1 deg", "pert_0.3m_3deg": "0.3 m / 3 deg", "kiss": "KISS-ICP"}
    ate = np.array([max(m.loc[r, "ate_sim3_m"], 0.01) for r in runs]); f1 = np.array([m.loc[r, "f1_5cm_viewed"] for r in runs]); a.plot(ate, f1, "-", color="#888", lw=.7, zorder=1)
    for r, x_, y_ in zip(runs, ate, f1): a.scatter(x_, y_, s=40, color=C[r], zorder=3, edgecolors="k", linewidths=.4); a.text(x_ * 1.15, y_ + .02, nm[r], fontsize=6.3)
    a.set_xscale("log"); a.set_xlabel("pose ATE Sim(3) (m; GT plotted at 0.01)"); a.set_ylabel("F1@5 cm viewed"); a.set_ylim(0, 0.7); a.set_title("map quality falls monotonically with pose error (H2)"); callout(a, (2.12, .146), (.2, .08), "KISS-ICP: ATE 2.12 m,\npath x1.11 -> F1 0.146", C["kiss"])
    x = np.arange(4); pb = [m.loc[r, "precision_5cm"] for r in runs]; rb = [m.loc[r, "recall_5cm_viewed"] for r in runs]; b.bar(x - .18, pb, .36, color="#4c9fd1", label="precision@5"); b.bar(x + .18, rb, .36, color="#E69F00", label="recall@5 (viewed)"); b.set_xticks(x); b.set_xticklabels([nm[r] for r in runs], rotation=15); b.set_ylim(0, 1.05); b.legend(frameon=False, fontsize=5.8, ncol=2, loc="upper center"); b.set_title("noise costs precision, recall less")
    callout(b, (2 - .18, pb[2]), (.2, .82), "0.3 m / 3 deg: precision 0.527 > 0.237,\nrecall 0.599 > 0.526", "k")
    rng = np.random.default_rng(0); rr = []
    for r in runs:
        v = S.kd[S.kd.run == r].absrel.values; bs = [rng.choice(v, len(v)).mean() for _ in range(2000)]; rr.append((v.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)))
    rr = np.array(rr); c.bar(x, rr[:, 0], .55, color=[C[r] for r in runs], yerr=[rr[:, 0] - rr[:, 1], rr[:, 2] - rr[:, 0]], capsize=2, error_kw=dict(lw=.7)); c.set_xticks(x); c.set_xticklabels([nm[r] for r in runs], rotation=15); c.set_ylabel("depth AbsRel (mean, 95% bootstrap CI)"); c.set_title("depth degrades with the pose input\n(CI over 146 keyframes, not over seeds)")
    sd = [m.loc[r, "submap_scale_std"] for r in runs]; d.bar(x, sd, .55, color=[C[r] for r in runs]); [d.text(i, v + .005, f"{v:.3f}", ha="center", fontsize=6) for i, v in enumerate(sd)]; d.set_xticks(x); d.set_xticklabels([nm[r] for r in runs], rotation=15); d.set_ylabel("std of submap scales"); d.set_title("the scale step absorbs pose error as scale")
    letters(ax); fig.text(0.5, -0.01, "Noise = i.i.d. per-frame Gaussian on GT poses (seed 0), harsher for local fusion than smooth drift. ScaRF has no pose correction in file mode (use_slam: false, no loop closure).", ha="center", fontsize=5.6, color="#444"); save(fig, "v2_fig4_pose_source")
# ============================================================ Fig 5 failure analysis
def fig5():
    fig = plt.figure(figsize=(7.2, 6.2)); gs = fig.add_gridspec(3, 3, height_ratios=[1.0, 1.05, 1.25], hspace=0.6, wspace=0.28, left=0.07, right=0.97, top=0.95, bottom=0.06)
    ks = kdg.sort_values("absrel", ascending=False).reset_index(drop=True); worst = ks.iloc[:3]
    for i, (_, row) in enumerate(worst.iterrows()):
        k_ = int(row.frame); z = np.load(S.E / "gt_main/depth" / f"depth_{row.key}.npz"); p = z["depth"].astype(np.float32) * A.fscale(z); gd = cv2.resize(seq.depth(k_), (504, 504), interpolation=cv2.INTER_NEAREST); v = (gd > .3) & (gd < A.SKY); vm = float(np.clip(np.percentile(gd[v], 98), 2, 15)); pc, gc = dcm(p, vm), dcm(gd, vm); pc[~v] = gc[~v] = 70
        sub = gs[0, i].subgridspec(1, 3, wspace=0.04)
        for j, (im, ttl) in enumerate([(cv2.cvtColor(cv2.resize(seq.image(k_), (504, 504)), cv2.COLOR_BGR2RGB), "RGB"), (pc, "DA3"), (gc, "PROVIDED")]):
            aa = fig.add_subplot(sub[0, j]); img(aa, im, ttl)
            if j == 1: aa.text(0.5, 1.28, f"frame {k_}: AbsRel {row.absrel:.3f}", transform=aa.transAxes, ha="center", fontsize=6.5, fontweight="bold")
    fig.text(0.02, 0.955, "a", fontsize=9, fontweight="bold"); fig.text(0.5, 0.775, "glazed windows. PROVIDED depth sees through the glass, DA3 predicts the pane (by inspection of the images)", ha="center", fontsize=5.8, color=BAD)
    b = fig.add_subplot(gs[1, 0:2]); b.hist(kdg.absrel, bins=36, color=C["gt_main"]); b.axvline(kdg.absrel.mean(), color="k", lw=.6, ls=":"); [b.axvline(v, color=BAD, lw=.8) for v in worst.absrel]; b.set_xlabel("AbsRel per keyframe"); b.set_ylabel("keyframes"); b.set_title(f"b  depth outliers (mean {kdg.absrel.mean():.3f}, worst {worst.absrel.iloc[0]:.2f})", fontsize=7, loc="left")
    callout(b, (worst.absrel.iloc[0] - .005, 3), (.22, 12), "three of the four worst:\nglazed windows", BAD)
    c = fig.add_subplot(gs[1, 2]); cl = S.cls.sort_values("accuracy_median_m", ascending=False).head(8); c.barh(range(len(cl)), cl.accuracy_median_m * 100, color=[BAD if v > .1 else C["gt_main"] for v in cl.accuracy_median_m]); c.set_yticks(range(len(cl))); c.set_yticklabels([n[:16] for n in cl["name"]], fontsize=5.8); c.invert_yaxis(); c.set_xlabel("median accuracy error (cm)"); c.set_title("c  error by class\n(DERIVED labels)", fontsize=7, loc="left")
    d = fig.add_subplot(gs[2, 0:2]); e = rc["err"].astype(np.float32); X = rc["xyz"]; gx, gy = np.floor(X[:, 0] / 2).astype(int), np.floor(X[:, 1] / 2).astype(int); df = pd.DataFrame(dict(gx=gx, gy=gy, e=e)).groupby(["gx", "gy"]).e.agg(["median", "count"]).reset_index(); df = df[df["count"] > 1500].sort_values("median", ascending=False)
    sel = np.random.default_rng(0).choice(len(e), 300000, replace=False); o_ = np.argsort(e[sel]); d.scatter(X[sel][o_, 0], X[sel][o_, 1], c=np.clip(e[sel][o_] * 100, 0, 20), s=.15, cmap="magma", vmin=0, vmax=20, linewidths=0, rasterized=True); lab = []
    for q, (_, r) in enumerate(df.head(5).iterrows()): d.add_patch(plt.Rectangle((r.gx * 2, r.gy * 2), 2, 2, fill=False, ec="#56B4E9", lw=1.0)); d.text(r.gx * 2 + 1, r.gy * 2 + 1, str(q + 1), color="#56B4E9", fontsize=6.5, ha="center", va="center", fontweight="bold"); lab.append(f"{q + 1}: {r['median'] * 100:.0f} cm")
    d.plot(path[:, 0], path[:, 1], color="w", lw=.5); ax_map(d); d.set_title("d  worst 2 m cells by median error", fontsize=6.5, loc="left"); d.set_xlabel("  ".join(lab), fontsize=6)
    f_ = fig.add_subplot(gs[2, 2]); _, idk, Tk = S.poses("kiss"); pe = S.pose_err("kiss"); f_.plot(path[:, 0], path[:, 1], color="k", lw=1.2, label="GT"); f_.plot(Tk[:, :3, 3][:, 0], Tk[:, :3, 3][:, 1], color=C["kiss"], lw=1.0, label="KISS-ICP"); sc = f_.scatter(Tk[:, :3, 3][:, 0], Tk[:, :3, 3][:, 1], c=pe, s=5, cmap="viridis", zorder=3); ax_map(f_); f_.legend(frameon=False, fontsize=5.6, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2); fig.colorbar(sc, ax=f_, fraction=.05, pad=.01).set_label("position error (m)", fontsize=5.8)
    f_.set_title("e  pose collapse: ATE 2.12 m,\nF1@5 0.560 > 0.146", fontsize=6.5, loc="left")
    fig.text(0.5, 0.01, "The KISS-ICP row is a pose-source failure, not a mapping failure: same DA3 depth and scale steps. Single run per row.", ha="center", fontsize=5.8, color="#444"); save(fig, "v2_fig5_failure_analysis")
if __name__ == "__main__":
    which = sys.argv[1:] or ["1", "2", "3", "4", "5"]
    for w in which: {"1": fig1, "2": fig2, "3": fig3, "4": fig4, "5": fig5}[w]()
