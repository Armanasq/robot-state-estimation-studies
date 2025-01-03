"""LAPS v2 publication figures: 6 multi-panel figures, 7.2 in wide (double column), pdf + png (300 dpi), Okabe-Ito palette.  python3 laps_v2_figures.py -> deliverables/v2/figures/"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from scipy.spatial import cKDTree
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "common"))
import laps_analysis as A
CACHE, RUNS, KEY = A.CACHE, A.RUNS, A.KEY; FIG = HERE / "deliverables/v2/figures"; FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.3, "legend.frameon": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "figure.dpi": 150, "pdf.fonttype": 42, "axes.grid": False})
CB = {"laps": "#0072B2", "randret": "#D55E00", "sampoff": "#009E73", "randboth": "#E69F00", "t50": "#CC79A7"}; NM = {"laps": "LAPS (shipped)", "randret": "random retention", "sampoff": "sampling off", "randboth": "random + sampling off", "t50": "threshold 50"}
ERR = LinearSegmentedColormap.from_list("err", ["#2ec4e6", "#6fdca8", "#f6e27a", "#f2994a", "#d9480f"]); AGE = LinearSegmentedColormap.from_list("age", ["#7b4fd1", "#0072B2", "#009E73", "#e0b000"])
SDFM = LinearSegmentedColormap.from_list("sdf", ["#D55E00", "#f2c4a0", "#f7f7f7", "#a9d4f0", "#0072B2"])
W = 7.2
def panel(ax, s, dx=-0.16, dy=1.04): ax.text(dx, dy, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")
def save(fig, n): fig.savefig(FIG / f"{n}.pdf", bbox_inches="tight"); fig.savefig(FIG / f"{n}.png", bbox_inches="tight", dpi=300); plt.close(fig); print("wrote", n, flush=True)
def callout(ax, xy, xytext, text, c="k", **kw): ax.annotate(text, xy=xy, xytext=xytext, fontsize=6.3, color=c, arrowprops=dict(arrowstyle="-|>", lw=0.7, color=c, shrinkA=1, shrinkB=1), ha=kw.get("ha", "left"), va=kw.get("va", "center"), textcoords=kw.get("tc", "data"))
sm = A.load_snapshot_metrics().set_index(["run", "frame"]); FM = pd.read_csv(HERE / "deliverables/metrics.csv").set_index("run"); fg = pd.read_csv(CACHE / "forgetting_curves.csv"); ps = pd.read_csv(CACHE / "pool_stats.csv"); rep = json.load(open(CACHE / "report_numbers.json"))
ref = np.load(RUNS / "ref_official_12m_lidar0.npy"); path = A.load_path(); tp = cKDTree(path); frames = sorted(f for (r, f) in sm.index if r == "laps")
def snap(run, fr): return np.load(CACHE / "snap" / run / f"snap_{fr:04d}.npz")
def dump(run, fr): return np.load(RUNS / KEY[run][1] / "dumps" / f"snap_{fr:04d}.npz")
rng = np.random.default_rng(0); sub = np.sort(rng.choice(len(ref), 350_000, replace=False)); XL, YL = (-22, 25), (-13, 32)
def td(ax, X, c, s=0.4, **kw):
    o = np.argsort(X[:, 2]); sc = ax.scatter(X[o, 0], X[o, 1], c=np.asarray(c)[o], s=s, linewidths=0, rasterized=True, **kw); ax.set_aspect("equal"); ax.set_xlim(XL); ax.set_ylim(YL); ax.set_xticks([]); ax.set_yticks([]); [sp.set_visible(False) for sp in ax.spines.values()]; return sc
def crop(z, r=13.0):
    V, F = z["V"].astype(float), z["F"]; k = (tp.query(V)[0] < r)[F].all(1); u = np.unique(F[k]); return V[u], z["dv"].astype(float)[u]
zf = snap("laps", 588); Vf, dvf = crop(zf); drf = zf["dr"].astype(np.float32)

# ===================================================================== fig 1: overview and qualitative
def fig1():
    fig = plt.figure(figsize=(W, 6.0)); gs = fig.add_gridspec(2, 2, hspace=0.12, wspace=0.02)
    ax = fig.add_subplot(gs[0, 0]); sc = td(ax, Vf, np.clip(dvf * 100, 0, 15), 0.6, cmap=ERR, vmin=0, vmax=15); ax.plot(path[:, 0], path[:, 1], color="k", lw=0.7); ax.plot(*path[0, :2], "ko", ms=3); ax.set_title("final LAPS surface: error vs official reference", loc="left", fontsize=6.6); panel(ax, "a", 0.0, 0.93)
    cb = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.01, shrink=0.7); cb.set_label("error (cm)", fontsize=6); cb.ax.tick_params(labelsize=5.5); callout(ax, (3.5, 24), (6, 29), "walls and thin structures:\nlargest errors", "#8c2d04"); ax.text(-21, -11.5, "black line: GT trajectory (PROVIDED)", fontsize=5.8)
    ax = fig.add_subplot(gs[0, 1]); sc = td(ax, ref[sub], np.clip(drf[sub] * 100, 0, 15), 0.25, cmap=ERR, vmin=0, vmax=15); ax.set_title("reference: distance to the mesh (unmapped = red)", loc="left", fontsize=6.6); panel(ax, "b", 0.0, 0.93)
    for r in (4, 8, 12):
        th = np.linspace(0, 2 * np.pi, 200); c = path[300]; ax.plot(c[0] + r * np.cos(th), c[1] + r * np.sin(th), color="k", lw=0.4, ls=":")
    callout(ax, (path[300][0] + 8.5, path[300][1] + 8.5), (8, 29), "recall collapses\nbeyond ~4 m", "#8c2d04"); ax.text(-21, -11.5, "dotted: 4, 8, 12 m around frame 300", fontsize=5.8)
    d = dump("laps", 299); ax = fig.add_subplot(gs[1, 0]); S = d["slice_h_sdf"]; sp = float(d["slice_h_spacing"]); o = d["slice_h_origin"]; ext = [o[0], o[0] + (S.shape[0] - 1) * sp, o[1], o[1] + (S.shape[1] - 1) * sp]
    ax.imshow(S.T, origin="lower", extent=ext, cmap=SDFM, norm=TwoSlopeNorm(0, -0.3, 0.3), interpolation="bilinear"); X, Y = np.meshgrid(np.linspace(ext[0], ext[1], S.shape[0]), np.linspace(ext[2], ext[3], S.shape[1]), indexing="ij"); ax.contour(X, Y, np.nan_to_num(S, nan=1), [0], colors="k", linewidths=0.6)
    ii, jj = np.where(~np.isnan(S)); ax.plot(*d["robot_pos"][:2], "k^", ms=4); ax.set_xlim(o[0] + ii.min() * sp - 1, o[0] + ii.max() * sp + 1); ax.set_ylim(o[1] + jj.min() * sp - 1, o[1] + jj.max() * sp + 1); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]; ax.set_title("SDF at sensor height, frame 300; black = zero set", loc="left", fontsize=6.6); panel(ax, "c", 0.0, 0.93)
    ax.text(d["robot_pos"][0] + 0.8, d["robot_pos"][1] + 0.8, "robot", fontsize=6); ax.text(0.02, 0.02, "blank = not mapped (90 %); blue outside, red inside", fontsize=5.8, transform=ax.transAxes)
    ax = fig.add_subplot(gs[1, 1]); P = d  # replay pool density at frame 584
    d5 = dump("laps", 584); Pp = d5["pool_pos"]; ax.hexbin(Pp[:, 0], Pp[:, 1], gridsize=70, extent=(*XL, *YL), bins="log", cmap="magma_r", mincnt=1, linewidths=0, rasterized=True); ax.set_aspect("equal"); ax.set_xlim(XL); ax.set_ylim(YL); ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
    ax.plot(path[:, 0], path[:, 1], color="#0072B2", lw=0.6); ax.set_title(f"replay pool density, frame 585 (12.4 M; 300 k shown)", loc="left", fontsize=6.6); panel(ax, "d", 0.0, 0.93)
    fig.text(0.5, 0.06, f"final map vs official reference: F@10 cm {FM.loc['laps'].fscore_10cm:.3f}, precision {FM.loc['laps'].precision_10cm:.3f}, recall {FM.loc['laps'].recall_10cm:.3f}, accuracy median {100 * FM.loc['laps'].accuracy_median_m:.1f} cm (TartanGround P0000, 589 scans, GT poses, seed 42)", ha="center", fontsize=6.6)
    save(fig, "fig1_overview_qualitative")

# ===================================================================== fig 2: quantitative
def fig2():
    fig = plt.figure(figsize=(W, 4.6)); gs = fig.add_gridspec(2, 3, hspace=0.6, wspace=0.62)
    ax = fig.add_subplot(gs[0, 0]); fx = np.array(frames)
    for c, col, ls in (("precision_10cm", "#56B4E9", "--"), ("recall_10cm", "#E69F00", "--"), ("fscore_10cm", "#0072B2", "-")): ax.plot(fx, sm.loc["laps"][c].values, ls, color=col, lw=1.4, label=c.split("_")[0] if c != "fscore_10cm" else "F-score")
    ax.set_xlabel("frame"); ax.set_ylabel("@ 10 cm"); ax.set_ylim(0, 1.2); ax.set_yticks([0, .2, .4, .6, .8, 1]); ax.legend(loc="upper center", ncol=3, fontsize=5.5, columnspacing=0.8, handlelength=1.5); ax.set_title("growth of the map's quality", loc="left", fontsize=7); panel(ax, "a")
    callout(ax, (588, sm.loc[("laps", 588)].fscore_10cm), (300, 0.12), "final F = 0.664", "#0072B2"); ax.axvline(104, color="#999", lw=0.5, ls=":"); ax.text(108, 0.28, "early region\nmapped", fontsize=5.5, color="#555")
    ax = fig.add_subplot(gs[0, 1]); runs = ["laps", "randret", "sampoff", "t50"]; w = 0.2
    for i, m in enumerate(("precision_10cm", "recall_10cm", "fscore_10cm")):
        for j, r in enumerate(runs): ax.bar(i + (j - 1.5) * w, FM.loc[r][m], w * 0.92, color=CB[r], label=NM[r] if i == 0 else None)
    ax.set_xticks(range(3)); ax.set_xticklabels(["precision", "recall", "F-score"]); ax.set_ylim(0.4, 0.9); ax.set_ylabel("@ 10 cm, seed 42"); ax.legend(loc="upper center", ncol=2, fontsize=5.5, bbox_to_anchor=(0.5, 1.02)); ax.set_title("final maps, four arms", loc="left", fontsize=7, pad=10); panel(ax, "b")
    ax = fig.add_subplot(gs[0, 2]); dv = np.sort(dvf * 100); ax.plot(dv, np.linspace(0, 1, len(dv)), color="#0072B2", lw=1.4, label="accuracy (mesh to ref)"); dr = np.sort(drf[sub] * 100); ax.plot(dr, np.linspace(0, 1, len(dr)), color="#D55E00", lw=1.4, label="completeness (ref to mesh)")
    ax.set_xscale("log"); ax.set_xlim(0.5, 300); ax.axvline(5, color="#888", lw=0.5, ls=":"); ax.axvline(10, color="#888", lw=0.5, ls=":"); ax.set_xlabel("distance (cm)"); ax.set_ylabel("cumulative share"); ax.legend(loc="upper left", fontsize=5.5); ax.set_title("error distributions", loc="left", fontsize=7); panel(ax, "c")
    callout(ax, (10, 0.67), (30, 0.3), "accuracy: 76.7 % within 10 cm", "#0072B2"); callout(ax, (10, 0.585), (30, 0.12), "completeness: 58.5 % within 10 cm", "#D55E00")
    ax = fig.add_subplot(gs[1, 0]); sd = {"LAPS": ["laps", "seed_laps_s1", "seed_laps_s2"], "T=50": ["t50", "seed_T50_s1", "seed_T50_s2"]}
    for i, (k, runs_) in enumerate(sd.items()):
        v = [FM.loc[r].fscore_10cm for r in runs_]; ax.scatter(np.full(3, i) + np.array([-0.08, 0, 0.08]), v, s=14, color=CB["laps" if i == 0 else "t50"], zorder=3, label="seeds 42, 1, 2" if i == 0 else None); ax.plot([i - 0.2, i + 0.2], [np.mean(v)] * 2, color="k", lw=0.8)
    for k, c in (("randret", "randret"), ("sampoff", "sampoff")): ax.scatter([2 if k == "randret" else 3], [FM.loc[k].fscore_10cm], s=14, color=CB[c], zorder=3)
    ax.set_xticks(range(4)); ax.set_xticklabels(["LAPS", "T=50", "random\nretention", "sampling\noff"], fontsize=6); ax.set_ylabel("F@10 cm"); ax.set_ylim(0.62, 0.8); ax.axhspan(0.650, 0.680, color="#0072B2", alpha=0.1); ax.set_title("seed spread of the final map", loc="left", fontsize=7); panel(ax, "d")
    callout(ax, (1, 0.765), (1.1, 0.79), "0.765", "#CC79A7", ha="left"); ax.text(1.6, 0.668, "LAPS seed range", fontsize=5.5, color="#0072B2")
    ax = fig.add_subplot(gs[1, 1]); r = sm.loc["laps"]; ax.plot(fx, r.n_tri.values / 1e3, color="#555", lw=1.4); ax.set_ylabel("triangles (k)"); ax.set_xlabel("frame"); ax2 = ax.twinx(); ax2.plot([f for f in fx if f <= 584], ps[ps.run == "laps"].set_index("frame").loc[[f for f in fx if f <= 584]].pool_total / 1e6, color="#0072B2", lw=1.4); ax2.set_ylabel("pool (M samples)", color="#0072B2", labelpad=3); ax2.spines["right"].set_visible(True); ax.set_title("mesh and replay pool growth", loc="left", fontsize=7); panel(ax, "e")
    ax = fig.add_subplot(gs[1, 2]); mv = [("proxy GT\n0.1 m mesh", FM.loc["laps"].proxy_fscore_10cm), ("official\n0.1 m mesh", FM.loc["laps"].fscore_10cm), ("official\n0.05 m mesh", 0.810)]
    ax.bar(range(3), [v for _, v in mv], color=["#bbbbbb", "#0072B2", "#56B4E9"], width=0.6); ax.set_xticks(range(3)); ax.set_xticklabels([k for k, _ in mv], fontsize=4.9); ax.set_ylim(0.4, 0.9); ax.set_ylabel("F@10 cm"); [ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=6) for i, (_, v) in enumerate(mv)]
    ax.set_title("scoring dominates: resolution", loc="left", fontsize=7); panel(ax, "f"); callout(ax, (1.7, 0.81), (-0.3, 0.84), "finer mesh: +0.15\n(0.05 m run, seed 42)", "#555")
    save(fig, "fig2_quantitative")

# ===================================================================== fig 3: replay pool and retention
def fig3():
    fig = plt.figure(figsize=(W, 4.4)); gs = fig.add_gridspec(2, 2, hspace=0.5, wspace=0.34); H = {}
    for k in ("laps", "randret"): z = np.load(CACHE / f"pool_{k}.npz"); H[k] = (z["frames"], z["hist"])
    ax = fig.add_subplot(gs[0, 0]); h = H["laps"][1][-1]; hr = H["randret"][1][-1]; x = np.arange(len(h)); ax.bar(x, h / 1e3, width=1, color=AGE(x / 588.0), linewidth=0); ax.plot(x, hr / 1e3, color="k", lw=0.7, label="random retention")
    ax.axvspan(0, 100, color="k", alpha=0.07); ax.set_xlabel("frame at which the sample entered the pool"); ax.set_ylabel("samples (k)"); ax.set_title("pool composition at the end (12.4 M samples)", loc="left", fontsize=7); ax.legend(loc="upper right"); panel(ax, "a")
    callout(ax, (50, h[:100].max() / 1e3 * 0.9), (170, h.max() / 1e3 * 0.8), "26.4 % of the final pool\nentered in frames 1-100", "k")
    ax = fig.add_subplot(gs[0, 1]); st = ps.set_index(["run", "frame"])
    for k in ("laps", "randret"): d = ps[ps.run == k]; ax.plot(d.frame, 100 * d.frac_pool_from_first100, color=CB[k], lw=1.4, label=NM[k])
    ax.set_xlabel("snapshot frame"); ax.set_ylabel("% of pool from frames 1-100"); ax.legend(); ax.set_title("old data in the pool over time", loc="left", fontsize=7); panel(ax, "b"); ax.text(300, 55, f"L1 difference of the final composition: {100 * rep['survival']['l1_share_diff_final']:.2f} %", fontsize=6)
    ax = fig.add_subplot(gs[1, 0]); dl = dump("laps", 584); dr_ = dump("randret", 584)
    ax.hist(dl["pool_weight"], bins=60, range=(0, 2), histtype="step", color=CB["laps"], lw=1.2, density=True, label="LAPS: retained weights"); ax.hist(dr_["pool_weight"], bins=60, range=(-3, 3), histtype="step", color=CB["randret"], lw=1.0, density=True, label="random: randn weights")
    ax.set_xlabel("retention weight"); ax.set_ylabel("density"); ax.set_xlim(-3, 3); ax.legend(loc="upper left"); ax.set_title("retention weight of kept samples", loc="left", fontsize=7); panel(ax, "c")
    ax = fig.add_subplot(gs[1, 1]); pa = path
    for k, d in (("laps", dl), ("randret", dr_)): rg = np.linalg.norm(d["pool_pos"] - pa[d["pool_frame"]], axis=1); ax.hist(rg, bins=60, range=(0, 41), histtype="step", color=CB[k], lw=1.3, density=True, label=f"{NM[k]}: mean {rg.mean():.2f} m")
    ax.set_xlabel("distance of a kept sample to its insertion pose (m)"); ax.set_ylabel("density"); ax.legend(); ax.set_title("the ranking selects the same population as chance", loc="left", fontsize=7); panel(ax, "d")
    save(fig, "fig3_replay_pool")

# ===================================================================== fig 4: uncertainty dead code
def fig4():
    fig = plt.figure(figsize=(W, 4.4)); gs = fig.add_gridspec(2, 2, hspace=0.5, wspace=0.34); d = dump("laps", 584); u = d["pool_unc"]
    ax = fig.add_subplot(gs[0, 0]); c, e = np.histogram(u, bins=np.linspace(0, 1050, 106)); ax.bar(e[:-1], c, width=np.diff(e), align="edge", color="#6a8fb8", linewidth=0); ax.set_yscale("log"); ax.set_ylim(0.5, c.max() * 4)
    ax.axvline(980, color="#D55E00", lw=2); ax.axvline(100, color="k", lw=0.8, ls=":"); ax.axvline(50, color="#CC79A7", lw=1, ls="--"); ax.set_xlabel("uncertainty score of a pool sample"); ax.set_ylabel("samples"); ax.set_title("score distribution vs the shipped threshold", loc="left", fontsize=7); panel(ax, "a")
    callout(ax, (975, 30), (520, 3e3), "shipped threshold 980:\n0.000 % of the pool above", "#D55E00"); callout(ax, (100, 1.2e3), (250, 4e2), "score ceiling = 1/0.01 = 100", "k"); callout(ax, (52, 1.5e5), (180, 1.5e5), "T = 50 (extra run): 3.6 %", "#CC79A7")
    ax = fig.add_subplot(gs[0, 1])
    for k in ("laps", "t50"): d_ = ps[ps.run == k]; ax.plot(d_.frame, 100 * d_.frac_unc_above_50, color=CB[k], lw=1.4, label=f"{NM[k]}: share above 50")
    ax.plot(ps[ps.run == "laps"].frame, 100 * ps[ps.run == "laps"].frac_unc_above_thresh, color="#D55E00", lw=2, label="LAPS: share above 980"); ax.set_xlabel("snapshot frame"); ax.set_ylabel("% of the pool flagged uncertain"); ax.legend(loc="center right"); ax.set_title("how much of the pool the branch would sample", loc="left", fontsize=7); panel(ax, "b")
    ax = fig.add_subplot(gs[1, 0]); fm = {k: pd.read_csv(RUNS / dd / "frames.csv") for k, dd in (("laps", "laps_probe"), ("sampoff", "ablation_sampling"))}
    for k, f in fm.items(): ax.plot(f.frame, f.mem_alloc_MB / 1024, color=CB[k], lw=1.4, label=NM[k] + (" (sampling on)" if k == "laps" else ""))
    ax.set_xlabel("frame"); ax.set_ylabel("GPU memory allocated (GiB)"); ax.legend(); ax.set_title("the dead branch is not free", loc="left", fontsize=7); panel(ax, "c"); callout(ax, (588, FM.loc["laps"].end_gpu_alloc_MB / 1024), (150, 1.5), f"+{(FM.loc['laps'].end_gpu_alloc_MB - FM.loc['sampoff'].end_gpu_alloc_MB) / 1024:.2f} GiB at the end,\nidentical meshes (40/40 cmp)", "k")
    ax = fig.add_subplot(gs[1, 1]); items = [("LAPS\nsampling on", FM.loc["laps"].fscore_10cm), ("sampling\noff", FM.loc["sampoff"].fscore_10cm)]; ax.bar([0, 1], [v for _, v in items], color=[CB["laps"], CB["sampoff"]], width=0.55); ax.set_ylim(0.6, 0.72); ax.set_xticks([0, 1]); ax.set_xticklabels([k for k, _ in items], fontsize=6); ax.set_ylabel("F@10 cm")
    [ax.text(i, v + 0.002, f"{v:.4f}", ha="center", fontsize=6) for i, (_, v) in enumerate(items)]; ax.set_title("same maps with and without it", loc="left", fontsize=7); panel(ax, "d"); ax.text(0.5, 0.703, "difference 1e-4 = random mesh-sampling noise", ha="center", fontsize=5.8, color="#555")
    save(fig, "fig4_uncertainty_dead_code")

# ===================================================================== fig 5: ablation and forgetting
def fig5():
    fig = plt.figure(figsize=(W, 4.6)); gs = fig.add_gridspec(2, 2, hspace=0.5, wspace=0.34); ax = fig.add_subplot(gs[0, 0]); ci = {"laps": (95.5, 92.0, 97.6), "randret": (94.5, 91.8, 96.5), "t50": (92.6, 88.4, 95.0)}
    for k in ("laps", "randret", "sampoff", "t50"):
        f = fg[fg.run == k]; ax.plot(f.frame, 100 * f.persist10, color=CB[k], lw=1.4 if k != "sampoff" else 1.0, ls="--" if k == "sampoff" else "-", label=NM[k])
    for j, k in enumerate(("laps", "randret", "t50")): v, lo, hi = ci[k]; ax.errorbar(596 + 6 * j, v, yerr=[[v - lo], [hi - v]], fmt="o", ms=2.5, color=CB[k], lw=0.9, capsize=1.5)
    ax.set_xlim(100, 625); ax.set_xlabel("snapshot frame"); ax.set_ylabel("persistence @10 cm (%)"); ax.legend(loc="lower left", ncol=2, fontsize=5.6); ax.set_title("does the early region survive?", loc="left", fontsize=7); panel(ax, "a"); ax.text(560, 99, "final, 95 % CI", fontsize=5.5, ha="center")
    ax = fig.add_subplot(gs[0, 1]); rows = [("LAPS - random", 1.08, -1.65, 4.04, CB["laps"]), ("LAPS - T = 50", 3.06, -1.04, 7.07, CB["t50"])]
    for i, (lab, v, lo, hi, c) in enumerate(rows): ax.errorbar(v, i, xerr=[[v - lo], [hi - v]], fmt="o", color=c, capsize=2, lw=1.2)
    ax.axvline(0, color="k", lw=0.7); ax.set_yticks([0, 1]); ax.set_yticklabels([r[0] for r in rows]); ax.set_ylim(-0.6, 1.6); ax.set_xlabel("paired difference in persistence (points), 95 % CI"); ax.set_title("paired differences (2 m block bootstrap)", loc="left", fontsize=7); panel(ax, "b", -0.25); ax.text(0.5, 1.4, "both intervals include 0", fontsize=6, color="#555")
    ax = fig.add_subplot(gs[1, 0]); R = np.array([[sm.loc[("laps", f)][f"rec10_bin{b}"] for f in frames] for b in range(10)]); im = ax.imshow(R, aspect="auto", origin="lower", cmap="viridis", extent=[frames[0], 588, -0.5, 9.5], vmin=0, vmax=1); ax.set_xlabel("snapshot frame"); ax.set_ylabel("age bin (0 = first 10 %)"); cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label("recall @10 cm", fontsize=6); cb.ax.tick_params(labelsize=5.5)
    ax.set_title("recall per region over time, LAPS", loc="left", fontsize=7); panel(ax, "c"); callout(ax, (330, 0), (150, 3.3), "bin 0: ~0.9 right after it is mapped,\n~0.55 at the end (largest drop, 41 pts;\n38 pts with random retention)", "w", ha="left")
    ax = fig.add_subplot(gs[1, 1])
    for k in ("laps", "randret", "t50"): f = fg[fg.run == k]; ax.plot(f.frame, 100 * f.early_recall10, color=CB[k], lw=1.4, label=NM[k])
    ax.set_xlabel("snapshot frame"); ax.set_ylabel("early-region recall @10 cm (%)"); ax.legend(loc="center right"); ax.set_title("recall of the first 100 frames' region", loc="left", fontsize=7); panel(ax, "d"); ax.text(300, 37, "net change = forgetting minus\nimprovement from later coverage", fontsize=5.6, color="#555")
    save(fig, "fig5_ablation_forgetting")

# ===================================================================== fig 6: failure analysis
def fig6():
    fig = plt.figure(figsize=(W, 4.8)); gs = fig.add_gridspec(2, 3, hspace=0.55, wspace=0.5); ft = np.load(CACHE / "ref_features.npz"); nd = ft["near_dist"].astype(np.float32); ok = drf < 0.10; z = ref[:, 2]
    ax = fig.add_subplot(gs[0, 0]); bins = np.arange(0, 13, 2); rc = [ok[(nd >= a) & (nd < b)].mean() * 100 for a, b in zip(bins[:-1], bins[1:])]; ax.bar(bins[:-1] + 1, rc, 1.7, color=["#0072B2" if v > 55 else "#D55E00" for v in rc]); ax.set_xlabel("distance to the nearest pose (m)"); ax.set_ylabel("recall @10 cm (%)"); ax.set_title("range", loc="left", fontsize=7); panel(ax, "a")
    [ax.text(b + 1, v + 2, f"{v:.0f}", ha="center", fontsize=5.8) for b, v in zip(bins[:-1], rc)]; callout(ax, (5, rc[2] + 3), (4.2, 58), "ring spacing: 10 cm at\n2.9 m, 17 cm at 5 m", "#8c2d04")
    ax = fig.add_subplot(gs[0, 1]); zb = np.array([-1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 7]); rz = [ok[(z >= a) & (z < b)].mean() * 100 for a, b in zip(zb[:-1], zb[1:])]; lab = ["-1.5..-0.5", "-0.5..0.5", "0.5..1.5", "1.5..2.5", "2.5..3.5", ">3.5"]; ax.barh(range(6), rz, color=["#0072B2" if v > 55 else "#D55E00" for v in rz]); ax.set_yticks(range(6)); ax.set_yticklabels(lab); ax.set_xlabel("recall @10 cm (%)"); ax.set_ylabel("height z (m)")
    [ax.text(v + 2, i, f"{v:.0f}", va="center", fontsize=5.8) for i, v in enumerate(rz)]; ax.set_xlim(0, 105); ax.set_title("height (beam +-15 deg)", loc="left", fontsize=7); panel(ax, "b", -0.35)
    ax = fig.add_subplot(gs[0, 2]); ob = ft["obs"]; ed = [0, 1, 5, 20, 50, 1e9]; lb = ["0", "1-4", "5-19", "20-49", ">=50"]; ro = [ok[(ob >= a) & (ob < b)].mean() * 100 for a, b in zip(ed[:-1], ed[1:])]; ax.bar(range(5), ro, color=["#D55E00" if v < 55 else "#0072B2" for v in ro]); ax.set_xticks(range(5)); ax.set_xticklabels(lb); ax.set_xlabel("frames that observed the cell"); ax.set_ylabel("recall @10 cm (%)"); ax.set_title("observation count", loc="left", fontsize=7); panel(ax, "c")
    [ax.text(i, v + 2, f"{v:.0f}", ha="center", fontsize=5.8) for i, v in enumerate(ro)]; ax.text(0, ro[0] + 12, f"{100 * (ob == 0).mean():.0f} % of\nthe reference", ha="center", fontsize=5.5, color="#555")
    ax = fig.add_subplot(gs[1, 0]); ds = ft["d_scan"].astype(np.float32); sup = ds < 0.10; cats = [("LiDAR return\nwithin 10 cm", ok[sup].mean() * 100), ("no return\nwithin 10 cm", ok[~sup].mean() * 100)]; ax.bar([0, 1], [c for _, c in cats], color=["#0072B2", "#D55E00"], width=0.55); ax.set_xticks([0, 1]); ax.set_xticklabels([n for n, _ in cats], fontsize=6); ax.set_ylabel("mesh recall @10 cm (%)")
    [ax.text(i, c + 2, f"{c:.0f}", ha="center", fontsize=6) for i, (_, c) in enumerate(cats)]; ax.set_ylim(0, 100); ax.set_title(f"input support ({100 * sup.mean():.0f} % of the reference)", loc="left", fontsize=7); panel(ax, "d"); ax.text(0.5, 90, f"{100 * (~ok & sup).sum() / (~ok).sum():.0f} % of the misses have a return", ha="center", fontsize=5.8)
    ax = fig.add_subplot(gs[1, 1:]); miss = ~ok; ii = sub[miss[sub]]; ii = ii[:: max(1, len(ii) // 90_000)]; hit = sub[ok[sub]][::6]; ax.scatter(ref[hit, 0], ref[hit, 1], s=0.3, c="#bdbdbd", linewidths=0, rasterized=True); ax.scatter(ref[ii, 0], ref[ii, 1], s=0.3, c="#D55E00", linewidths=0, rasterized=True, alpha=0.6); ax.plot(path[:, 0], path[:, 1], color="k", lw=0.6)
    ax.set_aspect("equal"); ax.set_xlim(XL); ax.set_ylim(-13, 38); ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]; ax.set_title("missed (vermillion) vs recalled (grey) reference points, top view", loc="left", fontsize=7); panel(ax, "e", 0.0, 0.95)
    callout(ax, (3, 26), (-12, 35.5), "roofs, upper walls: above the +15 deg beam", "#8c2d04"); callout(ax, (-16, 14), (-21, 30), "far floor: beyond 4-6 m", "#8c2d04")
    save(fig, "fig6_failure_analysis")

if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5, fig6): f()
