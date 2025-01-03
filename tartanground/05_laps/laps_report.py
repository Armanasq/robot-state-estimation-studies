"""LAPS report: figures (pdf + png, serif, light) and the numbers file that evaluation.md quotes.   python3 laps_report.py   (needs laps_analysis.py to have been run: cache/ + deliverables/metrics.csv)
Writes deliverables/figures/fig*.pdf|png and cache/report_numbers.json."""
import sys, json, glob
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, TwoSlopeNorm
from scipy.spatial import cKDTree
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import laps_analysis as A
CACHE, DEL, RUNS, KEY = A.CACHE, A.DEL, A.RUNS, A.KEY; FIG = DEL / "figures"; FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif", "figure.facecolor": "white", "axes.facecolor": "#fbfbfa", "axes.edgecolor": "#555", "axes.grid": True, "grid.color": "#e3e3e0", "grid.linewidth": 0.6,
                     "font.size": 8.5, "axes.titlesize": 9.5, "legend.fontsize": 7.5, "legend.frameon": False, "savefig.dpi": 220, "axes.spines.top": False, "axes.spines.right": False})
C = {"laps": "#1f4e79", "randret": "#c0504d", "sampoff": "#6aa84f", "randboth": "#e69138", "t50": "#8e44ad"}
NAME = {"laps": "LAPS (shipped)", "randret": "random retention", "sampoff": "sampling off", "randboth": "random ret. + sampling off", "t50": "LAPS, T = 50 (sampling active)"}
def save(fig, n): fig.savefig(FIG / f"{n}.pdf", bbox_inches="tight"); fig.savefig(FIG / f"{n}.png", bbox_inches="tight"); plt.close(fig); print("wrote", n, flush=True)
def snap(run, fr): return np.load(CACHE / "snap" / run / f"snap_{fr:04d}.npz")
def dump(run, fr): return np.load(RUNS / KEY[run][1] / "dumps" / f"snap_{fr:04d}.npz")
sm = A.load_snapshot_metrics(); N = {}; ref = A.load_ref(); path = A.load_path(); frames = sorted(sm[sm.run == "laps"].frame.unique())
def topdown(ax, X, c, s=0.5, **kw):
    o = np.argsort(X[:, 2]); sc = ax.scatter(X[o, 0], X[o, 1], c=np.asarray(c)[o], s=s, linewidths=0, rasterized=True, **kw); ax.set_aspect("equal"); ax.set_xlim(-23, 26); ax.set_ylim(-14, 33); return sc
def style_map(ax, title): ax.set_title(title); ax.grid(False); ax.set_xticks([]); ax.set_yticks([])

# ---------------------------------------------------------------- fig1: incremental surface growth
def fig1():
    fs = [29, 89, 179, 299, 449, 588]; fig = plt.figure(figsize=(7.4, 4.4), constrained_layout=True); gs = fig.add_gridspec(2, 6, height_ratios=[0.55, 1])
    for i, fr in enumerate(fs):
        ax = fig.add_subplot(gs[0, i]); z = snap("laps", fr); V = z["V"]; sc = topdown(ax, V, V[:, 2], s=0.25, cmap="viridis", vmin=-1.3, vmax=4.0); k = min(fr, 588); ax.plot(path[:k + 1, 0], path[:k + 1, 1], color="#d62728", lw=0.9); ax.plot(*path[k, :2], "o", color="#d62728", ms=3)
        style_map(ax, f"frame {fr + 1}"); ax.title.set_fontsize(8)
    cb = fig.colorbar(sc, ax=fig.axes[:6], orientation="horizontal", fraction=0.05, pad=0.02, aspect=50); cb.set_label("height z (m, frame-0 LiDAR frame); red = trajectory so far", fontsize=7.5)
    ax = fig.add_subplot(gs[1, :3]); d = sm[sm.run == "laps"].sort_values("frame")
    for k, ls in ((5, "--"), (10, "-")):
        ax.plot(d.frame, d[f"precision_{k}cm"], ls, color="#3b7dd8", label=f"precision@{k} cm"); ax.plot(d.frame, d[f"recall_{k}cm"], ls, color="#d9822b", label=f"recall@{k} cm"); ax.plot(d.frame, d[f"fscore_{k}cm"], ls, color="k", lw=1.3, label=f"F-score@{k} cm")
    ax.set_xlabel("frame (snapshot)"); ax.set_ylabel("score vs official reference"); ax.set_title("(b) accuracy of the growing map"); ax.legend(ncol=2, loc="lower right"); ax.set_ylim(0, 1)
    ax = fig.add_subplot(gs[1, 3:]); ax.plot(d.frame, d.area_m2, color="#1f4e79"); ax.set_ylabel("mesh area (m$^2$)", color="#1f4e79"); ax.set_xlabel("frame (snapshot)"); ax.set_title("(c) surface area and error")
    a2 = ax.twinx(); a2.plot(d.frame, d.accuracy_median_m * 100, color="#c0504d"); a2.plot(d.frame, d.accuracy_mean_m * 100, "--", color="#c0504d"); a2.set_ylabel("accuracy: median (solid) / mean (dashed), cm", color="#c0504d"); a2.grid(False); a2.spines["right"].set_visible(True)
    fig.suptitle("Fig. 1  Incremental neural surface reconstruction: LAPS mesh every 15 frames (ESTIMATED), scored against the official reference", fontsize=9, weight="bold"); save(fig, "fig1_mesh_growth")
    N["growth"] = {int(r.frame): dict(f10=r.fscore_10cm, p10=r.precision_10cm, r10=r.recall_10cm, area=r.area_m2) for r in d.itertuples() if int(r.frame) in (14, 89, 299, 584, 588)}

# ---------------------------------------------------------------- fig2: SDF cross-sections
def _crop(S, o, sp, pad=2.0, minw=8.0):
    ok = ~np.isnan(S); ii, jj = np.where(ok); lo = o[:2] + np.array([ii.min(), jj.min()]) * sp - pad; hi = o[:2] + np.array([ii.max(), jj.max()]) * sp + pad; return lo, hi
def fig2():
    import open3d as o3d
    fig, axs = plt.subplots(2, 2, figsize=(7.4, 6.6), constrained_layout=True, gridspec_kw=dict(width_ratios=[1, 1.35])); norm = TwoSlopeNorm(0, -0.3, 0.3)
    for r, fr in enumerate([149, 449]):
        z = dump("laps", fr); m = o3d.io.read_triangle_mesh(str(RUNS / KEY["laps"][1] / "snapshots" / f"mesh_{fr:04d}.ply")); V, F = np.asarray(m.vertices), np.asarray(m.triangles); c, h = z["robot_pos"], z["heading"]
        o = z["slice_h_origin"]; sp = float(z["slice_h_spacing"]); S = z["slice_h_sdf"]; ax = axs[r, 0]; ext = [o[0] - sp / 2, o[0] + (S.shape[0] - .5) * sp, o[1] - sp / 2, o[1] + (S.shape[1] - .5) * sp]
        im = ax.imshow(S.T, origin="lower", extent=ext, cmap="RdBu_r", norm=norm, interpolation="nearest"); X, Y = np.meshgrid(o[0] + np.arange(S.shape[0]) * sp, o[1] + np.arange(S.shape[1]) * sp, indexing="ij"); ax.contour(X, Y, np.nan_to_num(S, nan=1), [0], colors="k", linewidths=0.8)
        seg = A.plane_section(V, F, np.array([0, 0, 1.0]), float(c[2])); [ax.plot(s[:, 0], s[:, 1], color="#1a9850", lw=0.5, alpha=.9) for s in seg[::2]] if len(seg) else None
        rp = ref[np.abs(ref[:, 2] - c[2]) < 0.06]; ax.scatter(rp[:, 0], rp[:, 1], s=0.5, c="#ff7f00", linewidths=0, rasterized=True); ax.plot(*c[:2], "k^", ms=5); ax.set_aspect("equal"); ax.set_title(f"({'ab'[r]}1) horizontal slice z = {c[2]:.2f} m, frame {fr + 1}", fontsize=8.5); ax.grid(False)
        lo, hi = _crop(S, o, sp); ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
        ax2 = axs[r, 1]; S = z["slice_v_sdf"]; ax2.set_title(f"({'ab'[r]}2) vertical slice along the heading (u, z), frame {fr + 1}", fontsize=8.5); ax2.grid(False)
        ext = [-15 - sp / 2, 15 + sp / 2, -7.5 - sp / 2, 7.5 + sp / 2]; ax2.imshow(S.T, origin="lower", extent=ext, cmap="RdBu_r", norm=norm, interpolation="nearest"); U, Z = np.meshgrid(np.arange(S.shape[0]) * sp - 15, np.arange(S.shape[1]) * sp - 7.5, indexing="ij"); ax2.contour(U, Z, np.nan_to_num(S, nan=1), [0], colors="k", linewidths=0.8)
        n = np.array([-h[1], h[0], 0.0]); seg = A.plane_section(V, F, n, float(n @ c)); P = seg - c; uz = np.stack([P[..., 0] * h[0] + P[..., 1] * h[1], P[..., 2]], -1); [ax2.plot(s[:, 0], s[:, 1], color="#1a9850", lw=0.5) for s in uz[::2]]
        rd = ref - c; sel = np.abs(rd @ n) < 0.06; ax2.scatter((rd[sel] @ h), rd[sel, 2], s=0.5, c="#ff7f00", linewidths=0, rasterized=True); ax2.plot(0, 0, "k^", ms=5); ax2.set_aspect("equal")
        ok = ~np.isnan(S); ii = np.where(ok.any(1))[0]; ax2.set_xlim(ii.min() * sp - 15 - 1.5, ii.max() * sp - 15 + 1.5); ax2.set_ylim(-2.5, 5.0)
        for a_ in (ax, ax2): a_.set_xlabel("m (x or u)", fontsize=7.5); a_.tick_params(labelsize=7)
    cb = fig.colorbar(im, ax=axs, location="bottom", shrink=0.55, pad=0.03, aspect=40); cb.set_label("signed distance (m): blue = inside / behind the surface, red = free space; white = not mapped (NaN: fewer than 8 grid corners)", fontsize=7.5)
    axs[0, 1].plot([], [], "k-", label="SDF zero level set"); axs[0, 1].plot([], [], color="#1a9850", label="extracted mesh"); axs[0, 1].plot([], [], ".", color="#ff7f00", label="official reference (+/-6 cm slab)"); axs[0, 1].legend(loc="upper left", fontsize=7, facecolor="white", framealpha=.9)
    fig.suptitle("Fig. 2  SDF cross-sections of the hash-grid network (ESTIMATED) with mesh outline and official reference points (PROVIDED)", fontsize=9, weight="bold"); save(fig, "fig2_sdf_slices")

# ---------------------------------------------------------------- fig3: replay buffer distribution
def fig3():
    zl, zr = dump("laps", 584), dump("randret", 584); fig = plt.figure(figsize=(7.6, 6.8), constrained_layout=True); gs = fig.add_gridspec(3, 3, height_ratios=[1.3, 1, 1])
    for j, (z, t, key) in enumerate(((zl, "(a) LAPS: insertion frame", "age"), (zl, "(b) LAPS: retention weight", "w"), (zr, "(c) random retention: insertion frame", "age"))):
        ax = fig.add_subplot(gs[0, j]); P = z["pool_pos"]; sub = np.random.default_rng(0).choice(len(P), 120_000, replace=False)
        if key == "age": sc = topdown(ax, P[sub], z["pool_frame"][sub], s=0.2, cmap="turbo", vmin=0, vmax=584)
        else: sc = topdown(ax, P[sub], z["pool_weight"][sub], s=0.2, cmap="magma", vmin=0, vmax=1.8)
        style_map(ax, t); ax.title.set_fontsize(8); fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.01, orientation="horizontal").set_label("frame" if key == "age" else "$\\sigma^2_{dist}+b^2_{ang}$", fontsize=7)
    pl, pr = np.load(CACHE / "pool_laps.npz"), np.load(CACHE / "pool_randret.npz"); Hl = pl["hist"] / pl["hist"].sum(1, keepdims=True); Hr = pr["hist"] / pr["hist"].sum(1, keepdims=True); ext = [pl["frames"][0], pl["frames"][-1], 0, 589]
    ax = fig.add_subplot(gs[1, 0]); M = np.ma.masked_less_equal(Hl.T, 0); im = ax.imshow(M, origin="lower", aspect="auto", extent=ext, cmap="viridis", norm=LogNorm(1e-4, 3e-2)); ax.plot([0, 589], [0, 589], color="k", lw=0.5, ls=":"); ax.set_xlabel("snapshot frame"); ax.set_ylabel("insertion frame"); ax.set_title("(d) pool composition, LAPS", fontsize=8); ax.grid(False); fig.colorbar(im, ax=ax, fraction=0.05).set_label("share of pool", fontsize=7)
    ax = fig.add_subplot(gs[1, 1]); D = (Hl - Hr).T * 1e4; im = ax.imshow(np.ma.masked_where(Hl.T == 0, D), origin="lower", aspect="auto", extent=ext, cmap="PuOr", vmin=-4, vmax=4); ax.set_xlabel("snapshot frame"); ax.set_title("(e) share difference LAPS $-$ random", fontsize=8); ax.grid(False); fig.colorbar(im, ax=ax, fraction=0.05).set_label("$10^{-4}$ of pool", fontsize=7)
    ax = fig.add_subplot(gs[1, 2]); surv = {}
    for k, ls in (("laps", "-"), ("randret", "--"), ("t50", ":")):
        pz = np.load(CACHE / f"pool_{k}.npz"); F_, H = pz["frames"], pz["hist"]; base = np.array([H[np.argmax(F_ >= f), f] for f in range(F_[-1] + 1)]); s = H[-1, :F_[-1] + 1] / base; surv[k] = s; ax.plot(np.arange(len(s)), pd.Series(s).rolling(9, center=True, min_periods=1).mean(), ls, color=C[k], label=NAME[k], lw=1.4)
    ax.set_xlabel("insertion frame"); ax.set_ylabel("fraction in pool at frame 585"); ax.set_title("(f) survival of each frame's samples", fontsize=8); ax.legend(fontsize=6); ax.set_ylim(0, 1.05)
    N["survival"] = {k: dict(first100=float(np.nanmean(v[14:100])), last100=float(np.nanmean(v[480:584])), mean=float(np.nanmean(v[14:584]))) for k, v in surv.items()}; N["survival"]["max_abs_diff_laps_randret"] = float(np.nanmax(np.abs(surv["laps"] - surv["randret"]))); N["survival"]["l1_share_diff_final"] = float(np.abs(pl["hist"][-1] - pr["hist"][-1]).sum() / pl["hist"][-1].sum())
    ax = fig.add_subplot(gs[2, 0]); ax.hist(zl["pool_weight"], bins=80, color=C["laps"], alpha=.85, density=True); ax.set_xlabel("weight $\\sigma^2_{dist}+b^2_{ang}$"); ax.set_ylabel("density"); ax.set_title("(g) LAPS retained weights (ceiling 2)", fontsize=8)
    ps = pd.read_csv(CACHE / "pool_stats.csv"); ax = fig.add_subplot(gs[2, 1])
    for k, ls in (("laps", "-"), ("randret", "--"), ("t50", ":")): d = ps[ps.run == k]; ax.plot(d.frame, d.frac_pool_from_first100 * 100, ls, color=C[k], lw=1.4)
    ax.set_xlabel("frame"); ax.set_ylabel("% of pool from frames 1-100"); ax.set_title("(h) share of the oldest data", fontsize=8)
    path_ = A.load_path(); ax = fig.add_subplot(gs[2, 2])
    for k, z, ls in (("laps", zl, "-"), ("randret", zr, "--")): rg = np.linalg.norm(z["pool_pos"] - path_[z["pool_frame"]], axis=1); ax.hist(rg, bins=80, range=(0, 40), histtype="step", density=True, color=C[k], ls=ls, label=NAME[k], lw=1.4)
    ax.set_xlabel("range to insertion pose (m)"); ax.set_ylabel("density"); ax.set_title("(i) range of retained samples", fontsize=8); ax.legend(fontsize=6)
    N["pool"] = {k: dict(total=int(ps[ps.run == k].pool_total.iloc[-1]), first100=float(ps[ps.run == k].frac_pool_from_first100.iloc[-1]), w_mean=float(ps[ps.run == k].w_mean.iloc[-1]), range_mean=float(ps[ps.run == k].range_mean_m.iloc[-1]), range_p50=float(ps[ps.run == k].range_p50_m.iloc[-1])) for k in ("laps", "randret", "t50")}
    nc = pd.read_csv(CACHE / "normals_check.csv"); N["normals"] = {c: float(nc[c].mean()) for c in nc.columns if c != "frame"}; N["weight_std_retained"] = float(zl["pool_weight"].std())
    fig.suptitle("Fig. 3  Replay-buffer distribution (300k-sample subsample of the pool dumped by our wrapper; ESTIMATED internals)", fontsize=9, weight="bold"); save(fig, "fig3_replay_buffer")

def _identical(a, b):
    import filecmp; fa, fb = A.snapshot_files(RUNS / a), A.snapshot_files(RUNS / b); same = [filecmp.cmp(p, q, shallow=False) for (_, p), (_, q) in zip(fa, fb)]; return f"{sum(same)}/{len(same)}"
# ---------------------------------------------------------------- fig4: uncertainty heat map and the dead threshold
def fig4():
    fig = plt.figure(figsize=(7.6, 5.4), constrained_layout=True); gs = fig.add_gridspec(2, 3); ps = pd.read_csv(CACHE / "pool_stats.csv")
    for j, k in enumerate(("laps", "t50")):
        z = dump(k, 449); P = z["pool_pos"]; sub = np.random.default_rng(1).choice(len(P), 120_000, replace=False); ax = fig.add_subplot(gs[0, j]); sc = topdown(ax, P[sub], z["pool_unc"][sub], s=0.2, cmap="inferno", norm=LogNorm(1e-2, 100)); style_map(ax, f"({'ab'[j]}) pool uncertainty, {'T = 980' if k == 'laps' else 'T = 50'}, frame 450"); ax.title.set_fontsize(8)
        ax.contour([], [], [[0]]) if False else None
    fig.colorbar(sc, ax=fig.axes[:2], fraction=0.03, pad=0.02).set_label("score $1/(\\sum|\\nabla|^2+10^{-2})$ (log); max possible 100")
    ax = fig.add_subplot(gs[0, 2]); z = dump("laps", 449); u = z["pool_unc"]; ax.hist(np.log10(u), bins=100, color="#555", alpha=.85); ax.set_yscale("log"); ax.axvline(np.log10(50), color=C["t50"], lw=1.5, label="T = 50 (our run)"); ax.axvline(2.0, color="k", ls=":", lw=1, label="score ceiling 100")
    ax.axvline(np.log10(980), color="#d62728", lw=2, label="shipped T = 980"); ax.set_xlim(-2.2, 3.3); ax.set_xlabel("log$_{10}$ uncertainty"); ax.set_ylabel("samples (log)"); ax.set_title("(c) the shipped threshold lies above every score", fontsize=8); ax.legend(fontsize=6.5, loc="upper left")
    ax = fig.add_subplot(gs[1, 0]); 
    for k, lab, col in (("laps", "T = 980 (shipped)", "#d62728"), ("t50", "T = 50", C["t50"])): d = ps[ps.run == k]; ax.plot(d.frame, d.frac_unc_above_thresh * 100, color=col, label=lab)
    ax.set_xlabel("frame"); ax.set_ylabel("% of pool above threshold"); ax.set_title("(d) samples flagged uncertain", fontsize=8); ax.legend(fontsize=6.5)
    ax = fig.add_subplot(gs[1, 1]); 
    for k in ("laps", "t50"): d = ps[ps.run == k]; ax.plot(d.frame, d.unc_p99, color=C[k], label=f"99th pct, {NAME[k][:12]}"); ax.plot(d.frame, d.unc_p50, "--", color=C[k], label="median")
    ax.axhline(100, color="k", ls=":", lw=0.8); ax.set_yscale("log"); ax.set_xlabel("frame"); ax.set_ylabel("uncertainty score"); ax.set_title("(e) score quantiles over time", fontsize=8); ax.legend(fontsize=6)
    ax = fig.add_subplot(gs[1, 2]); m = sm.set_index(["run", "frame"]); fl = [f for f in frames if f in m.loc["laps"].index and f in m.loc["sampoff"].index]; dd = [m.loc[("laps", f), "fscore_10cm"] - m.loc[("sampoff", f), "fscore_10cm"] for f in fl]; dt = [m.loc[("t50", f), "fscore_10cm"] - m.loc[("laps", f), "fscore_10cm"] for f in fl if f in m.loc["t50"].index]
    ax.plot([f for f in fl if f in m.loc["t50"].index], np.array(dt) * 100, color=C["t50"], label="T50 $-$ LAPS"); ax.axhline(0, color="k", lw=0.6); ax.set_xlabel("frame"); ax.set_ylabel("$\\Delta$ F-score@10 cm (points)"); ax.set_title("(f) T50 minus shipped LAPS (seed 42)", fontsize=8); ax.legend(fontsize=6.5)
    N["unc"] = dict(max_score=float(ps[ps.run == "laps"].unc_max.max()), frac_980=float(ps[ps.run == "laps"].frac_unc_above_thresh.max()), frac_50_laps=float(ps[ps.run == "laps"].frac_unc_above_50.iloc[-1]), frac_t50_final=float(ps[ps.run == "t50"].frac_unc_above_thresh.iloc[-1]), frac_t50_max=float(ps[ps.run == "t50"].frac_unc_above_thresh.max()),
                    p50_laps_final=float(ps[ps.run == 'laps'].unc_p50.iloc[-1]), identical_meshes_laps_vs_sampoff=_identical("laps_probe", "ablation_sampling"), identical_meshes_randret_vs_randboth=_identical("ablation_retention", "ablation_random"), dF10_final_t50=float(dt[-1]))
    fig.suptitle("Fig. 4  Sampling-uncertainty heat map and the unreachable threshold (uncertainty exported by our wrapper, not by LAPS)", fontsize=9, weight="bold"); save(fig, "fig4_uncertainty")

# ---------------------------------------------------------------- forgetting numbers + fig5
def block_boot(runs, nb=300, seed=0):
    """paired spatial block bootstrap (2 m x 2 m blocks) of persistence at the final mesh and of recall of the early region"""
    ni = np.load(CACHE / "ref_features.npz")["near_idx"].astype(int) if (CACHE / "ref_features.npz").exists() else None; early = (cKDTree(path).query(ref)[1] < 100) if ni is None else ni < 100
    blk = (np.floor(ref[:, 0] / 2).astype(int) + 100) * 1000 + np.floor(ref[:, 1] / 2).astype(int) + 100; ub, inv = np.unique(blk, return_inverse=True); out = {}; dr = {k: [snap(k, A.T0)["dr"].astype(np.float32), snap(k, A.FINAL)["dr"].astype(np.float32)] for k in runs}; num, den = {}, {}
    for k in runs:
        g = early & (dr[k][0] < .1); num[k] = np.bincount(inv, weights=(g & (dr[k][1] < .1)), minlength=len(ub)); den[k] = np.bincount(inv, weights=g, minlength=len(ub))
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(ub), (nb, len(ub))); P = {k: np.array([num[k][i].sum() / max(den[k][i].sum(), 1) for i in idx]) for k in runs}; pt = {k: num[k].sum() / den[k].sum() for k in runs}
    return pt, P
def fig5():
    cv = pd.read_csv(CACHE / "forgetting_curves.csv"); fg = pd.read_csv(CACHE / "forgetting_summary.csv").set_index("run"); fig = plt.figure(figsize=(7.6, 6.2), constrained_layout=True); gs = fig.add_gridspec(2, 3)
    for j, k in enumerate(("laps", "randret")):
        ax = fig.add_subplot(gs[0, j]); d = sm[sm.run == k].sort_values("frame"); M = np.array([[d[f"rec10_bin{b}"].values[i] for i in range(len(d))] for b in range(A.NB)]); im = ax.imshow(M, origin="lower", aspect="auto", extent=[d.frame.min(), d.frame.max(), 0, 589], cmap="YlGnBu", vmin=0, vmax=0.9)
        ax.set_xlabel("snapshot frame"); ax.set_ylabel("region age bin (nearest pose frame)"); ax.set_title(f"({'ab'[j]}) recall@10 cm by region: {'LAPS' if k == 'laps' else 'random ret.'}", fontsize=8); ax.grid(False)
    fig.colorbar(im, ax=fig.axes[:2], fraction=0.03, pad=0.02).set_label("recall@10 cm", fontsize=7)
    ax = fig.add_subplot(gs[0, 2]); d = sm[sm.run == "laps"].sort_values("frame"); fin = d[f"rec10_bin{0}"].values; ax.plot(d.frame, d["rec10_bin0"], color="#1f4e79", label="bin 0 (frames 1-59)"); ax.plot(d.frame, d["rec10_bin1"], color="#6a9bd1", label="bin 1 (60-117)"); ax.plot(d.frame, d["rec10_bin5"], color="#aaa", label="bin 5"); ax.plot(d.frame, d["rec10_bin9"], color="#d9822b", label="bin 9 (last)")
    ax.set_xlabel("snapshot frame"); ax.set_ylabel("recall@10 cm (LAPS)"); ax.set_title("(c) four regions through time", fontsize=8); ax.legend(fontsize=6)
    ax = fig.add_subplot(gs[1, :2])
    for k in KEY: d = cv[cv.run == k]; ax.plot(d.frame, d.persist10, color=C[k], label=NAME[k], lw=1.3, ls="--" if k == "sampoff" else "-")
    ax.set_xlabel("snapshot frame"); ax.set_ylabel("persistence@10 cm of the early region"); ax.set_title("(d) of the early-region points that were correct at frame 105, the fraction still correct", fontsize=8); ax.legend(fontsize=6.5, ncol=2, loc="lower left")
    pt, P = block_boot(["laps", "randret", "randboth", "t50"]); ax = fig.add_subplot(gs[1, 2]); ks = ["laps", "randret", "randboth", "t50"]
    for i, k in enumerate(ks): lo, hi = np.percentile(P[k], [2.5, 97.5]); ax.errorbar(i, (1 - pt[k]) * 100, yerr=[[(1 - pt[k] - (1 - hi)) * 100], [((1 - lo) - (1 - pt[k])) * 100]], fmt="o", color=C[k], capsize=3)
    ax.set_xticks(range(len(ks))); ax.set_xticklabels(["LAPS", "random\nret.", "rand+\nsamp off", "T50"], fontsize=7); ax.set_ylabel("forgotten (% of early points), final"); ax.set_title("(e) 95% spatial-bootstrap CI", fontsize=8)
    dl = P["laps"] - P["randret"]; dt = P["laps"] - P["t50"]; N["forgetting"] = {k: dict(persist10_final=float(pt[k]), ci=[float(x) for x in np.percentile(P[k], [2.5, 97.5])]) for k in ks}; N["forgetting"]["diff_laps_minus_randret"] = dict(mean=float(dl.mean()), ci=[float(x) for x in np.percentile(dl, [2.5, 97.5])])
    N["forgetting"]["diff_laps_minus_randboth"] = dict(mean=float((P["laps"] - P["randboth"]).mean()), ci=[float(x) for x in np.percentile(P["laps"] - P["randboth"], [2.5, 97.5])]); N["forgetting"]["diff_laps_minus_t50"] = dict(mean=float(dt.mean()), ci=[float(x) for x in np.percentile(dt, [2.5, 97.5])])
    N["forgetting"]["summary"] = {k: {c: float(v) for c, v in fg.loc[k].items()} for k in KEY}
    fig.suptitle("Fig. 5  Previously mapped regions over time: forgetting of the first 100 frames' region (reference-point persistence)", fontsize=9, weight="bold"); save(fig, "fig5_forgetting")

# ---------------------------------------------------------------- fig6: baseline vs LAPS, error maps
def fig6():
    fig = plt.figure(figsize=(7.6, 6.8), constrained_layout=True); gs = fig.add_gridspec(3, 3, height_ratios=[1.3, 1, 1]); met = pd.read_csv(DEL / "metrics.csv").set_index("run")
    for j, k in enumerate(("laps", "randboth", "t50")):
        ax = fig.add_subplot(gs[0, j]); z = snap(k, 588); mk = cKDTree(path).query(z["V"])[0] < 12.0; sc = topdown(ax, z["V"][mk], z["dv"].astype(float)[mk] * 100, s=0.25, cmap="turbo", vmin=0, vmax=20); style_map(ax, f"{NAME[k]}\nF@10 cm = {met.loc[k, 'fscore_10cm']:.3f}"); ax.title.set_fontsize(7.5)
    fig.colorbar(sc, ax=fig.axes[:3], orientation="horizontal", fraction=0.035, pad=0.02, aspect=60).set_label("mesh-to-reference distance (cm), final mesh, top view, vertices within 12 m of the trajectory", fontsize=7.5)
    ax = fig.add_subplot(gs[1, 0]); ax2 = fig.add_subplot(gs[1, 1])
    for k in KEY:
        z = snap(k, 588); mk = cKDTree(path).query(z["V"])[0] < 12.0; dv = np.sort(z["dv"].astype(float)[mk]); ax.plot(dv * 100, np.arange(1, len(dv) + 1) / len(dv), color=C[k], label=NAME[k]); dr = np.sort(z["dr"].astype(float)); ax2.plot(dr * 100, np.arange(1, len(dr) + 1) / len(dr), color=C[k])
    for a_, t in ((ax, "(d) accuracy CDF"), (ax2, "(e) completeness CDF")): a_.set_xscale("log"); a_.set_xlim(0.5, 300); a_.set_xlabel("distance (cm)"); a_.set_title(t, fontsize=8); a_.axvline(5, color="#999", lw=.6, ls=":"); a_.axvline(10, color="#999", lw=.6, ls=":")
    ax.legend(fontsize=6); ax = fig.add_subplot(gs[1, 2]); d = met
    ks = ["laps", "randret", "sampoff", "randboth", "t50"]; x = np.arange(len(ks)); w = 0.38
    ax.bar(x - w / 2, [met.loc[k, "fscore_5cm"] for k in ks], w, color=[C[k] for k in ks], alpha=.55, label="F@5 cm"); ax.bar(x + w / 2, [met.loc[k, "fscore_10cm"] for k in ks], w, color=[C[k] for k in ks], label="F@10 cm")
    for i, (cfg, ref_k) in enumerate((("laps_s", "laps"), ("T50_s", "t50"))):
        sd = met[met.index.str.startswith(f"seed_{cfg}")]; ax.scatter(np.full(len(sd), ks.index(ref_k) + w / 2), sd.fscore_10cm, marker="D", s=14, facecolors="white", edgecolors="k", zorder=5, label="repeat seeds (F@10)" if i == 0 else None)
    ax.set_xticks(x); ax.set_xticklabels(["LAPS", "rand.\nret.", "samp.\noff", "rand+\noff", "T50"], fontsize=7); ax.set_ylim(0.4, 0.85); ax.set_title("(f) F-score", fontsize=8); ax.legend(fontsize=6, loc="upper left")
    ax = fig.add_subplot(gs[2, :]); ax.axis("off"); cols = ["precision_10cm", "recall_10cm", "fscore_10cm", "precision_5cm", "recall_5cm", "fscore_5cm", "accuracy_mean_m", "accuracy_median_m", "completeness_mean_m", "chamfer_l1_m"]
    hdr = ["run", "P@10", "R@10", "F@10", "P@5", "R@5", "F@5", "acc mean", "acc med.", "compl. mean", "Chamfer L1"]; rows = []
    for k in met.index: rows.append([k] + [f"{met.loc[k, c]:.3f}" for c in cols])
    t = ax.table(cellText=rows, colLabels=hdr, loc="center", cellLoc="center"); t.auto_set_font_size(False); t.set_fontsize(6.3); t.auto_set_column_width(list(range(11))); t.scale(1, 1.15)
    for (r_, c_), cell in t.get_celld().items(): cell.set_edgecolor("#ccc"); cell.set_facecolor("#f1f1ef" if r_ == 0 else "white")
    fig.suptitle("Fig. 6  Baseline (random retention) vs LAPS vs sampling-active run: error against the official reference (final meshes; table in metres)", fontsize=9, weight="bold"); save(fig, "fig6_baseline_vs_laps")
    N["final"] = {k: {c: float(met.loc[k, c]) for c in cols} for k in met.index}

# ---------------------------------------------------------------- fig7: memory & runtime
def fig7():
    fig, axs = plt.subplots(1, 4, figsize=(7.8, 2.9), constrained_layout=True); fr = {}
    for k, (lab, d) in KEY.items():
        f = pd.read_csv(RUNS / d / "frames.csv"); fr[k] = f; axs[0].plot(f.frame, f.wall_s.rolling(15, min_periods=1).mean(), color=C[k], label=NAME[k], lw=1); axs[1].plot(f.frame, f.mem_alloc_MB / 1024, color=C[k], lw=1); axs[2].plot(f.frame, f.pool_size / 1e6, color=C[k], lw=1)
    axs[0].set_ylabel("s per frame (15-frame mean)"); axs[0].set_title("(a) runtime"); axs[1].set_ylabel("GPU memory allocated (GiB)"); axs[1].set_title("(b) memory"); axs[2].set_ylabel("pool samples ($10^6$)"); axs[2].set_title("(c) replay pool")
    for a_ in axs[:3]: a_.set_xlabel("frame")
    ks = list(KEY); ax = axs[3]; pk = [fr[k].max_mem_alloc_MB.max() / 1024 for k in ks]; ax.bar(range(len(ks)), pk, color=[C[k] for k in ks]); ax.set_xticks(range(len(ks))); ax.set_xticklabels(["LAPS", "rand", "off", "both", "T50"], fontsize=6.5); ax.set_ylabel("peak allocated (GiB)"); ax.set_title("(d) peak memory")
    axs[0].legend(fontsize=5.5, loc="upper left"); fig.suptitle("Fig. 7  Memory and runtime (frames.csv; shared GPU: wall times not comparable across runs)", fontsize=8.5, weight="bold"); save(fig, "fig7_memory_runtime")
    N["runtime"] = {k: dict(wall_s=float(fr[k].wall_s.sum()), mean_frame_s=float(fr[k].wall_s.mean()), peak_gib=float(fr[k].max_mem_alloc_MB.max() / 1024), end_gib=float(fr[k].mem_alloc_MB.iloc[-1] / 1024), pool=int(fr[k].pool_size.iloc[-1]), first_frame_s=float(fr[k].wall_s.iloc[0]), frame_s_first50=float(fr[k].wall_s.iloc[:50].mean()), frame_s_last50=float(fr[k].wall_s.iloc[-50:].mean())) for k in ks}

# ---------------------------------------------------------------- fig8: H3 and failure analysis
def fig8():
    ft = np.load(CACHE / "ref_features.npz"); d_scan = ft["d_scan"].astype(float); obs = ft["obs"]; nd = ft["near_dist"].astype(float); dr = snap("laps", A.FINAL)["dr"].astype(float); good = dr < 0.10
    fig = plt.figure(figsize=(7.6, 6.6), constrained_layout=True); gs = fig.add_gridspec(3, 3, height_ratios=[1.2, 1, 1])
    ax = fig.add_subplot(gs[0, 0]); sub = np.random.default_rng(0).choice(len(ref), 250_000, replace=False); sc = topdown(ax, ref[sub], np.log10(dr[sub] * 100 + 0.1), s=0.2, cmap="turbo", vmin=0, vmax=2.3); style_map(ax, "(a) reference to mesh distance (LAPS final)"); ax.title.set_fontsize(7.5); cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.01, orientation="horizontal"); cb.set_label("log$_{10}$ cm", fontsize=6.5)
    ax = fig.add_subplot(gs[0, 1]); sc = topdown(ax, ref[sub], np.log10(obs[sub] + 1), s=0.2, cmap="viridis"); style_map(ax, "(b) frames that observed each point"); ax.title.set_fontsize(7.5); fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.01, orientation="horizontal").set_label("log$_{10}$(1 + #frames)", fontsize=6.5)
    ax = fig.add_subplot(gs[0, 2]); sc = topdown(ax, ref[sub], np.log10(d_scan[sub] * 100 + 0.1), s=0.2, cmap="turbo", vmin=0, vmax=2.3); style_map(ax, "(c) reference to nearest LiDAR point"); ax.title.set_fontsize(7.5); fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.01, orientation="horizontal").set_label("log$_{10}$ cm (the input ceiling)", fontsize=6.5)
    ax = fig.add_subplot(gs[1, 0]); edges = np.array([0, 2, 5, 10, 20, 50, 1e9]); lab = ["<2", "2-5", "5-10", "10-20", "20-50", ">50"]; b = np.digitize(d_scan * 100, edges) - 1; rec = [good[b == i].mean() for i in range(6)]; sh = [(b == i).mean() for i in range(6)]
    ax.bar(range(6), rec, color="#1f4e79"); ax.set_xticks(range(6)); ax.set_xticklabels(lab, fontsize=6); ax.set_xlabel("nearest LiDAR return (cm)", fontsize=7.5); ax.set_ylabel("mesh recall@10 cm"); ax.set_title("(d) recall vs input support", fontsize=8)
    for i in range(6): ax.text(i, rec[i] + .02, f"{100 * sh[i]:.0f}%", ha="center", fontsize=6)
    N["h3"] = dict(input_recall5=float((d_scan < .05).mean()), input_recall10=float((d_scan < .10).mean()), mesh_recall10=float(good.mean()), mesh_recall10_given_input10=float(good[d_scan < .1].mean()), mesh_recall10_given_noinput=float(good[d_scan >= .1].mean()),
                   share_missing_with_input=float(((~good) & (d_scan < .1)).sum() / (~good).sum()), recall_by_input_bin=dict(zip(lab, map(float, rec))), share_by_input_bin=dict(zip(lab, map(float, sh))), n_elevation_rings=[int(x) for x in ft["n_unique_elevations"]])
    ax = fig.add_subplot(gs[1, 1]); eb = np.array([0, 1, 2, 5, 10, 20, 50, 1e9]); lab2 = ["0", "1", "2-4", "5-9", "10-19", "20-49", ">=50"]; b = np.digitize(obs, eb) - 1; rec2 = [good[b == i].mean() for i in range(7)]; sh2 = [(b == i).mean() for i in range(7)]
    ax.bar(range(7), rec2, color="#6aa84f"); ax.set_xticks(range(7)); ax.set_xticklabels(lab2, fontsize=6, rotation=30); ax.set_xlabel("frames observing the cell", fontsize=7.5); ax.set_ylabel("mesh recall@10 cm"); ax.set_title("(e) recall vs observation count", fontsize=8)
    for i in range(7): ax.text(i, rec2[i] + .02, f"{100 * sh2[i]:.0f}%", ha="center", fontsize=6)
    N["h3"]["recall_by_obs"] = dict(zip(lab2, map(float, rec2))); N["h3"]["share_by_obs"] = dict(zip(lab2, map(float, sh2)))
    ax = fig.add_subplot(gs[1, 2]); rb = np.array([0, 2, 4, 6, 8, 10, 12.01]); b = np.digitize(nd, rb) - 1; rec3 = [good[b == i].mean() for i in range(6)]; ctr = (rb[:-1] + rb[1:]) / 2; ax.plot(ctr, rec3, "o-", color="#1f4e79", label="recall@10 cm"); ax2 = ax.twinx(); ax2.plot(ctr, ctr * np.radians(2.0) * 100, "--", color="#c0504d", label="ring spacing 2$^\\circ$"); ax2.set_ylabel("vertical ring spacing (cm)", color="#c0504d"); ax2.grid(False); ax2.spines["right"].set_visible(True)
    ax.set_xlabel("distance to nearest pose (m)"); ax.set_ylabel("mesh recall@10 cm"); ax.set_title("(f) range and ring spacing", fontsize=8); N["h3"]["recall_by_range"] = dict(zip([f"{rb[i]:.0f}-{rb[i + 1]:.0f}" for i in range(6)], map(float, rec3)))
    # local geometry on subsample
    sub_i = ft["sub"]; lin, pla, ok = ft["linearity"], ft["planarity"], ft["geom_ok"]; g = good[sub_i]; thin = ok & (lin > 0.6); plan = ok & (pla > 0.6); ax = fig.add_subplot(gs[2, 0]); vals = [g[plan].mean(), g[thin].mean(), g[ok & ~thin & ~plan].mean()]
    ax.bar(range(3), vals, color=["#3b7dd8", "#d62728", "#999"]); ax.set_xticks(range(3)); ax.set_xticklabels(["planar", "thin/linear", "other"], fontsize=7); ax.set_ylabel("mesh recall@10 cm"); ax.set_title("(g) local geometry of the reference", fontsize=8)
    for i, msk in enumerate([plan, thin, ok & ~thin & ~plan]): ax.text(i, vals[i] + .02, f"n={int(msk.sum())}", ha="center", fontsize=6)
    N["h3"]["recall_planar"] = float(vals[0]); N["h3"]["recall_thin"] = float(vals[1]); N["h3"]["recall_other"] = float(vals[2]); N["h3"]["n_thin"] = int(thin.sum()); N["h3"]["n_planar"] = int(plan.sum()); N["h3"]["thin_share"] = float(thin.sum() / ok.sum())
    ax = fig.add_subplot(gs[2, 1]); zs = ref[:, 2]; zb = np.array([-1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 7]); b = np.digitize(zs, zb) - 1; rec4 = [good[b == i].mean() if (b == i).sum() > 1000 else np.nan for i in range(6)]; ax.bar(range(6), rec4, color="#d9822b"); ax.set_xticks(range(6)); ax.set_xticklabels(["-1.5..-.5", "-.5..0.5", "0.5..1.5", "1.5..2.5", "2.5..3.5", ">3.5"], fontsize=6, rotation=20); ax.set_xlabel("height z (m)"); ax.set_ylabel("mesh recall@10 cm"); ax.set_title("(h) recall by height (LiDAR +/-15$^\\circ$)", fontsize=8)
    N["h3"]["recall_by_height"] = dict(zip(["-1.5..-0.5", "-0.5..0.5", "0.5..1.5", "1.5..2.5", "2.5..3.5", ">3.5"], [None if np.isnan(x) else float(x) for x in rec4]))
    ax = fig.add_subplot(gs[2, 2]); ds = snap("laps", A.FINAL)["dv"].astype(float); V = snap("laps", A.FINAL)["V"]; from scipy.spatial import cKDTree; r_ = cKDTree(path).query(V)[0]; mk = r_ < 12; bins = np.arange(0, 13, 2); mn = [np.median(ds[mk][(r_[mk] >= bins[i]) & (r_[mk] < bins[i + 1])]) * 100 for i in range(6)]; p90 = [np.percentile(ds[mk][(r_[mk] >= bins[i]) & (r_[mk] < bins[i + 1])], 90) * 100 for i in range(6)]
    ax.plot((bins[:-1] + bins[1:]) / 2, mn, "o-", color="#1f4e79", label="median"); ax.plot((bins[:-1] + bins[1:]) / 2, p90, "s--", color="#c0504d", label="90th pct"); ax.set_xlabel("vertex distance to nearest pose (m)", fontsize=7.5); ax.set_ylabel("vertex error (cm)"); ax.set_title("(i) accuracy vs range", fontsize=8); ax.legend(fontsize=6.5)
    N["h3"]["vertex_err_by_range_median_cm"] = [float(x) for x in mn]; N["h3"]["vertex_err_by_range_p90_cm"] = [float(x) for x in p90]
    fig.suptitle("Fig. 8  Where LAPS is poor: input support, observation count, range and local geometry (final mesh vs official reference)", fontsize=9, weight="bold"); save(fig, "fig8_failure_analysis")

# ---------------------------------------------------------------- fig9: seeds and H2
def fig9():
    met = pd.read_csv(DEL / "metrics.csv"); fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True); groups = [("LAPS", ["laps", "seed_laps_s1", "seed_laps_s2"], C["laps"]), ("T = 50", ["t50", "seed_T50_s1", "seed_T50_s2"], C["t50"]), ("random ret.", ["randret"], C["randret"]), ("sampling off", ["sampoff"], C["sampoff"]), ("rand.+off", ["randboth"], C["randboth"])]
    for ax, col, t in ((axs[0], "fscore_10cm", "F-score@10 cm"), (axs[1], "fscore_5cm", "F-score@5 cm")):
        for i, (nm, ks, c) in enumerate(groups):
            v = met[met.run.isin(ks)]; ax.scatter(np.full(len(v), i), v[col], color=c, s=26, zorder=3); main = met[met.run == ks[0]][col]; ax.scatter([i], main, color=c, s=60, marker="*", zorder=4)
            if len(v) > 1: ax.plot([i, i], [v[col].min(), v[col].max()], color=c, lw=1.5)
        ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[0] for g in groups], fontsize=7); ax.set_ylabel(t); ax.set_title(t + " (star = seed 42; dots = repeats)", fontsize=8)
    fig.suptitle("Fig. 9  Seed spread against the effect of each switch (H1, H2)", fontsize=9, weight="bold"); save(fig, "fig9_seeds")
    g = lambda ks: met[met.run.isin(ks)].fscore_10cm.values; N["seeds"] = dict(laps=[float(x) for x in g(["laps", "seed_laps_s1", "seed_laps_s2"])], t50=[float(x) for x in g(["t50", "seed_T50_s1", "seed_T50_s2"])], randret=[float(x) for x in g(["randret"])], sampoff=[float(x) for x in g(["sampoff"])], randboth=[float(x) for x in g(["randboth"])])
    g5 = lambda ks: met[met.run.isin(ks)].fscore_5cm.values; N["seeds5"] = dict(laps=[float(x) for x in g5(["laps", "seed_laps_s1", "seed_laps_s2"])], t50=[float(x) for x in g5(["t50", "seed_T50_s1", "seed_T50_s2"])])


# ---------------------------------------------------------------- evaluation.md
def write_eval():
    R = json.load(open(CACHE / "report_numbers.json")); met = pd.read_csv(DEL / "metrics.csv").set_index("run"); fo, h3, u, sv, pl = R["forgetting"], R["h3"], R["unc"], R["seeds"], R["pool"]; rt = R["runtime"]; nm = R["normals"]
    f = lambda x, d=3: f"{x:.{d}f}"; pc = lambda x, d=1: f"{100 * x:.{d}f}"
    sl, st = np.array(sv["laps"]), np.array(sv["t50"]); s5l, s5t = np.array(R["seeds5"]["laps"]), np.array(R["seeds5"]["t50"])
    rows = ""
    for k in met.index:
        r = met.loc[k]; rows += f"| {k} | {r.description if isinstance(r.description, str) else ''} | {int(r.seed)} | {r.retention} | {r.uncertainty_sampling_flag} | {r.uncertainty_threshold:.0f} | {f(r.precision_5cm)} | {f(r.recall_5cm)} | {f(r.fscore_5cm)} | {f(r.precision_10cm)} | {f(r.recall_10cm)} | {f(r.fscore_10cm)} | {100 * r.accuracy_mean_m:.1f} / {100 * r.accuracy_median_m:.1f} | {r.chamfer_l1_m:.3f} |\n"
    fgrows = "".join(f"| {NAME[k]} | {pc(fo['summary'][k]['early_recall10_t0'])} | {pc(fo['summary'][k]['early_recall10_final'])} | {pc(fo[k]['persist10_final'])} [{pc(fo[k]['ci'][0])}, {pc(fo[k]['ci'][1])}] | {pc(1 - fo['summary'][k]['persist10_min'])} | {pc(fo['summary'][k]['avg_forgetting_bins'])} | {pc(fo['summary'][k]['max_forgetting_bin'])} |\n" for k in ("laps", "randret", "t50") )
    rtrows = "".join(f"| {NAME[k]} | {rt[k]['wall_s']:.0f} | {rt[k]['mean_frame_s']:.2f} | {rt[k]['frame_s_first50']:.2f} / {rt[k]['frame_s_last50']:.2f} | {rt[k]['peak_gib']:.2f} | {rt[k]['end_gib']:.2f} | {rt[k]['pool'] / 1e6:.2f} |\n" for k in KEY)
    d_lr = fo["diff_laps_minus_randret"]; sd_l = float(np.std(sl, ddof=1)); rng_l, rng_t = np.ptp(sl), np.ptp(st)
    txt = f"""# LAPS on TartanGround P0000: evaluation

## 0. Key findings (read first)
1. **The uncertainty-driven sampling of the released LAPS is dead code in the shipped configuration.** `utils/data_manager.py::get_batch` flags a voxel as uncertain when `1/(sum_xyz (d sdf/dx)^2 + 1e-2) > 0.98e3`; that score is at most 100 by construction (the ceiling is reached where the gradient vanishes). Over all 39 dumps the maximum score was {u['max_score']:.1f} and the fraction of the pool above 980 was {100 * u['frac_980']:.3f} %. The branch never fires, so switching sampling off gives the **same meshes: {u['identical_meshes_laps_vs_sampoff']} snapshot/final meshes byte-identical** (`cmp`), and likewise random retention with and without sampling ({u['identical_meshes_randret_vs_randboth']}). (V: code read and measured; Fig. 4, failure_cases.mp4 section 1.)
2. With the threshold lowered to 50 (our extra run, sampling really active for at most {100 * u['frac_t50_max']:.1f} % of the pool) the F-score@10 cm is {f(sv['t50'][0])} (seed 42) against {f(sv['laps'][0])} for LAPS, but across repeat seeds LAPS spans {f(sl.min())}-{f(sl.max())} and T50 spans {f(st.min())}-{f(st.max())}: **not distinguishable** (H2).
3. **Reliability-based retention does not measurably reduce forgetting on this sequence** (H1 not supported): random retention scores within 0.007 of LAPS on every precision/recall/F value, the paired difference in early-region persistence is {100 * d_lr['mean']:+.2f} points (95 % spatial-bootstrap CI [{100 * d_lr['ci'][0]:+.2f}, {100 * d_lr['ci'][1]:+.2f}]), and the F-score@10 cm difference ({f(met.loc['laps', 'fscore_10cm'] - met.loc['randret', 'fscore_10cm'])}) is far below the seed spread ({f(rng_l)} over three LAPS seeds). Likely reasons, none of which is proven: the sequence is short (589 scans, 111 m) and revisits only a small area, so **catastrophic forgetting may simply not occur here**; the pool dumps show retention changes the age composition of the pool by only {100 * R['survival']['l1_share_diff_final']:.2f} % (L1 share difference); and the retention weight is nearly degenerate on this 16-ring data (section 4.4).
4. The dead branch is **not free**: the runs with `active_sampling=True` (LAPS, random retention, T50) hold {rt['laps']['end_gib']:.2f} GiB of GPU memory at the end and peak at {rt['laps']['peak_gib']:.2f} GiB, against {rt['sampoff']['end_gib']:.2f} / {rt['sampoff']['peak_gib']:.2f} GiB with sampling off, for byte-identical meshes (the branch deep-copies the hash grid and decoder to evaluate the score). Memory is a deterministic quantity; run times of these arms are not comparable (shared machine, section 4.5).
5. Absolute scores are dominated by the 0.1 m marching-cubes resolution and by LiDAR coverage, not by the memory mechanism: the same model with a 0.05 m mesh reached F@10 cm = 0.810 (recall 0.772) against 0.664 (earlier run, `metrics_res005.json`, seed 42, V).

## 1. Objective and what was tested
LAPS (github.com/dongjae0107/LAPS) trains a hash-grid SDF network online from LiDAR scans. Its claimed contribution is a **reduction of catastrophic forgetting** through (a) a replay pool that keeps, per 0.3 m voxel, at most `tau = 256` samples chosen by a weight (expected squared supervision error, `sigma_dist^2 + bias_ang^2`) and (b) uncertainty-driven batch sampling. This experiment runs the repo unchanged on TartanGround P0000 (589 scans, 10 Hz, 111.5 m) with GT poses, extracts a mesh every 15 frames, dumps the pool, and measures reconstruction quality, forgetting of the first 100 frames' region, memory and runtime, against the official reference geometry.
Code read (V): `utils/data_manager.py::update_pool` sorts the pool by `(voxel key, weight)` in **descending** order and keeps the first `tau` per voxel, i.e. it keeps the samples with the **largest** weight; the code comment says "keep most uncertain samples". Whether the paper calls this "most reliable" was not checked (the paper was not read here); the sign is as coded.

## 2. Protocol
- Input: 589 scans (x y z only, no intensity or time), GT poses (frame-0 LiDAR world), config `runs/laps/laps_tartanground.yaml` (max_range 40, voxel 0.05, truncation 0.3, 15 iterations, mesh resolution 0.1 m, `tau` 256). Seed 42 for all main arms; repeat seeds 1 and 2 (LAPS and T50) without snapshots.
- Arms: `LAPS` (shipped), `random retention` (weights replaced by `randn`, the repo's own commented-out ablation line), `sampling off` (`active_sampling=False`), `random retention + sampling off`, `T50` (score rescaled so the repo's 980 test fires at 50; our wrapper `runs/laps/run_laps_probe.py`, repo unchanged). The wrapper also copies `update_pool` verbatim to record each sample's insertion frame, and dumps (every 15 frames) a random 300k subset of the pool (positions, weights, labels, insertion frame, uncertainty), the complete per-frame insertion histogram, and SDF slices.
- Metrics (definitions in `metrics_definitions.csv`): mesh -> area-uniform samples; precision@X = share of samples (within 12 m of a pose) within X cm of the reference; recall@X = share of reference points within X cm of a mesh sample; F = harmonic mean; accuracy/completeness distances; Chamfer-L1. Forgetting: persistence@10 cm of the early region (reference points whose nearest pose is among frames 1-100) between the snapshot at frame 105 and the end; plus the continual-learning forgetting over 10 trajectory-age bins. Bootstrap CI: 2 m block bootstrap over reference points (300 resamples; it covers region sampling, **not** run-to-run variation).
- Evaluation noise: the two byte-identical meshes (`laps_probe`, `ablation_sampling`) score F@10 cm {f(met.loc['laps', 'fscore_10cm'], 4)} and {f(met.loc['sampoff', 'fscore_10cm'], 4)} (random mesh sampling), i.e. about 1e-4.

## 3. Provenance
| item | status | note |
|---|---|---|
| LiDAR scans (x y z, {h3['n_elevation_rings'][0]} distinct elevation rings, 2 deg apart) | PROVIDED | measured: 16 rings in scans 0/100/300/500 (the project page says 32-beam; the data show 16 elevation values) |
| poses | PROVIDED | GT, no noise: only the mapping error is measured |
| reference geometry | PROVIDED | official global RGB cloud (2,489,582 points within 12 m) |
| 12 m observable region, age bins, early region (nearest pose < 100), input-support / observation counts / local PCA | DERIVED | computed here from provided data |
| SDF network, meshes, replay pool contents | ESTIMATED | LAPS internals |
| uncertainty scores | ESTIMATED | **not exported by LAPS**: our wrapper evaluates the repo's own score on the pool voxels and dumps it |
| pool arrays | ESTIMATED (subset) | random 300k of up to 12.4 M samples; only the per-frame insertion histogram covers the full pool |
| uncertainty from LAPS natively, GT uncertainty, results.rrd | UNAVAILABLE | Rerun is not installed and was not downloaded, so no `results.rrd` was produced |

## 4. Results
### 4.1 Reconstruction quality (final meshes, official reference; `metrics.csv`)
| run | description | seed | retention | sampling flag | thresh | P@5 | R@5 | F@5 | P@10 | R@10 | F@10 | accuracy mean / median (cm) | Chamfer L1 (m) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
{rows}
Seeds, F-score@10 cm: LAPS {', '.join(f(x) for x in sl)} (mean {f(sl.mean())}, std {f(sd_l)}); T50 {', '.join(f(x) for x in st)} (mean {f(st.mean())}); random retention {f(sv['randret'][0])}; sampling off {f(sv['sampoff'][0])}. F-score@5 cm: LAPS {', '.join(f(x) for x in s5l)}, T50 {', '.join(f(x) for x in s5t)}. Fig. 6, Fig. 9, ablation.mp4.
Precision is high ({pc(met.loc['laps', 'precision_10cm'])} % at 10 cm) and recall low ({pc(met.loc['laps', 'recall_10cm'])} %): the map is accurate where it exists (median {100 * met.loc['laps', 'accuracy_median_m']:.1f} cm) but incomplete. Fig. 1 and demo.mp4 show the growth; gt_comparison.mp4 shows where.

### 4.2 Forgetting (Fig. 5, ablation.mp4, failure_cases.mp4 section 5)
| arm | early-region recall@10, frame 105 (%) | final (%) | persistence@10 final [95 % CI] (%) | worst-snapshot loss (%) | CL avg forgetting over age bins (pts) | max bin (pts) |
|---|---|---|---|---|---|---|
{fgrows}
Paired differences in persistence (bootstrap): LAPS - random retention {100 * d_lr['mean']:+.2f} [{100 * d_lr['ci'][0]:+.2f}, {100 * d_lr['ci'][1]:+.2f}] points; LAPS - T50 {100 * fo['diff_laps_minus_t50']['mean']:+.2f} [{100 * fo['diff_laps_minus_t50']['ci'][0]:+.2f}, {100 * fo['diff_laps_minus_t50']['ci'][1]:+.2f}]. All curves are flat to within a few points, and the early region does not lose the points it had at frame 105 any faster under random retention. The LAPS agent's own forgetting.csv (early-region precision@10 cm drifting from 0.77 to about 0.70 in every variant) agrees qualitatively. Note that lost points are net changes of the surface (later scans re-observe the area from other angles), not proof that the pool forgot.

### 4.3 Replay pool and uncertainty (Fig. 3, Fig. 4, demo.mp4)
- Pool grows to {pl['laps']['total'] / 1e6:.2f} M samples (LAPS), {pl['randret']['total'] / 1e6:.2f} M (random), {pl['t50']['total'] / 1e6:.2f} M (T50); {pc(pl['laps']['first100'])} % of the final pool was inserted in frames 1-100 (random: {pc(pl['randret']['first100'])} %). The share of each insertion frame in the pool differs between LAPS and random retention by {100 * R['survival']['l1_share_diff_final']:.2f} % (L1), survival of the first 100 frames' samples is {pc(R['survival']['laps']['first100'])} % vs {pc(R['survival']['randret']['first100'])} %.
- Retained weights have mean {f(pl['laps']['w_mean'])} (ceiling 2); the mean distance of retained samples to their insertion pose is {pl['laps']['range_mean']:.2f} m (LAPS) vs {pl['randret']['range_mean']:.2f} m (random): the weight ranking selects almost the same sample population as chance.
- Uncertainty score: median {f(R['unc']['p50_laps_final'], 2)}, maximum {u['max_score']:.1f}, {pc(u['frac_50_laps'])} % of the LAPS pool above 50 at frame 585; T50 flags {pc(u['frac_t50_max'], 2)} % at most.

### 4.4 Is the retention weight informative here? (own check, V)
Re-running the repo's normal estimation (`estimate_normals`, radius 0.3, 20 neighbours) and weight formula on scans 0, 60, ..., 540: median |cos(ray, normal)| = {nm['median_abs_cos']:.3f}, {pc(nm['frac_abs_cos_lt_0p2'], 0)} % of points have |cos| < 0.2 (normals almost perpendicular to the ray, as expected when 20 neighbours lie along one ring), so the angle term is about {nm['angle_term_mean']:.2f} of a mean weight of {nm['weight_mean']:.2f} (std {nm['weight_std']:.2f}); the range term averages {nm['range_term_mean']:.2f}. The ranking therefore reduces mostly to range plus noise (Spearman rho weight vs range {nm['spearman_w_range']:.2f}). (my inference: this is why reliability ranking behaves like random selection on 16-ring data; not tested on other sensors.)

### 4.5 Memory and runtime (Fig. 7; frames.csv)
| arm | mapping wall (s) | mean s/frame | s/frame first 50 / last 50 | peak GPU alloc (GiB) | end GPU alloc (GiB) | final pool (M) |
|---|---|---|---|---|---|---|
{rtrows}
Peak allocated GPU memory is about {rt['laps']['peak_gib']:.1f} GiB for LAPS and {rt['sampoff']['peak_gib']:.1f} GiB for sampling off (the hash tables take about 0.8 GiB; the pool grows to {rt['laps']['pool'] / 1e6:.1f} M samples). **Wall times are not comparable across arms**: byte-identical runs took 288-426 s because the GPU and CPU were shared with other jobs; the first-versus-last-50-frame ratio is a weak within-run signal at best. Snapshot meshing is excluded.

### 4.6 Where LAPS is poor (Fig. 8, failure_cases.mp4)
- **Input support (H3).** {pc(h3['input_recall10'])} % of the reference lies within 10 cm of any accumulated LiDAR return (a ceiling on what any LiDAR map can recall at 10 cm); the mesh reaches {pc(h3['mesh_recall10'])} %. Given a return within 10 cm the mesh recalls {pc(h3['mesh_recall10_given_input10'], 0)} %, without one {pc(h3['mesh_recall10_given_noinput'], 0)} %. {pc(h3['share_missing_with_input'], 0)} % of the missed points do have a return within 10 cm.
- **Observation count.** Reference cells seen by 0 frames are {pc(h3['share_by_obs']['0'], 0)} % of the reference (recall {pc(h3['recall_by_obs']['0'], 0)} %, via the 10 cm voxel approximation and the 3 cm accumulation); cells seen by >= 50 frames: recall {pc(h3['recall_by_obs']['>=50'], 0)} %.
- **Range / ring spacing.** Recall by distance to the nearest pose: {', '.join(f'{k} m: {pc(v, 0)} %' for k, v in h3['recall_by_range'].items())}. The 2 deg ring spacing is 10 cm at 2.9 m and 17 cm at 5 m, and recall collapses between 4 and 6 m.
- **Height.** Recall by height z: {', '.join(f'{k}: {pc(v, 0) if v is not None else "n/a"} %' for k, v in h3['recall_by_height'].items())}: the +/-15 deg beam (sensor 1.19 m above the floor) never samples the floor within 4.4 m or surfaces above about 3.5 m.
- **Thin structures.** Not worse: recall {pc(h3['recall_thin'], 0)} % for linear structures ({pc(h3['thin_share'])} % of points) against {pc(h3['recall_planar'], 0)} % for planar ones (PCA on a 600k reference subsample, cannot resolve structures under ~10 cm).
- **Retention failures.** LAPS and random retention recall nearly the same points (failure_cases.mp4 section 4): there is no spatial pattern where reliability retention wins consistently.
- **Dead code**: section 0, item 1.

## 5. Hypotheses, refutation criteria, verdicts
| id | hypothesis | NOT supported if | evidence | verdict |
|---|---|---|---|---|
| H1 | reliability-based retention reduces forgetting relative to random retention | the paired difference in early-region persistence has a CI that includes 0 or is negative, or the F@10 cm difference is below the seed spread; refuted if reversed beyond the CI | difference {100 * d_lr['mean']:+.2f} points, CI [{100 * d_lr['ci'][0]:+.2f}, {100 * d_lr['ci'][1]:+.2f}]; F@10 cm {f(met.loc['laps', 'fscore_10cm'])} vs {f(met.loc['randret', 'fscore_10cm'])} with seed spread {f(rng_l)} | **not supported on this sequence** (no measurable difference). Not a refutation of the method in general: short, low-revisit sequence |
| H2 | uncertainty-driven sampling improves the map | the T50 - LAPS F@10 difference is within the seed spread, or sampling off equals LAPS | shipped: branch never fires; meshes byte-identical with sampling off. T50 seeds {', '.join(f(x) for x in st)} vs LAPS {', '.join(f(x) for x in sl)} | **not testable in the released configuration (dead code); T50 not distinguishable from LAPS** (T50 mean higher by {f(st.mean() - sl.mean())}, but its own spread is {f(rng_t)}) |
| H3 | reconstruction accuracy is limited by LiDAR ring sparsity | a majority (> 50 %) of missed reference points have a LiDAR return within 10 cm, or mesh recall given input support is below 80 % | {pc(h3['share_missing_with_input'], 0)} % of misses have a return within 10 cm; recall given support {pc(h3['mesh_recall10_given_input10'], 0)} %; but recall collapses beyond 4 m where ring spacing exceeds 10 cm, and the 0.05 m mesh gains 15 F points | **partly supported / mixed**: sparse rings and unobserved surfaces explain about {pc(1 - h3['share_missing_with_input'], 0)} % of the missed points; the rest is model plus 0.1 m mesh-extraction resolution. By the stated criterion (majority with input present) the "mainly" form is refuted |

## 6. Assumptions and limitations
- One trajectory, one environment, 589 scans: the area is small (later poses stay within about 21 m of the early ones) and revisits are limited. Samples farther than 40.3 m from the current pose are dropped by the sliding window; how much of the 27 % loss of early-frame samples (survival 73 %) is due to this window and how much to the per-voxel cap was not separated. Catastrophic forgetting may not occur at all, so H1 is untestable in its strong form here.
- Single seed (42) for every ablation arm; repeat seeds exist only for LAPS and T50 and without snapshots, so forgetting has no seed spread. The bootstrap CI covers region sampling only.
- 16-ring synthetic LiDAR, no intensity, no noise, GT poses: results do not transfer to noisy odometry (LAPS here does not estimate poses).
- Mesh resolution 0.1 m caps recall@5/10 cm; ablations share it so comparisons are fair, absolute values are depressed (0.05 m: F@10 0.810).
- Reference-based metrics: precision only counts samples within 12 m of a pose; the 12 m subset is the observable region by construction, so recall also contains surfaces the sensor never could see (floor near the robot, ceilings).
- The pool subset (300k of up to 12.4 M) and the per-snapshot dumps are random; uncertainty is the wrapper's evaluation of the repo's score at voxel centres of the 0.3 m grid.
- Runtimes are confounded by shared hardware (section 4.5).
- The input-support and observation counts use a 3 cm accumulation and 10 cm voxels (approximations); local PCA uses a 600k reference subsample.

## 7. Reproduction
```
cd tartanground
python3 05_laps/laps_analysis.py          # snapshots (about 30 min on a loaded 32-core CPU), pools, inputs, normals, tables -> cache/, deliverables/metrics.csv
python3 05_laps/laps_report.py            # figures (pdf+png) + cache/report_numbers.json, then evaluation.md
for v in demo gt_comparison ablation failure_cases; do nohup python3 05_laps/laps_videos.py $v > runs/logs/laps_$v.log 2>&1 & done
python3 -m pytest 05_laps -q -o addopts=""
```
Experiments (not re-run here): `runs/laps/run_all_probe.sh`, `runs/laps/run_seeds.sh`. Figures: `deliverables/figures/fig1..fig9`. Videos: demo (mesh growth, replay pool by insertion frame, SDF slices, pool composition, uncertainty histogram), gt_comparison (accuracy and completeness colouring against the reference), ablation (four arms side by side, early region bright, seed dots), failure_cases (five cases).
"""
    (DEL / "evaluation.md").write_text(txt); print("wrote evaluation.md", len(txt.split()), "words")

if __name__ == "__main__":
    which = sys.argv[1:] or ["1", "2", "3", "4", "5", "6", "7", "8", "9", "eval"]
    for w in [x for x in which if x != "eval"]: globals()[f"fig{w}"]()
    f = CACHE / "report_numbers.json"; old = json.load(open(f)) if f.exists() else {}; old.update(N); json.dump(old, open(f, "w"), indent=1, default=float)
    if "eval" in which: write_eval()
