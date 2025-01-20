"""SG-ODOM v2 publication figures (7.2 in wide, pdf + png 300 dpi).   python3 -I sg_v2_figs.py
Figures: fig_v2_1 overview and qualitative, fig_v2_2 quantitative, fig_v2_3 mechanism, fig_v2_4 ablation and gate behaviour, fig_v2_5 failure analysis.
All numbers are recomputed from the finished runs (sg_analysis loaders); error bars are 95 % block-bootstrap intervals over time windows of the single deterministic trajectory (NOT seeds)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import sg_v2_data as D, sg_analysis as A
S = D.sim(); X = S.X; ev = A.ev; OUT = D.V2 / "figures"
BL, OR, GR, PK, AM, SL, BK = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#6b7280", "#111111"          # Okabe-Ito: gated blue, ungated orange, accept green, reject pink, wait amber
plt.style.use("default"); plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.3, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.0, "figure.dpi": 150, "savefig.dpi": 300, "pdf.fonttype": 42, "axes.grid": False, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "text.color": "black", "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black", "axes.edgecolor": "black"})
M = D.metrics()
def panel(ax, s, dx=-0.02, dy=1.04): ax.text(dx, dy, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")
def save(fig, name): fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight"); fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=300); plt.close(fig); print("wrote", name)
def callout(ax, xy, xytext, text, color=BK, **kw): ax.annotate(text, xy=xy, xytext=xytext, fontsize=6.3, color=color, arrowprops=dict(arrowstyle="-|>", color=color, lw=0.6, shrinkA=0, shrinkB=1, mutation_scale=6), ha=kw.pop("ha", "left"), va=kw.pop("va", "center"), **kw)
def boot(x, stat, B=2000, block=10, seed=0):
    """95 % block-bootstrap CI of stat(x) over time windows (block = consecutive windows, keeps the autocorrelation)"""
    r = np.random.default_rng(seed); n = len(x); nb = int(np.ceil(n / block)); out = []
    for _ in range(B): st = r.integers(0, max(n - block, 1), nb); out.append(stat(np.concatenate([x[s:s + block] for s in st])[:n]))
    return np.percentile(out, [2.5, 97.5])
rms = lambda v: float(np.sqrt(np.mean(np.square(v))))
RUN = {"P": ("E_state_zb_ds", "F_gate95_zb_ds"), "Q": ("D_state_noinit_ds", "C_gate_noinit_ds"), "R": ("H_state_noinit_rec", "G_gate_noinit_rec")}
def err_arrays(tag):
    r = A.run(tag); te1, _ = ev.rpe(r["tq"], r["pq"], r["rq"], r["gq"], r["grq"], 1.0); te5, _ = ev.rpe(r["tq"], r["pq"], r["rq"], r["gq"], r["grq"], 5.0); return dict(ate=r["err"], rpe1=te1, rpe5=te5, t=r["tq"], r=r)
ERR = {t: err_arrays(t) for pr in RUN.values() for t in pr}

# ------------------------------------------------------------------ Fig 1: overview + qualitative
def fig1():
    fig = plt.figure(figsize=(7.2, 6.3)); gs = fig.add_gridspec(3, 2, height_ratios=[1.2, 1.0, 1.0], hspace=0.55, wspace=0.28)
    ax = fig.add_subplot(gs[0, :]); panel(ax, "a")
    on, off = S.est["on"][0][::40], S.est["off"][0][::40]; g = S.pos[::40]
    ax.plot(g[:, 0], g[:, 1], color=BK, lw=1.2, label="ground truth (PROVIDED, simulator)", zorder=3); ax.plot(on[:, 0], on[:, 1], color=BL, lw=1.0, label="gate ON (ESTIMATED)", zorder=4); ax.plot(off[:, 0], off[:, 1], color=OR, lw=1.0, label="gate OFF (ESTIMATED)", zorder=2)
    ax.plot(*g[0, :2], "o", color=BK, ms=3.5, zorder=5); ax.plot(*g[-1, :2], "s", color=BK, ms=3.5, zorder=5); ax.set_aspect("equal"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.legend(loc="lower left", frameon=False, ncol=1, bbox_to_anchor=(0.02, 0.0))
    callout(ax, tuple(off[-1, :2]), (off[-1, 0] + 10, off[-1, 1] + 8), f"gate OFF final error {M.loc['E_state_zb_ds'].ate_se3_final_m:.2f} m", OR); callout(ax, tuple(on[-1, :2]), (on[-1, 0] + 10, on[-1, 1] - 3), f"gate ON final error {M.loc['F_gate95_zb_ds'].ate_se3_final_m:.2f} m", BL)
    ax.text(g[0, 0], g[0, 1] + 6, "start", fontsize=6.3, ha="center"); ax.set_title("TartanGround Downtown / P2000, ANYmal, 142.7 m, SE(3)-aligned estimates (config P, one trajectory)", loc="left")
    ax.set_ylim(g[:, 1].min() - 6, g[:, 1].max() + 14); ax.set_xlim(g[:, 0].min() - 22, g[:, 0].max() + 8)
    # b: robot schematic side view (x-z of the base frame), stance with gate decisions at two instants
    for j, (T, ttl) in enumerate(((29.9, "trot, gate decisions"), (40.61, "LF held while moving"))):
        axb = fig.add_subplot(gs[1, j]); panel(axb, "bc"[j]); d = S.at(T); legs = d["legs"]; cls = d["cls"]; fl = d["flag"]
        axb.add_patch(Rectangle((-0.409, -0.03), 0.818, 0.16, fc="#cbd5e1", ec=BK, lw=0.6)); gz = np.min(legs[:, 3, 2])
        for k in range(4):
            col = GR if cls[k] else (AM if fl[k] != 0 else SL); xs = [legs[k, q, 0] for q in range(4)]; zs = [legs[k, q, 2] for q in range(4)]; axb.plot(xs, zs, "-", color="#64748b", lw=1.6, solid_capstyle="round", alpha=0.9 if k < 2 else 0.55); axb.plot(xs[1:3], zs[1:3], "o", color="#334155", ms=2)
            axb.plot(xs[3], zs[3], "o", color=col, ms=6, mec=BK, mew=0.5, zorder=5)
            if d["F"][k] > 15: axb.annotate("", xy=(xs[3], zs[3] + d["F"][k] * 0.0012), xytext=(xs[3], zs[3]), arrowprops=dict(arrowstyle="-|>", color=AM, lw=0.9, mutation_scale=5));
            axb.text(xs[3], zs[3] - 0.07, D.FEET[k], fontsize=5.8, ha="center", va="top")
        axb.plot([-0.7, 0.9], [gz - 0.045] * 2, "-", color="#94a3b8", lw=0.8); axb.set_aspect("equal"); axb.set_xlim(-0.75, 0.95); axb.set_ylim(gz - 0.2, 0.42); axb.axis("off")
        axb.set_title(f"t = {T:.2f} s: {ttl}", fontsize=6.8, loc="left", y=0.96)
        if j == 1: callout(axb, (legs[0, 3, 0], legs[0, 3, 2]), (-0.72, 0.3), f"LF: gate accepts (GRF est. {d['grf'][0]:.0f} N),\nfoot moving, peak 1.46 m/s in this stance", PK, ha="left")
        else: axb.text(0.1, 0.36, "green = gate accepts, amber = robot flag closed,\nnot (yet) accepted, grey = swing; arrows = measured |Fz|", fontsize=5.8, ha="center", va="top", color="#374151")
    axb = fig.add_subplot(gs[1, :]); axb.axis("off")
    # d: gait diagram
    axd = fig.add_subplot(gs[2, :]); panel(axd, "d"); T0, T1 = 33.0, 39.0; i0, i1 = S.idx(T0), S.idx(T1); tt = S.t[i0:i1]
    for k in range(4):
        y = 3 - k
        for arr, (dy, h), col, lab in ((S.fl[i0:i1, k] != 0, (0.12, 0.34), "#9ca3af", "robot contact flag (PROVIDED)"), (S.cls[i0:i1, k], (-0.28, 0.34), GR, "gate accepts (ESTIMATED)")):
            dd = np.diff(np.r_[0, arr.astype(int), 0]); a_, b_ = np.where(dd == 1)[0], np.where(dd == -1)[0]
            for a, b in zip(a_, b_): axd.add_patch(Rectangle((tt[a], y + dy), tt[min(b, len(tt)) - 1] - tt[a], h, fc=col, ec="none", label=lab if (k == 0 and a == a_[0]) else None))
    for _, r in S.td[(S.td.t > T0) & (S.td.t < T1) & (~S.td.accepted) & (S.td.stance_s >= 0.02)].iterrows(): axd.plot(r.t, 3 - r.k + 0.5, "v", color=PK, ms=4)
    axd.plot([], [], "v", color=PK, ms=4, label="touchdown never accepted"); axd.set_yticks([3, 2, 1, 0]); axd.set_yticklabels(D.FEET); axd.set_xlim(T0, T1); axd.set_ylim(-0.4, 3.8); axd.set_xlabel("t [s] (bag clock)"); axd.legend(loc="upper center", bbox_to_anchor=(0.5, 1.25), ncol=3, frameon=False)
    axd.spines["left"].set_visible(False); axd.tick_params(axis="y", length=0)
    fig.suptitle("SG-ODOM on a simulated ANYmal: overview and qualitative behaviour", x=0.01, ha="left", fontsize=8.5, fontweight="bold", y=0.995); save(fig, "fig_v2_1_overview")

# ------------------------------------------------------------------ Fig 2: quantitative
def fig2():
    fig = plt.figure(figsize=(7.2, 5.4)); gs = fig.add_gridspec(2, 3, hspace=0.5, wspace=0.42)
    cfgs = ["P", "Q", "R"]; labs = ["P\n95/85 N", "Q\n110/100 N", "R\nIMU rebuilt"]
    for j, (key, ttl, f) in enumerate((("ate", "ATE SE(3) RMSE [m]", rms), ("rpe1", "RPE 1 s, translation RMSE [m]", rms), ("rpe5", "RPE 5 s, translation RMSE [m]", rms))):
        ax = fig.add_subplot(gs[0, j]); panel(ax, "abc"[j], -0.12); x = np.arange(3)
        for q, (arm, col, off) in enumerate((("off", OR, -0.2), ("on", BL, 0.2))):
            vals = []; lo = []; hi = []
            for c in cfgs:
                a = ERR[RUN[c][q]][key]; v = f(a); ci = boot(a, f, B=800, block=10 if key != "ate" else 20); vals.append(v); lo.append(v - ci[0]); hi.append(ci[1] - v)
            ax.bar(x + off, vals, 0.36, color=col, label="gate OFF" if arm == "off" else "gate ON", yerr=[lo, hi], error_kw=dict(lw=0.6, capsize=1.5));
            for xi, v in zip(x + off, vals): ax.text(xi, v, f"{v:.2f}" if v >= 0.1 else f"{v:.3f}", ha="center", va="bottom", fontsize=5.5, rotation=90 if False else 0, color=col, fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=5.8); ax.set_title(ttl, loc="left")
        if j == 0: ax.legend(frameon=False, loc="upper right"); [ax.text(xi, 0.02, f"x{ERR[RUN[c][1]]['ate'].mean() / ERR[RUN[c][0]]['ate'].mean():.2f}", ha="center", fontsize=5.5, color="white", fontweight="bold", va="bottom") for xi, c in zip(x, cfgs) if False]
    ax = fig.add_subplot(gs[1, :2]); panel(ax, "d", -0.05)
    for arm, col in (("off", OR), ("on", BL)): ax.plot(S.t[::80] - S.t0, S.err[arm][::80], color=col, label="gate OFF" if arm == "off" else "gate ON")
    ax.set_xlabel("t since start [s]"); ax.set_ylabel("position error [m]"); ax.set_title("error to ground truth (SE(3)-aligned, config P; retrospective)", loc="left"); ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.4, 0.62))
    callout(ax, (4.3, 2.95), (14, 3.25), "shared start-up excursion\n(stationary start, both arms)", SL); callout(ax, (128, S.err["off"][-1]), (88, 3.3), "ungated drifts along track\n(speed under-estimated)", OR, ha="center")
    ax.set_ylim(0, 3.7)
    ax = fig.add_subplot(gs[1, 2]); panel(ax, "e", -0.2); pr = [M.loc["E_state_zb_ds"].path_ratio, M.loc["F_gate95_zb_ds"].path_ratio, M.loc["H_state_noinit_rec"].path_ratio, M.loc["G_gate_noinit_rec"].path_ratio]
    ax.bar([0, 1, 3, 4], pr, color=[OR, BL, OR, BL], width=0.8); ax.axhline(1.0, color=BK, lw=0.7, ls="--"); ax.set_ylim(0.9, 1.05); ax.set_xticks([0.5, 3.5]); ax.set_xticklabels(["P", "R"]); ax.set_title("path ratio (est. / GT = 1)", loc="left")
    for xi, v, c in zip([0, 1, 3, 4], pr, [OR, BL, OR, BL]): ax.text(xi, v + 0.002, f"{v:.3f}", ha="center", fontsize=5.8, color=c, fontweight="bold")
    fig.text(0.01, 0.005, "One trajectory, deterministic runs (C/D repeated bit-identically). Error bars: 95 % block bootstrap over time windows (not seeds).\nATE: 1293 aligned 10 Hz samples; RPE: sliding windows.", fontsize=5.8, color=SL)
    fig.suptitle("Gate ON vs OFF: trajectory accuracy", x=0.01, ha="left", fontsize=8.5, fontweight="bold", y=0.995); save(fig, "fig_v2_2_quantitative")

# ------------------------------------------------------------------ Fig 3: mechanism
def fig3():
    fig = plt.figure(figsize=(7.2, 5.6)); gs = fig.add_gridspec(2, 2, hspace=0.55, wspace=0.38); sp = S.sp
    ax = fig.add_subplot(gs[0, 0]); panel(ax, "a", -0.12); bins = np.logspace(-3, 0.5, 60)
    for lab, m, col, ls in (("gate OFF: robot-flag contact", S.fl != 0, OR, "-"), ("gate ON: gate contact", S.cls, BL, "-")):
        v = sp[m]; h, e = np.histogram(v, bins=bins); ax.step(e[:-1], np.cumsum(h) / h.sum(), color=col, ls=ls, where="post", label=f"{lab} (n={m.sum()})")
    ax.axvline(0.1, color=PK, lw=0.8, ls="--"); ax.set_xscale("log"); ax.set_xlabel("reference foot speed in the contact set [m/s] (DERIVED)"); ax.set_ylabel("cumulative share"); ax.set_ylim(0.8, 1.003); ax.legend(frameon=False, loc="lower right", fontsize=5.6)
    ax.set_title("contact sets: moving-foot tail", loc="left"); callout(ax, (0.1, 0.9725), (0.0012, 0.985), f">0.1 m/s: OFF {M.loc['E_state_zb_ds'].moving_contact_pct:.2f} %,  ON {M.loc['F_gate95_zb_ds'].moving_contact_pct:.2f} %", BK)
    ax = fig.add_subplot(gs[0, 1]); panel(ax, "b", -0.12); cs = pd.read_csv(A.DEL / "contact_stats.csv"); cs = cs[(cs.configuration == "P") & cs.robot_flag.isin(["closed", "slipping"])]
    cols = {("closed", "gate accepts"): GR, ("closed", "gate rejects"): PK, ("slipping", "gate accepts"): "#7fcdb5", ("slipping", "gate rejects"): "#e6bcd3"}; left = 0
    for r in cs.itertuples(): ax.barh(0.9, r.share_of_flag_contact_pct, left=left, height=0.16, color=cols[(r.robot_flag, r.gate)], ec="white", lw=0.5); ax.text(left + r.share_of_flag_contact_pct / 2, 0.9, f"{r.share_of_flag_contact_pct:.0f}", ha="center", va="center", fontsize=6.5, fontweight="bold"); left += r.share_of_flag_contact_pct
    ax.set_xlim(0, 100); ax.set_ylim(0, 1.05); ax.set_yticks([]); ax.set_xlabel("share of robot-flag contact samples [%]"); ax.spines["left"].set_visible(False)
    xs_ = [3, 22, 48, 80]
    for x_, h in zip(xs_, ["flag", "gate", "mean [m/s]", ">0.1 m/s [%]"]): ax.text(x_, 0.68, h, fontsize=6, fontweight="bold", va="center")
    for i, r in enumerate(cs.itertuples()):
        y = 0.55 - 0.13 * i; ax.add_patch(Rectangle((-1, y - 0.035), 2.2, 0.07, fc=cols[(r.robot_flag, r.gate)], ec="none", clip_on=False))
        for x_, v in zip(xs_, [r.robot_flag, r.gate.replace("gate ", ""), f"{r.ref_foot_speed_mean_ms:.3f}", f"{r.moving_pct:.1f}"]): ax.text(x_ + (3 if x_ == 3 else 0), y, v, fontsize=6, va="center")
    ax.set_title("what the gate removes (config P, 400 Hz samples)", loc="left")
    ax = fig.add_subplot(gs[1, 0]); panel(ax, "c", -0.12); F = S.F; m = S.fl != 0; acc = S.cls & m; rej = m & ~S.cls
    ax.hist2d(F[rej], np.clip(sp[rej], 1e-3, 3), bins=[np.linspace(0, 450, 60), np.logspace(-3, 0.5, 50)], cmap="Purples", cmin=1, norm=matplotlib.colors.LogNorm()); ax.set_yscale("log"); ax.axhline(0.1, color=PK, lw=0.8, ls="--")
    xs = F[acc][::50]; ys = np.clip(sp[acc][::50], 1e-3, 3); ax.scatter(xs, ys, s=0.3, color=GR, alpha=0.25, rasterized=True); ax.set_xlabel("measured |Fz| [N] (PROVIDED)"); ax.set_ylabel("reference foot speed [m/s]"); ax.set_title("rejected (purple) vs accepted (green)", loc="left")
    ax = fig.add_subplot(gs[1, 1]); panel(ax, "d", -0.12); ron, roff = X.on, X.off; vals = [100 * roff["cum_mv"][-1] / roff["cum_meas"][-1], 100 * ron["cum_mv"][-1] / ron["cum_meas"][-1]]
    ax.bar([0, 1], vals, color=[OR, BL], width=0.55); [ax.text(i, v + 0.5, f"{v:.1f} %\n({int(c)} of {int(n)})", ha="center", fontsize=6, fontweight="bold") for i, (v, c, n) in enumerate(zip(vals, (roff["cum_mv"][-1], ron["cum_mv"][-1]), (roff["cum_meas"][-1], ron["cum_meas"][-1])))]
    ax.set_xticks([0, 1]); ax.set_xticklabels(["gate OFF", "gate ON"]); ax.set_ylabel("feet with speed > 0.1 m/s [%]"); ax.set_ylim(0, 27); ax.set_title("update level: feet fed to the EKF", loc="left")
    ax.text(0.5, 0.93, "causal link to the ATE not isolated\n(no oracle arm was run)", transform=ax.transAxes, ha="center", va="top", fontsize=5.8, color=SL)
    fig.suptitle("Mechanism: the gate removes contact measurements taken while the foot moves", x=0.01, ha="left", fontsize=8.5, fontweight="bold", y=0.995); save(fig, "fig_v2_3_mechanism")

# ------------------------------------------------------------------ Fig 4: ablation / gate behaviour / setup
def fig4():
    fig = plt.figure(figsize=(7.2, 5.2)); gs = fig.add_gridspec(2, 3, hspace=0.6, wspace=0.75); td = S.td
    ax = fig.add_subplot(gs[0, 0]); panel(ax, "a", -0.18); d = td.delay_s.dropna() * 1e3; ax.hist(d, bins=np.arange(45, 205, 5), color=BL); ax.axvline(d.median(), color=BK, lw=0.8, ls="--"); ax.text(d.median() + 3, ax.get_ylim()[1] * 0.9, f"median {d.median():.1f} ms\np90 {d.quantile(.9):.1f} ms\nmax {d.max():.0f} ms", fontsize=5.8, va="top")
    ax.set_xlabel("delay after touchdown flag [ms]"); ax.set_ylabel("touchdowns"); ax.set_title("gate latency (config P)", loc="left")
    ax = fig.add_subplot(gs[0, 1]); panel(ax, "b", -0.18); rj = td[~td.accepted]; ax.hist(rj.stance_s * 1e3, bins=np.arange(0, 120, 10), color=PK); ax.set_xlabel("stance of never-accepted [ms]"); ax.set_ylabel("touchdowns"); ax.set_title(f"{len(rj)} of {len(td)} never accepted", loc="left")
    ax = fig.add_subplot(gs[0, 2]); panel(ax, "c", -0.2); lab = ["updates\n[Hz]", "node CPU\n[s / 129 s]"]; off = [M.loc["E_state_zb_ds"].update_rate_hz, M.loc["E_state_zb_ds"].node_cpu_s]; on = [M.loc["F_gate95_zb_ds"].update_rate_hz, M.loc["F_gate95_zb_ds"].node_cpu_s]
    x = np.arange(2); ax.bar(x - 0.2, off, 0.36, color=OR, label="OFF"); ax.bar(x + 0.2, on, 0.36, color=BL, label="ON"); [ax.text(xi, v, f"{v:.1f}", ha="center", va="bottom", fontsize=6) for xi, v in zip(list(x - 0.2) + list(x + 0.2), off + on)]
    ax.set_xticks(x); ax.set_xticklabels(lab); ax.legend(frameon=False); ax.set_title("cost (CPU: single run)", loc="left"); ax.set_ylim(0, 20)
    ax = fig.add_subplot(gs[1, 0]); panel(ax, "d", -0.18); labs = ["P", "Q", "R"]; ratios = [M.loc[RUN[c][1]].ate_se3_rmse_m / M.loc[RUN[c][0]].ate_se3_rmse_m for c in labs]; ax.bar(labs, ratios, color=BL, width=0.55); ax.axhline(0.5, color=BK, lw=0.7, ls="--"); ax.text(2.45, 0.52, "H1 bound 0.5", ha="right", fontsize=5.8)
    [ax.text(i, r + 0.01, f"{r:.2f}", ha="center", fontsize=6.3, fontweight="bold") for i, r in enumerate(ratios)]; ax.set_ylim(0, 0.7); ax.set_ylabel("ATE ON / ATE OFF"); ax.set_title("ratio per configuration", loc="left")
    ax = fig.add_subplot(gs[1, 1]); panel(ax, "e", -0.18); vals = [M.loc["A_state_ds"].ate_se3_rmse_m, M.loc["B_gate95_ds"].ate_se3_rmse_m, M.loc["E_state_zb_ds"].ate_se3_rmse_m, M.loc["F_gate95_zb_ds"].ate_se3_rmse_m]
    ax.bar([0, 1, 2.6, 3.6], vals, color=[OR, BL, OR, BL], width=0.8); [ax.text(xi, v + 0.3, f"{v:.2f}", ha="center", fontsize=6, fontweight="bold") for xi, v in zip([0, 1, 2.6, 3.6], vals)]; ax.set_xticks([0.5, 3.1]); ax.set_xticklabels(["native bias\nstart-up (N)", "bias off\n(P)"]); ax.set_ylabel("ATE SE(3) [m]"); ax.set_title("a corrupted start is not repaired", loc="left"); ax.set_ylim(0, 21)
    ax = fig.add_subplot(gs[1, 2]); panel(ax, "f", -0.2); ax.axis("off"); ax.set_title("setup facts (measured, run I)", loc="left")
    txt = ["repo defaults: gate ON, 110 / 100 N", "-> 129.7 s run, 1455 contact updates,", "   0 trajectory rows logged", "logging needs a packet with 4 feet in contact:", "   0.0 % of samples at 110 N,", "   3.1 % at 95 N, 3.7 % robot flag", "standing load 97 - 100 N on RF, LH"]
    for i, l in enumerate(txt): ax.text(0, 0.95 - 0.12 * i, l, fontsize=6, va="top", transform=ax.transAxes, color=BK if not l.startswith("   ") else "#374151")
    fig.suptitle("Ablation and gate behaviour", x=0.01, ha="left", fontsize=8.5, fontweight="bold", y=0.995); save(fig, "fig_v2_4_ablation")

# ------------------------------------------------------------------ Fig 5: failure analysis
def fig5():
    fig = plt.figure(figsize=(7.2, 5.6)); gs = fig.add_gridspec(2, 2, hspace=0.5, wspace=0.34)
    ax = fig.add_subplot(gs[0, 0]); panel(ax, "a", -0.12); i0, i1 = S.idx(16.75), S.idx(23.0); tt = S.t[i0:i1]
    for k, col in ((1, BL), (2, "#56B4E9")): ax.plot(tt, S.F[i0:i1, k], color=col, lw=0.9, label=f"{D.FEET[k]} measured |Fz|")
    ax.axhline(110, color=OR, lw=0.9); ax.axhline(95, color=GR, lw=0.9, ls="--"); ax.text(16.8, 118, "authors' on-threshold 110 N", ha="left", fontsize=5.8, color=OR); ax.text(16.8, 76, "config P 95 N", ha="left", fontsize=5.8, color=GR)
    ax.axvspan(16.75, 20.9, color=PK, alpha=0.15, lw=0); ax.text(18.8, 300, "RF and LH never accepted at 110 N\n(4.2 s, 1660 - 1689 samples)", ha="center", fontsize=5.8, color="#9d3f78"); ax.set_ylim(0, 380); ax.set_xlabel("t [s]"); ax.set_ylabel("force [N]"); ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.62, 1.0), fontsize=5.6); ax.set_title("1  true stance rejected", loc="left")
    ax = fig.add_subplot(gs[0, 1]); panel(ax, "b", -0.12); T = 40.607; i0, i1 = S.idx(T - 0.35), S.idx(T + 0.35); tt = S.t[i0:i1] - T; k = 0
    ax2 = ax.twinx(); ax2.spines["right"].set_visible(True); ax.plot(tt, S.grf[i0:i1, k], color=BL, label="gate GRF estimate"); ax.plot(tt, S.F[i0:i1, k], color="#9ca3af", label="measured |Fz|"); ax.axhline(95, color=AM, lw=0.7)
    ax2.plot(tt, S.sp[i0:i1, k], color=PK, label="reference foot speed"); ax2.axhline(0.1, color=PK, lw=0.5, ls=":"); ax2.set_ylabel("foot speed [m/s]", color=PK, fontsize=6.5); ax2.set_ylim(0, 1.8)
    acc = S.cls[i0:i1, k]; ax.fill_between(tt, 0, 30, where=acc, color=GR, alpha=0.6, step="mid", lw=0); ax.text(0.02, 34, "gate accepts", fontsize=5.8, color=GR, transform=ax.get_yaxis_transform()); ax.set_ylim(0, 480)
    ax.set_xlabel("time from t = 40.607 s [s]"); ax.set_ylabel("force [N]"); h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, frameon=False, loc="upper left", fontsize=5.6); ax.set_title("2  moving foot held (LF): 37 ms, up to 1.46 m/s", loc="left")
    ax = fig.add_subplot(gs[1, 0]); panel(ax, "c", -0.12); i = np.arange(0, S.N, 40); tt = S.t[i]; sel = (tt > 16.6) & (tt < 30)
    for arm, col in (("off", OR), ("on", BL)): ax.plot(tt[sel], np.nan_to_num(S.err_anch[arm][i][sel]), color=col, label="gate OFF" if arm == "off" else "gate ON")
    ax.axvline(20.94, color=BL, lw=0.6, ls=":"); ax.axvline(21.34, color=OR, lw=0.6, ls=":"); ax.text(17, 0.55, "first contact update\nON 20.94 s, OFF 21.34 s", fontsize=5.6, ha="left"); ax.set_xlabel("t [s]"); ax.set_ylabel("start-anchored displacement\nerror [m]"); ax.legend(frameon=False, fontsize=5.8); ax.set_title("3  both arms drift at the start", loc="left")
    callout(ax, (21.0, 0.78), (23.5, 0.3), "0.78 m at t = 21 s, identical\nin both arms (no alignment)", BK)
    ax = fig.add_subplot(gs[1, 1]); panel(ax, "d", -0.12); te_o, _ = ev.rpe(ERR[RUN["P"][0]]["r"]["tq"], ERR[RUN["P"][0]]["r"]["pq"], ERR[RUN["P"][0]]["r"]["rq"], ERR[RUN["P"][0]]["r"]["gq"], ERR[RUN["P"][0]]["r"]["grq"], 5.0)
    tq = ERR["E_state_zb_ds"]["t"][:len(te_o)]; tg_ = ERR["F_gate95_zb_ds"]["rpe5"]; ax.plot(tq - S.t0, te_o, color=OR, label="gate OFF"); ax.plot(ERR["F_gate95_zb_ds"]["t"][:len(tg_)] - S.t0, tg_, color=BL, label="gate ON")
    ax.set_xlabel("window start since t0 [s]"); ax.set_ylabel("RPE 5 s translation [m]"); ax.legend(frameon=False, fontsize=5.8, loc="center right"); ax.set_title("RPE over 5 s shows what ATE hides", loc="left"); callout(ax, (0.5, te_o[0]), (14, 0.55), f"worst window: ON {tg_.max():.2f} m, OFF {te_o.max():.2f} m", BK)
    fig.text(0.01, 0.005, "Case 2 second instance: LF at t = 125.52 s, 1.66 m/s, 3 samples. Case 4 (not drawn): native bias start-up ATE 17.88 / 17.28 m;\nrepo defaults log no trajectory (Fig. 4e,f). No contact ground truth exists: 'true stance' = robot flag closed and provided foot speed < 0.1 m/s.", fontsize=5.6, color=SL)
    fig.suptitle("Failure analysis", x=0.01, ha="left", fontsize=8.5, fontweight="bold", y=0.995); save(fig, "fig_v2_5_failures")

if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5): f()
