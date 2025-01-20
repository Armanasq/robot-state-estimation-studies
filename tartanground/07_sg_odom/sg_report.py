"""SG-ODOM figures (pdf + png, serif, light background) and evaluation.md.   python3 sg_report.py   (after sg_analysis.py; videos are independent)
Every number in evaluation.md is read from deliverables/metrics.csv / contact_stats.csv / failure_cases.csv or recomputed here from the run outputs; none is typed in by hand except the setup facts of runs/sg_odom/NOTES.md."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import sg_analysis as A
DEL = A.DEL; FIG = DEL / "figures"; FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "legend.frameon": False, "figure.constrained_layout.use": True, "figure.facecolor": "white", "axes.facecolor": "white", "axes.grid": True, "grid.alpha": .25, "grid.linewidth": .4})
OFFC, ONC, GTC, BLU, ORG = "#b2182b", "#1b7837", "#111111", "#2166ac", "#d95f02"
def save(fig, n): fig.savefig(FIG / f"{n}.pdf", bbox_inches="tight"); fig.savefig(FIG / f"{n}.png", bbox_inches="tight"); plt.close(fig)
m = pd.read_csv(DEL / "metrics.csv").set_index("run"); cs = pd.read_csv(DEL / "contact_stats.csv"); C = A.common(); t = C["t"]; dt = 0.0025
P_OFF, P_ON = A.PAIRS["P"]; ro, rg = A.run(P_OFF), A.run(P_ON); lab = {"P": "P (95/85 N)", "Q": "Q (110/100 N)", "R": "R (rebuilt IMU)"}
def bands(ax, tt, mk, y0, y1, c, a=.9):
    d = np.diff(np.r_[0, mk.astype(int), 0]); s, e = np.where(d == 1)[0], np.where(d == -1)[0]
    for i, j in zip(s, e): ax.add_patch(plt.Rectangle((tt[i], y0), tt[min(j, len(tt) - 1)] - tt[i], y1 - y0, fc=c, ec="none", alpha=a))
def idx(T): return int(round((T - t[0]) / dt))

# ---------------------------------------------------------------- fig1 trajectories
fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.6), gridspec_kw=dict(width_ratios=[1.5, 1, 1.15]))
for key, r, c, l in (("off", ro, OFFC, "gate OFF"), ("on", rg, ONC, "gate ON")): ax[0].plot(r["pa"][:, 0], r["pa"][:, 1], color=c, lw=1, label=l); ax[1].plot(r["pa"][:, 0], r["pa"][:, 1], color=c, lw=1)
for a in ax[:2]: a.plot(ro["gq"][:, 0], ro["gq"][:, 1], color=GTC, lw=1.6, ls="-", zorder=0, label="ground truth (simulator)")
ax[0].set_aspect("equal"); ax[0].set_title("(a) plan view, config P, SE(3)-aligned", fontsize=7.5); ax[0].legend(fontsize=6, loc="upper right"); ax[0].set_xlabel("x (m)"); ax[0].set_ylabel("y (m)")
ax[1].set_xlim(52, 79); ax[1].set_ylim(-24, -6); ax[1].set_aspect("equal"); ax[1].set_title("(b) zoom, last 28 m (1:1)", fontsize=7.5); ax[1].set_xlabel("x (m)")
for c_, ls in (("P", "-"), ("Q", "-"), ("R", "-")):
    off, on = A.PAIRS[c_]; col = {"P": "0", "Q": "1", "R": "2"}[c_]
    for tag, c, l in ((off, OFFC, "--"), (on, ONC, "-")): r = A.run(tag); ax[2].plot(r["tq"] - r["tq"][0], r["err"], color=c, ls=l, lw=.9, alpha={"P": 1, "Q": .65, "R": .4}[c_])
ax[2].set_xlabel("time since start (s)"); ax[2].set_ylabel("position error after SE(3) fit (m)"); ax[2].set_title("(c) error to ground truth; P solid/dark, Q, R lighter", fontsize=7.5); ax[2].plot([], [], color=OFFC, ls="--", label="OFF"); ax[2].plot([], [], color=ONC, label="ON"); ax[2].legend(fontsize=6)
save(fig, "fig1_trajectories")

# ---------------------------------------------------------------- fig2 drift
fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.3)); dist = lambda r: np.r_[0, np.cumsum(np.linalg.norm(np.diff(r["gq"], axis=0), axis=1))]
for c_, al in (("P", 1), ("Q", .6), ("R", .35)):
    off, on = A.PAIRS[c_]
    for tag, c, ls in ((off, OFFC, "--"), (on, ONC, "-")): r = A.run(tag); ax[0].plot(dist(r), r["err"], color=c, ls=ls, lw=.9, alpha=al)
ax[0].plot([0, 143], [0, 1.43], color="k", ls=":", lw=.6); ax[0].text(70, 1.0, "1 % of distance", fontsize=6); ax[0].set_xlabel("distance travelled (m)"); ax[0].set_ylabel("position error (m)"); ax[0].set_title("(a) drift vs distance", fontsize=7.5)
for tag, c, l in ((P_OFF, OFFC, "OFF"), (P_ON, ONC, "ON")):
    r = A.run(tag); te, _ = A.ev.rpe(r["tq"], r["pq"], r["rq"], r["gq"], r["grq"], 5.0); ax[1].plot(r["tq"][:len(te)] - r["tq"][0], te, color=c, lw=.8, label=f"{l}: RMSE {np.sqrt((te ** 2).mean()):.3f} m")
ax[1].set_xlabel("time since start (s)"); ax[1].set_ylabel("RPE over 5 s, translation (m)"); ax[1].legend(fontsize=6); ax[1].set_title("(b) RPE 5 s, config P", fontsize=7.5)
for tag, c, l in ((P_OFF, OFFC, "OFF"), (P_ON, ONC, "ON")):
    r = A.run(tag); g = r["gq"]; tg = np.zeros_like(g); tg[5:-5] = g[10:] - g[:-10]; sp = np.linalg.norm(tg, axis=1); u = tg / np.maximum(sp, 1e-9)[:, None]; al_ = ((r["pa"] - g) * u).sum(1); al_[sp < 0.5] = np.nan
    ax[2].plot(r["tq"] - r["tq"][0], al_, color=c, lw=.9, label=f"{l}: path ratio {m.loc[tag, 'path_ratio']:.3f}")
ax[2].axhline(0, color="k", lw=.5); ax[2].set_xlabel("time since start (s)"); ax[2].set_ylabel("along-track error (m)"); ax[2].legend(fontsize=6); ax[2].set_title("(c) the ungated arm under-estimates speed", fontsize=7.5)
save(fig, "fig2_drift_over_time")

# ---------------------------------------------------------------- fig3 contact timeline (config P)
T0 = 60.0; ia, ib = idx(T0), idx(T0 + 3.0); tt = t[ia:ib]; fig, ax = plt.subplots(4, 1, figsize=(7.2, 3.6), sharex=True)
for q, a in enumerate(ax):
    f = rg["flag"][ia:ib, q]; bands(a, tt, f == 1, 0, 400, "#92c5de", .6); bands(a, tt, f == 2, 0, 400, "#f4a582", .6); a.plot(tt, np.abs(C["wrench"][ia:ib, q, 2]), color="k", lw=.6, label="simulator |Fz|"); a.plot(tt, np.abs(rg["grf"][ia:ib, q]), color=BLU, lw=.7, label="gate input (GRF from torques)")
    bands(a, tt, rg["cls"][ia:ib, q], 360, 400, ONC, 1); a.axhline(95, color=ORG, ls="--", lw=.6); a.set_ylim(0, 400); a.set_ylabel(f"{A.FEET[q]}  F (N)"); a.grid(False)
h_, l_ = ax[0].get_legend_handles_labels(); fig.legend(h_, l_, fontsize=6, ncol=2, loc="lower center", bbox_to_anchor=(.5, -.04)); ax[-1].set_xlabel("t (s)"); ax[0].set_title("Foot contacts, config P: robot flag (blue = closed, orange = slipping), measured and estimated normal force, gate accept (green bar), 95 N threshold (dashed)", fontsize=7)
save(fig, "fig3_foot_contact_timeline")

# ---------------------------------------------------------------- fig4 gating signals
rg_td = A.touchdowns(rg)
fig, ax = plt.subplots(3, 2, figsize=(7.4, 3.9), sharex="col", gridspec_kw=dict(height_ratios=[2, 1, 1]))
for col, (T1, T2, q, ttl) in enumerate(((61.0, 62.6, 2, "(a) ordinary touchdowns, LH foot"), (40.25, 41.05, 0, "(b) a foot that slides under load is accepted (LF)"))):
    ia, ib = idx(T1), idx(T2); tt = t[ia:ib]; grf = np.abs(rg["grf"][:, q]); _, cnt, dl = A.gate_internals(grf, 95, 85); a1, a2, a3 = ax[:, col]
    a1.plot(tt, np.abs(C["wrench"][ia:ib, q, 2]), color="0.6", lw=.6, label="simulator |Fz|"); a1.plot(tt, grf[ia:ib], color=BLU, lw=.9, label="GRF from J$^T\\tau$ (gate input)"); a1.axhline(95, color=ORG, ls="--", lw=.7); a1.axhline(85, color=ORG, ls=":", lw=.7); bands(a1, tt, rg["cls"][ia:ib, q], 0, 420, ONC, .15); a1.set_ylim(0, 420)
    a1.set_title(ttl, fontsize=7.5); a2.plot(tt, dl[ia:ib], color=OFFC, lw=.6); a2.axhline(40, color=ORG, ls="--", lw=.7); a2.set_ylim(0, 100); a2.set_ylabel("|dF| (N)\nstability measure", fontsize=6.5); a3.fill_between(tt, 0, cnt[ia:ib], color=BLU, alpha=.5, step="post"); a3.axhline(20, color=ORG, ls="--", lw=.7); a3.set_ylabel("dwell\n(samples)", fontsize=6.5); a3.set_xlabel("t (s)")
    for r_ in rg_td[(rg_td.k == q) & (rg_td.t > T1) & (rg_td.t < T2)].itertuples():
        a1.axvline(r_.t, color="k", lw=.5, alpha=.6)
        if r_.accepted: a1.plot(r_.t + r_.delay_s, 25, "^", color=ONC, ms=4)
        else: a1.plot(r_.t, 25, "x", color=OFFC, ms=5)
    if col == 1:
        a4 = a1.twinx(); a4.plot(tt, C["speed"][ia:ib, q], color=ORG, lw=.9); a4.set_ylim(0, 3); a4.set_ylabel("reference foot speed (m/s)", color=ORG, fontsize=6.5); a4.grid(False); a4.spines["right"].set_visible(True)
ax[0, 0].set_ylabel("force (N)"); ax[0, 0].legend(fontsize=6, loc="upper right"); fig.suptitle("Gate signals (config P): thresholds 95/85 N (dashed/dotted), max |dF| 40 N, 20-sample dwell; black lines = robot's own touchdown, triangle = accepted correction, x = rejected", fontsize=6.5, y=1.0)
save(fig, "fig4_gating_signals")

# ---------------------------------------------------------------- fig5 foot velocity and what the gate removes
fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.4)); sp = C["speed"]; fl = ro["flag"] != 0; cl = rg["cls"]; xs = np.logspace(-3, .5, 200)
for mk, c, l in ((fl, OFFC, "robot flag set (ungated)"), (cl, ONC, "gated set")): v = np.sort(sp[mk]); ax[0].plot(v, np.arange(1, len(v) + 1) / len(v), color=c, lw=1, label=l)
ax[0].set_xscale("log"); ax[0].axvline(A.MOVING, color="k", ls=":", lw=.6); ax[0].set_xlabel("reference foot speed in the contact set (m/s)"); ax[0].set_ylabel("cumulative fraction"); ax[0].legend(fontsize=6, loc="upper left"); ax[0].set_xlim(1e-3, 3); ax[0].set_title("(a) true stance foot speed ~ 0", fontsize=7.5)
d = cs[(cs.configuration == "P") & cs.gate.isin(["gate accepts", "gate rejects"]) & cs.robot_flag.isin(["closed", "slipping"])]; xl = [f"{r.robot_flag}\n{r.gate.replace('gate ', '')}" for r in d.itertuples()]
ax[1].bar(range(4), d.moving_pct, color=[ONC, OFFC, ONC, OFFC]); ax[1].set_xticks(range(4)); ax[1].set_xticklabels(xl, fontsize=6); ax[1].set_ylabel("samples with foot > 0.1 m/s (%)"); ax[1].set_title("(b) what the gate accepts / rejects (P)", fontsize=7.5)
for j, r in enumerate(d.itertuples()): ax[1].text(j, r.moving_pct + .2, f"{r.share_of_flag_contact_pct:.0f} % of\nflag samples", ha="center", fontsize=5.5)
for tag, c, l in ((P_OFF, OFFC, "OFF"), (P_ON, ONC, "ON")):
    r = A.run(tag); fs = A.est_foot_speed(r); mk = (r["flag"] != 0) if l == "OFF" else r["cls"]; v = np.sort(fs[mk]); ax[2].plot(v, np.arange(1, len(v) + 1) / len(v), color=c, lw=1, label=f"{l}: own estimate")
ax[2].plot(np.sort(sp[cl]), np.arange(1, cl.sum() + 1) / cl.sum(), color="k", lw=.8, ls="--", label="reference, gated set"); ax[2].set_xscale("log"); ax[2].set_xlim(1e-3, 3); ax[2].set_xlabel("foot speed (m/s)"); ax[2].legend(fontsize=6, loc="upper left"); ax[2].set_title("(c) estimated foot speed (v_est + kinematics)", fontsize=7.5)
save(fig, "fig5_foot_velocity_reliability")

# ---------------------------------------------------------------- fig6 metric summary
fig, ax = plt.subplots(2, 3, figsize=(7.4, 3.9)); keys = [("ate_se3_rmse_m", "ATE, SE(3) RMSE (m)"), ("rpe_1s_trans_rmse_m", "RPE 1 s, translation RMSE (m)"), ("rpe_5s_trans_rmse_m", "RPE 5 s, translation RMSE (m)"), ("update_rate_hz", "contact-update rate (Hz)"), ("path_ratio", "path length ratio (est/GT)"), ("node_cpu_s", "node CPU time per 129 s replay (s)")]
cpu_alt = {"D_state_noinit_ds": "D2_state_noinit_ds_repeat", "C_gate_noinit_ds": "C2_gate_noinit_ds_repeat"}
for a, (k, ttl) in zip(ax.flat, keys):
    for j, c_ in enumerate(["P", "Q", "R"]):
        off, on = A.PAIRS[c_]; vo = m.loc[cpu_alt.get(off, off), k]; vn = m.loc[cpu_alt.get(on, on), k]; a.bar(j - .19, vo, .38, color=OFFC); a.bar(j + .19, vn, .38, color=ONC); a.text(j - .19, vo, f"{vo:.2f}" if vo < 10 else f"{vo:.1f}", ha="center", va="bottom", fontsize=5.5); a.text(j + .19, vn, f"{vn:.2f}" if vn < 10 else f"{vn:.1f}", ha="center", va="bottom", fontsize=5.5)
    a.set_xticks(range(3)); a.set_xticklabels(["P", "Q", "R"]); a.set_title(ttl, fontsize=7); a.grid(axis="x", visible=False)
ax[1, 1].axhline(1, color="k", lw=.6, ls="--"); ax[1, 1].set_ylim(.9, 1.06); ax[1, 0].legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=OFFC), plt.Rectangle((0, 0), 1, 1, fc=ONC)], labels=["gate OFF", "gate ON"], fontsize=6, loc="lower left")
save(fig, "fig6_metrics_summary")

# ---------------------------------------------------------------- fig7 gate behaviour
td = A.touchdowns(rg); fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.2)); ac = td[td.accepted]
ax[0].hist(ac.delay_s * 1e3, bins=np.arange(45, 210, 5), color=BLU); ax[0].axvline(ac.delay_s.median() * 1e3, color="k", ls="--", lw=.7); ax[0].set_xlabel("acceptance delay after the robot's touchdown flag (ms)"); ax[0].set_ylabel("touchdowns"); ax[0].set_title(f"(a) n = {len(ac)}, median {ac.delay_s.median() * 1e3:.1f} ms, p90 {ac.delay_s.quantile(.9) * 1e3:.1f} ms", fontsize=7)
rj = td[~td.accepted]; ax[1].hist(rj.stance_s * 1e3, bins=np.logspace(0, 2.2, 14), color=OFFC); ax[1].set_xscale("log"); ax[1].set_xlabel("flag stance length of rejected touchdowns (ms)"); ax[1].set_title(f"(b) {len(rj)} of {len(td)} never accepted (stance < 50 ms dwell)", fontsize=7)
ax[2].bar(A.FEET, [td[td.k == q].accepted.mean() * 100 for q in range(4)], color=BLU); ax[2].set_ylim(90, 100.5); ax[2].set_ylabel("touchdowns accepted (%)"); ax[2].set_title("(c) per foot", fontsize=7); save(fig, "fig7_gate_behaviour")

# ---------------------------------------------------------------- fig8 schematic validation
fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.3)); X = A.fk_legs(); i = idx(61.0); Rm = C["Rb"][i].as_matrix()
for q in range(4):
    pts = X[i, q]; ax[0].plot(pts[:, 0], pts[:, 2], "o-", color="0.3", ms=2, lw=1); ax[1].plot(pts[:, 0], pts[:, 1], "o-", color="0.3", ms=2, lw=1); ax[0].text(pts[3, 0], pts[3, 2] - .05, A.FEET[q], fontsize=5.5, ha="center")
for a, (xl_, yl_) in zip(ax[:2], (("x forward (m)", "z up (m)"), ("x forward (m)", "y left (m)"))): a.set_aspect("equal"); a.set_xlabel(xl_); a.set_ylabel(yl_)
ax[0].plot([-.409, .409, .409, -.409, -.409], [-.03, -.03, .14, .14, -.03], color="k", lw=.7); ax[1].plot([-.409, .409, .409, -.409, -.409], [-.14, -.14, .14, .14, -.14], color="k", lw=.7)
ax[0].set_title("(a) side view, kinematic schematic (t = 61 s)", fontsize=7); ax[1].set_title("(b) top view", fontsize=7)
err = np.concatenate([np.linalg.norm(C["foot_w"][:, q] - C["pos_odom"][:, q], axis=1)[C["state"][:, q] != 0] for q in range(4)]) * 1e3; ax[2].hist(err, bins=60, range=(0, 30), color=BLU); ax[2].set_xlabel("|FK foot - provided foot position| in contact (mm)"); ax[2].set_ylabel("samples"); ax[2].set_title(f"(c) mean {err.mean():.1f} mm, p99 {np.percentile(err, 99):.1f} mm", fontsize=7)
save(fig, "fig8_robot_schematic_check")

# ---------------------------------------------------------------- fig9 failure cases
fig, ax = plt.subplots(2, 2, figsize=(7.4, 4.4)); Q = A.run("C_gate_noinit_ds")
a = ax[0, 0]; ia, ib = idx(16.75), idx(21.6); tt = t[ia:ib]
for q, c in ((1, ORG), (2, OFFC), (0, "0.5")): a.plot(tt, np.abs(Q["grf"][ia:ib, q]), color=c, lw=.8, label=f"{A.FEET[q]}: gate input")
a.axhline(110, color="k", ls="--", lw=.7); a.axhline(95, color="0.5", ls=":", lw=.7); a.text(21.55, 112, "110 N (authors')", fontsize=6, ha="right"); a.text(21.55, 86, "95 N (P)", fontsize=6, ha="right"); a.set_ylim(0, 320); a.set_xlabel("t (s)"); a.set_ylabel("force (N)"); a.legend(fontsize=6, loc="upper left"); a.set_title("(1) true stance rejected: RF, LH carry 97-100 N, no accept for 4.2 s", fontsize=7)
a = ax[0, 1]; ia, ib = idx(40.2), idx(40.9); tt = t[ia:ib]; a.plot(tt, C["speed"][ia:ib, 0], color=ORG, lw=1, label="LF reference foot speed"); a.set_ylim(0, 2); a.set_ylabel("m/s"); a2 = a.twinx(); a2.plot(tt, np.abs(rg["grf"][ia:ib, 0]), color=BLU, lw=.8); a2.set_ylim(0, 500); a2.set_ylabel("GRF estimate (N)", color=BLU); a2.grid(False); a2.spines["right"].set_visible(True); bands(a2, tt, rg["cls"][ia:ib, 0], 0, 500, ONC, .15); a.axhline(A.MOVING, color="k", ls=":", lw=.6); a.set_xlabel("t (s)"); a.set_title("(2) foot sliding at up to 1.5 m/s while the gate holds it (green)", fontsize=7); a.legend(fontsize=6, loc="upper left")
a = ax[1, 0]; ia, ib = idx(16.92), idx(26.0); tt = t[ia:ib]
for key, c in (("off", OFFC), ("on", ONC)):
    r = A.run(A.MAIN[key]); e = np.stack([np.interp(tt, r["te"], r["pe"][:, q]) for q in range(3)], 1); e = (e - e[0]) @ r["Ra"].T; a.plot(tt, np.linalg.norm(e - (C["pos"][ia:ib] - C["pos"][ia]), axis=1), color=c, lw=1.2, label=("OFF" if key == "off" else "ON"))
    a.axvline(r["te"][np.searchsorted(r["te"], r["tr"][r["tr"].kind.isin(["touchdown_contact", "periodic_contact"])].timestamp_s.values[0])], color=c, ls=":", lw=.8)
a.set_xlabel("t (s)"); a.set_ylabel("displacement error since start (m)"); a.legend(fontsize=6); a.set_title("(3) both arms drift 0.78 m before the first contact update", fontsize=7)
a = ax[1, 1]
for tag, c, l in (("E_state_zb_ds", OFFC, "P OFF"), ("F_gate95_zb_ds", ONC, "P ON"), ("A_state_ds", "#7b3294", "native bias OFF"), ("B_gate95_ds", BLU, "native bias ON")): r = A.run(tag); a.plot(r["tq"] - r["tq"][0], r["err"], color=c, lw=1, label=l)
a.set_xlabel("time since start (s)"); a.set_ylabel("position error, SE(3) fit (m)"); a.legend(fontsize=6); a.set_title("(4) native startup bias estimate ruins both arms", fontsize=7); save(fig, "fig9_failure_cases")
print("figures written:", sorted(p.name for p in FIG.glob("*.png")))

# ================================================================= metric definitions + evaluation.md
DEF = dict(run="run id = runs/sg_odom/out/<run>", configuration="P / Q / R / N / D, see evaluation.md section 4", gate="ON = anymal_contact_classifier stability_gate, OFF = state (robot contact flag)", force_on_N="gate 'on' force threshold (N), blank for OFF",
  native_bias_startup="bias_recalc_at_start true (repo default) or false", full_contact_init="false = estimator.disable_full_contact_initialization true", trajectory_rows="rows written by the node to invariant_ekf_trajectory.csv", status="ok or 'no trajectory logged'",
  contact_events="contact packets that produced an update (node metrics)", contact_measurements="foot measurements used by those updates (node metrics)", contact_residual_mean_m="mean norm of (predicted foothold in the body frame - kinematic foot measurement) after each update (node metrics)",
  contact_residual_rms_m="rms of the same", contact_residual_max_m="max of the same", node_cpu_s="utime+stime of the node process over the 129.7 s real-time replay (runs/*/cpu.txt); blank where not recorded", replay_wall_s="wall time of the replay (replay-bound, not a speed measure)",
  node_cpu_pct_of_realtime="node_cpu_s / 129.2 s", frac_samples_any_foot_in_contact="fraction of the 51763 400 Hz samples with at least one foot in the arm's contact set", frac_samples_all4_in_contact="same, all four feet", mean_feet_in_contact="mean size of the contact set",
  touchdowns_measured="open->closed/slipping transitions of the robot flag (all feet)", touchdowns_accepted="of those, the gate classifier rises before the next measured release", touchdown_acceptance_pct="100 x accepted / measured", accept_delay_median_ms="delay between the robot's touchdown flag and the gate's acceptance (accepted ones)",
  accept_delay_p90_ms="90th percentile of the same", accept_delay_mean_ms="mean of the same", frac_flag_contact_samples_rejected_pct="% of robot-flag contact samples (foot x 400 Hz) the gate does not hold in contact",
  duration_s="duration of the evaluated GT span", gt_path_m="GT path length (10 Hz poses)", est_path_m="estimated path length at GT times", path_ratio="est_path / gt_path", ate_se3_rmse_m="RMSE of position after SE(3) Umeyama alignment on 10 Hz GT (no scale)",
  ate_se3_mean_m="mean of the same", ate_se3_median_m="median", ate_se3_max_m="max", ate_se3_final_m="error at the last GT time", ate_se3_rmse_pct_of_path="100 x ATE rmse / gt_path", ate_yaw4dof_rmse_m="RMSE after a yaw + translation alignment (gravity observable)",
  rpe_1s_trans_rmse_m="RMSE over all windows of | body-frame relative translation (est) - (GT) | for a 1 s window", rpe_1s_trans_max_m="max of the same", rpe_1s_rot_rmse_deg="RMSE of the relative rotation error (geodesic) over 1 s", rpe_5s_trans_rmse_m="as 1 s, 5 s window", rpe_5s_trans_max_m="max", rpe_5s_rot_rmse_deg="as 1 s, 5 s window",
  updates_touchdown="updates triggered by a touchdown (trajectory kind touchdown_contact)", updates_timeout="updates triggered by the 0.1 s timeout (periodic_contact)", updates_total="sum", update_rate_hz="updates_total / logged span",
  contact_samples="foot x 400 Hz samples the arm treats as contact (flag != 0 for OFF, gate classified for ON)", ref_foot_speed_mean_ms="mean REFERENCE foot speed over those samples: |R(v_base + w x p + dp/dt)|, provided twist/joints (DERIVED)", ref_foot_speed_p95_ms="95th percentile of the same",
  moving_contact_pct="% of those samples with reference foot speed > 0.1 m/s", est_foot_speed_mean_ms="mean foot speed implied by the arm's own estimated base velocity, |v_est + R_est (w x p + dp/dt)|", est_foot_speed_p95_ms="95th percentile",
  speed_ratio_est_over_true="mean |v_est| / mean |v_GT| over the logged span", base_speed_err_rms_ms="rms of | v_est_body - v_GT_body | (m/s)")
pd.DataFrame([dict(column=c, definition=DEF.get(c, "run configuration field (see evaluation.md section 4)")) for c in m.reset_index().columns]).to_csv(DEL / "metrics_definitions.csv", index=False)

def upd_moving(r, arm):
    u = r["tr"][r["tr"].kind.isin(["touchdown_contact", "periodic_contact"])].timestamp_s.values; ix = np.clip(np.searchsorted(t, u), 0, len(t) - 1); used = (r["flag"][ix] != 0) if arm == "off" else r["cls"][ix]
    return 100 * ((C["speed"][ix] > A.MOVING) & used).sum() / used.sum()
UPD = {"off": upd_moving(ro, "off"), "on": upd_moving(rg, "on")}
g = lambda r, c, f="{:.2f}": f.format(m.loc[r, c]); P_, Q_, R_ = A.PAIRS["P"], A.PAIRS["Q"], A.PAIRS["R"]; tdm = A.touchdowns(rg); acc = tdm[tdm.accepted]
fc = pd.read_csv(DEL / "failure_cases.csv"); cp = cs[cs.configuration == "P"]; ev_lvl = cp[cp.gate == "update-event level"].iloc[0]
def row(r): x = m.loc[r]; return f"| {r} | {x.configuration} | {x.gate} | {x.imu_stream} | {'-' if np.isnan(x.force_on_N) else '%d/%d' % (x.force_on_N, x.force_off_N)} | {'yes' if x.native_bias_startup else 'no'} | {'yes' if x.full_contact_init else 'no'} | " + (f"{x.ate_se3_rmse_m:.2f} | {x.ate_se3_final_m:.2f} | {x.rpe_1s_trans_rmse_m:.3f} | {x.rpe_5s_trans_rmse_m:.3f} | {x.rpe_5s_rot_rmse_deg:.2f} | {x.path_ratio:.3f} | {x.update_rate_hz:.1f} | {('n/r' if np.isnan(x.node_cpu_s) else format(x.node_cpu_s, '.1f'))} |" if x.status == "ok" else f"no trajectory (0 rows) | - | - | - | - | - | - | {x.node_cpu_s:.1f} |")
tab = "\n".join(row(r) for r in ["E_state_zb_ds", "F_gate95_zb_ds", "D_state_noinit_ds", "C_gate_noinit_ds", "H_state_noinit_rec", "G_gate_noinit_rec", "A_state_ds", "B_gate95_ds", "C2_gate_noinit_ds_repeat", "D2_state_noinit_ds_repeat", "I_gate_defaults_nativeinit"])
rat = {c_: m.loc[A.PAIRS[c_][1], "ate_se3_rmse_m"] / m.loc[A.PAIRS[c_][0], "ate_se3_rmse_m"] for c_ in "PQR"}
cpu = {"P": (g(P_[0], "node_cpu_s", "{:.1f}"), g(P_[1], "node_cpu_s", "{:.1f}")), "Q": (g("D2_state_noinit_ds_repeat", "node_cpu_s", "{:.1f}"), g("C2_gate_noinit_ds_repeat", "node_cpu_s", "{:.1f}")), "R": (g(R_[0], "node_cpu_s", "{:.1f}"), g(R_[1], "node_cpu_s", "{:.1f}"))}
catrow = "\n".join(f"| {r.robot_flag} | {r.gate} | {r.share_of_flag_contact_pct:.1f} | {r.ref_foot_speed_mean_ms:.3f} | {r.ref_foot_speed_p95_ms:.3f} | {r.moving_pct:.1f} | {r.measured_force_mean_N:.0f} |" for r in cp[cp.gate.isin(["gate accepts", "gate rejects"]) & cp.robot_flag.isin(["closed", "slipping"])].itertuples())
md = f"""# SG-ODOM on TartanGround ANYmal (Downtown / P2000): evaluation

## 1. Objective
SG-ODOM (arXiv 2611.20710, github.com/ori-drs/SG-ODOM) is an event-driven proprioceptive state estimator for legged robots. Its claim: contact updates taken while the support is unstable are unreliable, and a **stability gate** that accepts a foot as in contact only when its ground-reaction force (reconstructed from joint torques with J^T and RNEA) is above a threshold and steady (|dF| <= 40 N for 20 samples = 50 ms) improves the estimate over trusting the robot's own contact flag.
Observable success condition tested here: on one TartanGround ANYmal trajectory, with everything else identical, the gate ON gives a lower ATE and RPE than the gate OFF (`anymal_contact_classifier` = `stability_gate` vs `state`), and it does so by removing contact measurements taken while the foot is moving, at a small cost in updates, latency and runtime. The experiments were run before this write-up (`runs/sg_odom/NOTES.md`); this module builds the analysis, figures, videos and report from their outputs.

## 2. Protocol
- **Data**: TartanGround `Data_anymal/Downtown/P2000` (ANYmal quadruped, simulator), ROS 1 bag, 129.4 s, `AnymalState` at 400 Hz (pose, twist, 12 joint position / velocity / effort, 4 contacts with `state` 0 open / 1 closed / 2 slipping, wrench, foot position), `/tf_static` link tree (81 frames). The bag has **no IMU topic**: the 100 Hz IMU comes from `imu.zip` (synthetic, noise- and bias-free, frame converted FRD to FLU, stamps +16.92 s), or is reconstructed from the 400 Hz state (configuration R). No URDF in the download.
- **Method**: SG-ODOM, unmodified repository, built with ROS 2 humble (GTSAM 4.3.2 develop, pinocchio 4.1.0), invariant EKF only, replayed in real time through a custom rclpy publisher. Gate ON and OFF differ only in `anymal_contact_classifier`. Event logic (touchdown-triggered update + 0.1 s timeout) is identical in both arms.
- **Alignment and metrics** (`sg_analysis.py`; definitions in `metrics_definitions.csv`): ATE = RMSE of position after an SE(3) Umeyama alignment on the 10 Hz GT (scale fixed to 1); RPE over 1 s and 5 s = body-frame relative translation error (RMSE) and geodesic relative rotation error; path ratio; update rate; contact acceptance delay = time from the robot's touchdown flag to the gate's acceptance; node CPU time. Contact reliability = reference foot speed over the samples an arm treats as contact.
- **Reference foot velocity** (DERIVED): `R (v_base + w x p + dp/dt)` with the provided base twist, provided joint angles and the FK foot position `p`; in a true stance it is ~0. The same expression with the arm's own estimated base velocity gives the *estimated* foot velocity.
- The gate decisions were re-implemented in python (`sg_analysis.gate_internals`) to expose the stability measure and dwell counter; it reproduces the recorded C++ classifier output on 100 % of the 400 Hz samples of runs F, C and G (checked in `sg_analysis.py main`).

## 3. Ground truth and input provenance
| Quantity | Status | Note |
|---|---|---|
| Base trajectory 6-DoF (`metadata/pose_lcam_front.txt`, 10 Hz) | **PROVIDED** (simulator pose) | equals the bag `AnymalState.pose` to 4 mm / 0.05 deg. **The node also reads this orientation in both arms** (RNEA gravity term in the gated path, body-frame foot point in the ungated path), so absolute accuracy is optimistic; the ON/OFF comparison is internally consistent. Translation of the pose is never integrated. |
| Base twist (400 Hz) | **PROVIDED** (simulator) | used only for the reference foot velocity and velocity comparison |
| Contact `state` (0/1/2), contact wrench, contact foot position | **PROVIDED** simulator measurements | **There is no annotated ground-truth contact label.** "True contact" in this report means: the robot's reported flag AND a foot whose provided-kinematics speed is small (< 0.1 m/s); no independent contact truth exists. The `slipping` flag is not diagnostic here: the reference foot speed is {cp[(cp.robot_flag == 'slipping') & (cp.gate == 'gate accepts')].ref_foot_speed_mean_ms.iloc[0]:.3f} m/s in accepted slipping-flag samples against {cp[(cp.robot_flag == 'closed') & (cp.gate == 'gate accepts')].ref_foot_speed_mean_ms.iloc[0]:.3f} m/s in closed-flag ones. |
| Joint position / velocity / effort | **PROVIDED** (400 Hz) | |
| Foot positions | **PROVIDED** in the state message (odom frame); the schematic FK matches them to {err.mean():.1f} mm (Fig. 8) | |
| Robot link geometry | **DERIVED**: `/tf_static` offsets (HAA, HFE, KFE, foot, body faces) + joint angles | **No URDF and no mesh**: the robot in the videos is a schematic (box body, three tubes per leg) from those transforms. The body extents (width, height) are chosen, not measured. |
| Foot velocity (reference) | **DERIVED** | see section 2 |
| IMU | **PROVIDED but synthetic** | no noise/bias, smoother than the gait: the benefit of gating may differ on real data |
| SG-ODOM trajectory, velocity, GRF estimate, gate decision | **ESTIMATED** | never used as ground truth |
| Annotated contact labels, URDF/mesh, real IMU, a second trajectory, a variance over seeds | **UNAVAILABLE** | |

## 4. Configurations, setup problems and workarounds
Three comparable configurations (each with gate ON and OFF) plus the runs that document setup problems. All use the unmodified repository code; only parameters differ.

1. **The default configuration writes no trajectory** (run I): with the repo defaults (gate ON, force on/off 110/100 N, native startup) the node runs the full 129.7 s, executes {int(m.loc['I_gate_defaults_nativeinit', 'contact_events'])} contact updates and logs **0 trajectory rows**. Root cause (measured): the estimator starts logging only after a contact packet with all four feet. The simulated robot stands with 97-100 N on RF and LH (total ~492 N), below the 110 N 'on' threshold, and in a trot all four feet are never simultaneously gated in ({m.loc['I_gate_defaults_nativeinit', 'frac_samples_all4_in_contact'] * 100:.1f} % of samples with 110 N, {m.loc[P_[1], 'frac_samples_all4_in_contact'] * 100:.1f} % with 95 N, {m.loc[P_[0], 'frac_samples_all4_in_contact'] * 100:.1f} % for the robot flag). Not a bug: a threshold tuned for the real ANYmal D loads.
2. **The native startup bias estimate wrecks both arms** (runs A, B): with `bias_recalc_at_start: true` the 'stationary' test needs |gyro| < 0.01 rad/s but the standing simulated robot has ~0.03 rad/s, so the fallback averages 101 moving samples into a gyro bias of [0.003, -0.014, 0.022] rad/s. The dataset IMU has no bias, so this is pure error: ATE {g('A_state_ds', 'ate_se3_rmse_m')} m (OFF) and {g('B_gate95_ds', 'ate_se3_rmse_m')} m (ON), RPE 5 s rotation {g('A_state_ds', 'rpe_5s_rot_rmse_deg')} deg. Workaround: `bias_recalc_at_start:=false`, manual bias 0.
3. **IMU extrinsic**: the repo config assumes the real ANYmal IMU mount; the dataset IMU is derived from the base pose (FRD at the base origin), so `params_anymal_tg.yaml` is the repo yaml with only `body_p_imu` changed to identity (stream converted to FLU).
4. Other setup issues solved (details in `runs/sg_odom/NOTES.md` section 4): ROS 1 bag read with pure-python `rosbags`; GTSAM develop built locally (the repo needs `ExtendedPose3.h`); pinocchio extracted into a local prefix; the node needs SIGINT to flush its CSVs.

**Configurations**: **P** = `bias_recalc_at_start:=false`, gate thresholds 95/85 N (the only gating parameter changed; chosen a priori from the 97 N standing load, not tuned on the result); **Q** = authors' thresholds 110/100 N with `disable_full_contact_initialization:=true` for both arms; **R** = Q with the IMU reconstructed from the 400 Hz state; **N** = native bias startup (runs A, B); **D** = repo defaults (run I). C2/D2 are repeats of C/D: identical to the digit (deterministic).

| run | cfg | gate | IMU | on/off N | native bias | full-contact init | ATE SE(3) (m) | final error (m) | RPE 1 s (m) | RPE 5 s (m) | RPE 5 s rot (deg) | path ratio | update rate (Hz) | node CPU (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
{tab}

## 5. Results
**Gate ON vs OFF** (SE(3) alignment, one trajectory of {g(P_[0], 'gt_path_m', '{:.1f}')} m):
- ATE: P {g(P_[0], 'ate_se3_rmse_m')} to {g(P_[1], 'ate_se3_rmse_m')} m (x{rat['P']:.2f}), Q {g(Q_[0], 'ate_se3_rmse_m')} to {g(Q_[1], 'ate_se3_rmse_m')} m (x{rat['Q']:.2f}), R {g(R_[0], 'ate_se3_rmse_m')} to {g(R_[1], 'ate_se3_rmse_m')} m (x{rat['R']:.2f}). Final error P {g(P_[0], 'ate_se3_final_m')} to {g(P_[1], 'ate_se3_final_m')} m.
- RPE 1 s: P {g(P_[0], 'rpe_1s_trans_rmse_m', '{:.3f}')} to {g(P_[1], 'rpe_1s_trans_rmse_m', '{:.3f}')} m, Q {g(Q_[0], 'rpe_1s_trans_rmse_m', '{:.3f}')} to {g(Q_[1], 'rpe_1s_trans_rmse_m', '{:.3f}')}, R {g(R_[0], 'rpe_1s_trans_rmse_m', '{:.3f}')} to {g(R_[1], 'rpe_1s_trans_rmse_m', '{:.3f}')}. RPE 5 s: P {g(P_[0], 'rpe_5s_trans_rmse_m', '{:.3f}')} to {g(P_[1], 'rpe_5s_trans_rmse_m', '{:.3f}')} m, Q {g(Q_[0], 'rpe_5s_trans_rmse_m', '{:.3f}')} to {g(Q_[1], 'rpe_5s_trans_rmse_m', '{:.3f}')}, R {g(R_[0], 'rpe_5s_trans_rmse_m', '{:.3f}')} to {g(R_[1], 'rpe_5s_trans_rmse_m', '{:.3f}')}. Rotation RPE is not improved (P {g(P_[0], 'rpe_5s_rot_rmse_deg')} vs {g(P_[1], 'rpe_5s_rot_rmse_deg')} deg, R {g(R_[0], 'rpe_5s_rot_rmse_deg')} vs {g(R_[1], 'rpe_5s_rot_rmse_deg')} deg): expected, the node reads the simulator orientation in both arms.
- Mechanism visible in the data: the ungated arm under-estimates the speed (path ratio {g(P_[0], 'path_ratio', '{:.3f}')} P, {g(R_[0], 'path_ratio', '{:.3f}')} R; the gated arm {g(P_[1], 'path_ratio', '{:.3f}')} P, {g(R_[1], 'path_ratio', '{:.3f}')} R; Fig. 2c), the signature of pinning feet that are still moving (my inference; the intervention that would isolate it, an oracle that drops only the moving-foot measurements, was not run).
- **Contact reliability** (config P): {g(P_[0], 'moving_contact_pct')} % of the contact samples of the ungated arm have a reference foot speed above 0.1 m/s, {g(P_[1], 'moving_contact_pct')} % of the gated arm's (mean reference foot speed {g(P_[0], 'ref_foot_speed_mean_ms', '{:.3f}')} vs {g(P_[1], 'ref_foot_speed_mean_ms', '{:.3f}')} m/s, p95 {g(P_[0], 'ref_foot_speed_p95_ms', '{:.3f}')} vs {g(P_[1], 'ref_foot_speed_p95_ms', '{:.3f}')} m/s). At the update-event level {ev_lvl.share_of_flag_contact_pct:.0f} % of the foot measurements used by the ungated arm are ones the gate would reject, and {UPD['off']:.0f} % of the ungated arm's update-level foot measurements have a foot above 0.1 m/s, against {UPD['on']:.1f} % for the gated arm. Largest contact residual after an update (node metric): {g(P_[0], 'contact_residual_max_m', '{:.3f}')} m ungated vs {g(P_[1], 'contact_residual_max_m', '{:.3f}')} m gated (mean {g(P_[0], 'contact_residual_mean_m', '{:.4f}')} vs {g(P_[1], 'contact_residual_mean_m', '{:.4f}')} m). The arms' own estimated foot speed in contact (v_est + kinematics): mean {g(P_[0], 'est_foot_speed_mean_ms', '{:.3f}')} vs {g(P_[1], 'est_foot_speed_mean_ms', '{:.3f}')} m/s against the reference {g(P_[1], 'ref_foot_speed_mean_ms', '{:.3f}')} (Fig. 5c); both are above the reference, the gated one is closer.

| robot flag | gate (P) | share of all flag-contact samples (%) | ref. foot speed mean (m/s) | p95 (m/s) | samples > 0.1 m/s (%) | measured force mean (N) |
|---|---|---|---|---|---|---|
{catrow}

- **Gate behaviour** (config P, all 4 feet): {len(tdm)} measured touchdowns, {len(acc)} accepted ({100 * len(acc) / len(tdm):.1f} %); acceptance delay median {acc.delay_s.median() * 1e3:.1f} ms, p90 {acc.delay_s.quantile(.9) * 1e3:.1f} ms, max {acc.delay_s.max() * 1e3:.0f} ms (the 20-sample dwell is 50 ms plus force settling); {len(tdm) - len(acc)} touchdowns never pass, all with a flag stance of at most {tdm[~tdm.accepted].stance_s.max() * 1e3:.0f} ms. The gate rejects {g(P_[1], 'frac_flag_contact_samples_rejected_pct', '{:.0f}')} % of the robot-flag contact samples (P), {g(Q_[1], 'frac_flag_contact_samples_rejected_pct', '{:.0f}')} % (Q). It never adds contact where the flag says open (5 samples of 51 763).
- **Update frequency**: {g(P_[1], 'update_rate_hz', '{:.1f}')} Hz gated ({int(m.loc[P_[1], 'updates_touchdown'])} touchdown + {int(m.loc[P_[1], 'updates_timeout'])} timeout) vs {g(P_[0], 'update_rate_hz', '{:.1f}')} Hz ungated ({int(m.loc[P_[0], 'updates_touchdown'])} + {int(m.loc[P_[0], 'updates_timeout'])}): {100 * (1 - m.loc[P_[1], 'update_rate_hz'] / m.loc[P_[0], 'update_rate_hz']):.0f} % fewer corrections; contact measurements used {int(m.loc[P_[1], 'contact_measurements'])} vs {int(m.loc[P_[0], 'contact_measurements'])}.
- **Runtime**: node CPU per 129 s replay (about 10-15 % of one core, 400 Hz state + 100 Hz IMU, pinocchio GRF at every state message): P {cpu['P'][0]} OFF vs {cpu['P'][1]} ON, Q (repeat runs) {cpu['Q'][0]} vs {cpu['Q'][1]}, R {cpu['R'][0]} vs {cpu['R'][1]} s: the gate costs about +1.0 to +1.8 s (7-13 %), each a single measurement without repeats of the same configuration, so it is not separated from run-to-run noise. `replay_wall_s` is replay-bound (about 133 s), not a speed measure.
- **Startup excursion shared by both arms** (case 3): see section 7.

## 6. Hypotheses, refutation criteria and verdicts
| # | Hypothesis | Refuted if | Result | Verdict |
|---|---|---|---|---|
| H1 | The gate lowers ATE by at least a factor of two in matched pairs | any of P, Q, R has ATE_ON > 0.5 x ATE_OFF | ratios {rat['P']:.2f}, {rat['Q']:.2f}, {rat['R']:.2f} | supported on this trajectory (n = 1, deterministic: no spread; not a statistical statement) |
| H2 | The gain comes from rejecting contacts taken while the foot moves | the gated contact set does not have a clearly lower share of moving-foot samples | {g(P_[1], 'moving_contact_pct')} % vs {g(P_[0], 'moving_contact_pct')} % (> 0.1 m/s), update-level {UPD['off']:.0f} % vs {UPD['on']:.1f} % | supported at the measurement level; the causal link to the ATE is not isolated (no oracle arm) |
| H3 | The gate rejects few true contacts and adds little latency | touchdown acceptance < 90 % or median delay > 100 ms | {100 * len(acc) / len(tdm):.1f} %, {acc.delay_s.median() * 1e3:.0f} ms median; but it rejects {g(P_[1], 'frac_flag_contact_samples_rejected_pct', '{:.0f}')} % of flag-contact samples, and with 110 N it rejects every sample of the standing feet | not refuted for touchdowns; refuted for the authors' threshold on this robot at standstill (case 1) |
| H4 | The benefit does not depend on the threshold | ATE_ON/ATE_OFF > 0.5 for one threshold | P {rat['P']:.2f} (95/85 N), Q {rat['Q']:.2f} (110/100 N) | supported for these two values only; Q needs the full-contact-init workaround and has a larger RPE 1 s ({g(Q_[1], 'rpe_1s_trans_rmse_m', '{:.3f}')} vs {g(Q_[0], 'rpe_1s_trans_rmse_m', '{:.3f}')} m, a startup transient) |
| H5 | The gate does not increase runtime by more than 25 % | CPU ON > 1.25 x OFF | +7 % to +13 % | not refuted (single measurements) |
| H6 | The gate also helps when the initialisation is corrupted | ATE_ON >= 0.9 x ATE_OFF in the native-bias pair | {g('B_gate95_ds', 'ate_se3_rmse_m')} vs {g('A_state_ds', 'ate_se3_rmse_m')} m ({100 * (1 - m.loc['B_gate95_ds', 'ate_se3_rmse_m'] / m.loc['A_state_ds', 'ate_se3_rmse_m']):.0f} % lower) | refuted: the gate cannot repair a corrupted startup |
| H7 | Gating needs no robot-specific calibration | the default configuration produces a trajectory | default configuration logs no trajectory (run I) | refuted on this simulated robot: thresholds are robot-specific |

## 7. Failure cases (failure_cases.mp4, Fig. 9, `failure_cases.csv`)
1. **Gate rejects a true stance (authors' 110 N)**: standing at t = 16.75-20.9 s, RF and LH carry 97-100 N, reference foot speed < 0.01 m/s, flag closed, gate never accepts them (1660-1689 samples = 4.2 s). With 95/85 N (config P) they are accepted. Separately, in P the gate delays a stationary closed stance by up to {acc.delay_s.max() * 1e3:.0f} ms at touchdown (dwell + force settling), and {len(tdm) - len(acc)} short touchdowns are never accepted.
2. **Gate accepts a foot that is moving**: LF at t = 40.56 s, the gate holds the foot in contact for 80 ms while the reference foot speed reaches 1.46 m/s under roughly 250-420 N (robot flag: slipping); LF at t = 125.51 s a foot at up to 1.66 m/s is kept for a few samples at lift-off. The gate sees force level and steadiness (3-sample release), not foot motion. {g(P_[1], 'moving_contact_pct')} % of gated contact samples still have a foot above 0.1 m/s.
3. **Both arms drift: the stationary start**: until the first contact update (gated 20.94 s, ungated 21.34 s) the filter dead-reckons the IMU while the robot stands and trots in place without touchdown events (my inference for the missing updates: updates are triggered by touchdowns); the estimated displacement error reaches 0.78 m at 21 s, identical in both arms; a constant start offset of about 0.64 m (gated) / 0.77 m (ungated) remains. The whole-run SE(3) alignment absorbs it, so ATE does not show it; RPE over 5 s does (worst window 0.65 m gated, {fc[fc.case == 'both_arms_drift'].detail.iloc[0].split('ungated ')[1].split(' ')[0]} m ungated). A slow along-track drift remains in the ungated arm (Fig. 2c).
4. **Start-up configuration**: the all-feet condition and the native bias estimate (section 4, runs I, A, B).

## 8. Assumptions and limitations
- **One trajectory, deterministic runs** (C/D repeated bit-identically): no confidence interval; the ratios in H1 are not statistics.
- **Only the invariant EKF** was run; the fixed-lag smoother variant of SG-ODOM was not.
- Both arms read the simulator orientation; absolute accuracy is optimistic and the gain on a robot whose orientation comes from an onboard estimator may differ. The synthetic IMU has no noise, bias or impact vibration.
- Contact flags and wrenches are simulator outputs. Impact spikes of 1-1.8 kN at touchdown exist in the simulated wrench, a plausible stand-in for real transients (my inference). The simulator's `slipping` flag labels more than half of the stance of the front legs without physical sliding, so it cannot serve as a slip label.
- The reference foot velocity uses a finite difference of the FK foot position (400 Hz) and the provided twist: noise of a few cm/s in stance (median {g(P_[1], 'ref_foot_speed_mean_ms', '{:.3f}')} m/s). The threshold 0.1 m/s for 'moving' is a convention, not a measured quantity.
- Threshold 95/85 N (P) is a robot-specific parameter changed from the authors' value, set a priori from the standing load; Q uses the authors' value.
- SE(3) alignment uses the whole run (including the future), so the 'error to date' curves in the videos are retrospective.
- Node CPU values are single measurements; Q's CPU comes from the repeat runs.
- The robot in the videos is a schematic from /tf_static link offsets and joint angles, not a mesh; its body extents are chosen.
- Fig. 8c: the FK foot positions agree with the provided foot positions to {err.mean():.1f} mm mean (ANYmal D geometry), which supports, but does not prove, the schematic.
- `results.rrd` was **not produced**: the Rerun SDK is not installed and was not downloaded.

## 9. Deliverables and reproduction
`demo.mp4` (gate in action), `gt_comparison.mp4` (estimate vs GT, foot velocity), `ablation.mp4` (ON vs OFF, three configurations), `failure_cases.mp4`; `metrics.csv` (+ `metrics_definitions.csv`), `per_frame.csv`, `contact_stats.csv`, `touchdowns_gated.csv`, `touchdowns_rejected.csv`, `failure_cases.csv`; `figures/fig1..fig9` (pdf + png): trajectories, drift, contact timeline, gating signals, foot velocity reliability, metrics, gate behaviour, schematic check, failure cases.
```
cd tartanground/07_sg_odom
python3 -I sg_analysis.py            # metrics.csv, per_frame.csv, contact_stats.csv, failure_cases.csv (14 s)
python3 -I sg_report.py              # figures + metrics_definitions.csv + this file
python3 -I sg_videos.py demo --workers=8   # also gt_comparison, ablation, failure_cases (CPU, Open3D EGL, minutes each)
# the runs themselves: runs/sg_odom/run_one.sh <tag> <state|stability_gate> <dataset|reconstructed> 1   (parameters in runs/sg_odom/NOTES.md section 4)
```
Video layout: 1920x1080, H.264 yuv420p, 10 fps; replay speed 1.5x (demo, gt_comparison), 2x then result cards (ablation), 0.1x to 1x in the failure cases (stated on each segment).
"""
(DEL / "evaluation.md").write_text(md); print("evaluation.md written", len(md))
