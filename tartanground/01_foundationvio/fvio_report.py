"""FoundationVIO figures, per-batch table and evaluation.md.   python3 fvio_report.py   (after fvio_analysis.py)"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "common")); sys.path.insert(0, str(Path(__file__).resolve().parent))
import tg_data as T, tg_geom as G
RUNS = ROOT / "runs/foundationvio/ablation"; DEL = Path(__file__).resolve().parent / "deliverables"; FIG = DEL / "figures"; FIG.mkdir(exist_ok=True)
met = pd.read_csv(DEL / "metrics.csv"); pf = pd.read_csv(DEL / "per_frame.csv"); seq = T.TartanGroundSeq(); Twb = G.T_world_body(seq.pose7()); P_w = Twb[:, :3, 3]; imu = seq.imu()
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "legend.frameon": False})
COL = {"slam": "#1b7837", "odom": "#7fbf7b", "noimu_slam": "#b2182b", "noimu_odom": "#ef8a62", "consumer_odom": "#2166ac"}; LAB = dict(zip(met.run, met.description))
def save(fig, n): fig.savefig(FIG / f"{n}.pdf", bbox_inches="tight"); fig.savefig(FIG / f"{n}.png", bbox_inches="tight"); plt.close(fig)

def batch_table(run):
    b = pd.read_csv(RUNS / run / "scale_over_time.csv"); g = pd.read_csv(RUNS / run / "graph_events.csv"); out = []
    for r in b.itertuples():
        f0, f1 = 2 * int(r.first_img), 2 * int(r.last_img); gt = float(np.linalg.norm(P_w[f1] - P_w[f0])); a = imu["acc_nograv_body"][10 * f0 // 10 * 1: 10 * f1]; w = imu["gyro"][10 * f0: 10 * f1]
        out.append(dict(run=run, batch=r.batch, t_start=r.t_start, t_end=r.t_end, fused_m=r.fused_rel_trans_m, gt_m=gt, scale_ratio=r.fused_rel_trans_m / max(gt, 1e-6), b2m_scale=r.final_b2m_scale, speed_gt=gt / (r.t_end - r.t_start),
                        acc_std=float(np.linalg.norm(a, axis=1).std()), gyro_mean=float(np.abs(w[:, 2]).mean()), gt_straightness=float(gt / max(np.linalg.norm(np.diff(P_w[f0:f1 + 1], axis=0), axis=1).sum(), 1e-6))))
    return pd.DataFrame(out)
bt = pd.concat([batch_table(r) for r in met.run]); bt.to_csv(DEL / "per_batch.csv", index=False)

# F1 trajectories (SE(3)-aligned, top-down)
fig, ax = plt.subplots(1, len(met), figsize=(7.2, 1.9), sharex=True, sharey=True)
import fvio_analysis as A
for a, run in zip(np.atleast_1d(ax), met.run):
    r = A.load_run(run); m, al = A.metrics_for(r); a.plot(P_w[r["k"], 0], P_w[r["k"], 1], "k", lw=1.6); a.plot(al["pa"][:, 0], al["pa"][:, 1], color=COL[run], lw=1.2); a.set_aspect("equal"); a.set_title(f"{run}\nATE {m['ate_se3_rmse']:.1f} m, scale {m['scale_sim3']:.2f}", fontsize=6.5)
fig.suptitle("SE(3)-aligned trajectories (black = ground truth)", y=1.05, fontsize=8); save(fig, "fig1_trajectories")
# F2 errors over time
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4))
for run in met.run: d = pf[pf.run == run]; ax[0].plot(d.t, d.pos_err, color=COL[run], lw=1, label=run); ax[1].plot(d.t, d.rot_err, color=COL[run], lw=1)
ax[0].set_ylabel("position error, SE(3) fit (m)"); ax[1].set_ylabel("orientation error (deg)"); [a.set_xlabel("t (s)") for a in ax]; ax[0].legend(fontsize=6); save(fig, "fig2_errors_over_time")
# F3 scale over time (metric scale error per batch)
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4))
for run in met.run: d = bt[bt.run == run]; ax[0].plot(0.5 * (d.t_start + d.t_end), d.scale_ratio, "o-", ms=2.5, lw=1, color=COL[run], label=run)
ax[0].axhline(1, color="k", lw=.6, ls="--"); ax[0].set_ylim(0, 3); ax[0].set_xlabel("t (s)"); ax[0].set_ylabel("estimated / true step length per batch (1 = metric)"); ax[0].legend(fontsize=6)
d = bt[bt.run == "slam"]; ax[1].plot(0.5 * (d.t_start + d.t_end), d.speed_gt, color="k", lw=1.2, label="true speed (m/s)"); ax[1].plot(0.5 * (d.t_start + d.t_end), d.acc_std, color="#d95f02", lw=1.2, label="IMU |a| std (m/s^2)"); ax[1].set_xlabel("t (s)"); ax[1].legend(fontsize=6); save(fig, "fig3_scale_and_excitation")
# F4 ablation bars
fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.2)); keys = [("ate_se3_rmse", "ATE, SE(3) (m)"), ("scale_error_pct", "scale error (%)"), ("path_ratio", "path length ratio"), ("recon_median_m", "reconstruction median error (m)")]
for a, (k, lab) in zip(ax, keys): a.bar(range(len(met)), met[k], color=[COL[r] for r in met.run]); a.set_xticks(range(len(met))); a.set_xticklabels(met.run, rotation=60, ha="right", fontsize=6); a.set_title(lab, fontsize=7)
ax[2].axhline(1, color="k", lw=.6, ls="--"); fig.suptitle("Ablation: what the inertial contribution buys (SE(3) alignment)", y=1.04, fontsize=8); save(fig, "fig4_ablation")
# F5 excitation vs scale error
d = bt[bt.run == "slam"].copy(); d["abs_scale_err"] = np.abs(d.scale_ratio - 1); fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.3)); rho = {}
for a, (c, lab) in zip(ax, (("acc_std", "IMU |a| std in batch"), ("speed_gt", "true speed (m/s)"), ("gyro_mean", "mean |yaw rate| (rad/s)"))):
    a.scatter(d[c], d.abs_scale_err, s=10, color=COL["slam"]); r, p = spearmanr(d[c], d.abs_scale_err); rho[c] = (r, p); a.set_title(f"rho = {r:+.2f} (p = {p:.2f})", fontsize=7); a.set_xlabel(lab); a.set_ylabel("|scale ratio - 1|")
save(fig, "fig5_excitation_vs_scale_error")
# F6 before / after fusion (6 batches)
import glob
rows = []
try:
    import tg_gt; from scipy.spatial import cKDTree; ref = tg_gt.reference(12.0, "world"); tree = cKDTree(ref); import fvio_analysis as A2; r = A2.load_run("slam"); m, al = A2.metrics_for(r)
    for f in sorted(glob.glob(str(RUNS / "slam/before_after/batch_*.npz"))):
        z = np.load(f); after = z["after_world_m"] @ al["R"].T + al["t"]; da = tree.query(after[::20])[0]; Tl = z["T_local_bodies_model_units"]; pl = Tl[:, :3, 3]; fr = 2 * np.arange(len(pl)) + 0; k0 = int(z["t_ns"][0] / 1e9 * 10); pg = P_w[np.clip(k0 + 2 * np.arange(len(pl)), 0, seq.n - 1)]
        s_, R_, t_ = __import__("tg_metrics").umeyama(pl, pg); before = z["raw_model_units"] @ R_.T + t_; db = tree.query(before[::20])[0]; rows.append(dict(batch=Path(f).stem, scale_model_per_m=float(z["scale_model_units_per_m"]), before_median=float(np.median(db)), after_median=float(np.median(da)), before_p10=float((db < .1).mean()), after_p10=float((da < .1).mean())))
except Exception as e: print("before/after skipped:", e)
ba = pd.DataFrame(rows); ba.to_csv(DEL / "before_after_fusion.csv", index=False)
if len(ba):
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.3)); x = np.arange(len(ba)); ax[0].bar(x - .2, ba.before_median, .4, color="#b2182b", label="before fusion (model units, rigid fit)"); ax[0].bar(x + .2, ba.after_median, .4, color="#1b7837", label="after inertial fusion"); ax[0].set_xticks(x); ax[0].set_xticklabels(ba.batch.str.replace("batch_", ""), fontsize=6); ax[0].set_ylabel("median distance to reference (m)"); ax[0].legend(fontsize=6)
    ax[1].bar(x - .2, 100 * ba.before_p10, .4, color="#b2182b"); ax[1].bar(x + .2, 100 * ba.after_p10, .4, color="#1b7837"); ax[1].set_ylabel("points within 10 cm of reference (%)"); ax[1].set_xticks(x); ax[1].set_xticklabels(ba.batch.str.replace("batch_", ""), fontsize=6); save(fig, "fig6_before_after_fusion")

s = met.set_index("run"); f = lambda r, k, p=2: f"{s.loc[r, k]:.{p}f}" if r in s.index else "n/a"
md = f"""# FoundationVIO on TartanGround P0000: evaluation

## 1. Objective
FoundationVIO (arXiv 2610.14951, github.com/ori-drs/FoundationVIO) fuses IMU preintegration with geometric-foundation-model (Depth-Anything-3, VGGT-Omega) predictions in a factor graph to recover **metric scale** for monocular dense reconstruction. This experiment tests that claim on one TartanGround trajectory and isolates the inertial contribution by ablation.

## 2. Protocol
- Data: P0000 (omnidirectional wheeled robot, environment HQWesternSaloon), left RGB at 5 Hz (295 images, every 2nd frame), IMU at 100 Hz (5880 samples), intrinsics fx = fy = 320, camera-IMU extrinsic `R_CB` (measured, `00_data_audit`). The repo's own loader accepted the exported files unchanged.
- Model: DA3-LARGE-1.1 (1.64 GB; smaller than the repo default NESTED-GIANT to fit 16 GB); VGGT-Omega; SALAD loop closure.
- Runs: full (IMU + loop closure), full odometry-only, no IMU (loop closure), no IMU (odometry-only), consumer-grade corrupted IMU (odometry; `common/tg_imu_noise.py` preset `consumer`). Each run ~1.5-2 min under the shared GPU lock.
- **Alignment: SE(3) on positions (scale fixed to 1).** Sim(3) is used only to read the scale factor (reported as scale error), never to compute ATE, because it would hide the scale error the method is meant to remove.
- Metrics: ATE (SE(3) RMSE), orientation error after the same alignment, RPE over 1 s and 2 s, scale error `|s - 1|` from the Sim(3) fit, path length ratio, reconstruction error (distance of the aligned per-frame clouds to the reference), runtime and GPU memory (repo wrapper).

## 3. Ground truth: provenance
| Quantity | Status |
|---|---|
| 6-DoF body pose per frame (`pose_lcam_front.txt`, NED) | **provided**; IMU frame = body (measured, `00_data_audit`) |
| Reference geometry | **provided**: official global RGB cloud of HQWesternSaloon, restricted to points within 12 m of the path (the observable region: a **derived subset**); same world as the poses |
| IMU | **provided but synthetic**: derived from GT (noise-free gyro, spiky accelerometer, roll/pitch identically 0): optimistic on gyro, unrealistic on accelerometer |
| Predictions (poses, clouds, scales) | **estimated**; never used as ground truth |
| Factor-graph animation | **schematic** drawn from the logged factor counts and loop-closure events of the run, not the GTSAM graph itself |

## 4. Results (SE(3) alignment)
| run | ATE SE(3) (m) | orientation err mean (deg) | RPE 1 s (m) | scale (Sim(3) fit) | path ratio | reconstruction median (m) |
|---|---|---|---|---|---|---|
""" + "\n".join(f"| {r.run} | {r.ate_se3_rmse:.2f} | {r.rot_err_mean:.1f} | {r.rpe_trans_rmse_1s:.2f} | {r.scale_sim3:.2f} | {r.path_ratio:.2f} | {r.recon_median_m:.2f} |" for r in met.itertuples()) + f"""

Path length of the ground truth: {met.path_gt.iloc[0]:.1f} m over {met.duration_s.iloc[0]:.1f} s.

## 5. Reading
- **Hypothesis H1** (scale within 5 % and ATE < 2 % of path) is **refuted**: with the IMU the scale error is {f('slam', 'scale_error_pct', 0)} % and ATE {f('slam', 'ate_se3_rmse')} m ({100 * float(s.loc['slam', 'ate_se3_rmse']) / float(s.loc['slam', 'path_gt']):.1f} % of the path); path ratio {f('slam', 'path_ratio')}.
- **The inertial contribution is real**: removing the IMU raises the scale factor from {f('slam', 'scale_sim3')} to {f('noimu_slam', 'scale_sim3')} and the SE(3) ATE from {f('slam', 'ate_se3_rmse')} m to {f('noimu_slam', 'ate_se3_rmse')} m; the path ratio falls from {f('slam', 'path_ratio')} to {f('noimu_slam', 'path_ratio')}; orientation error is about the same ({f('slam', 'rot_err_mean', 1)} vs {f('noimu_slam', 'rot_err_mean', 1)} deg), as expected since scale, not rotation, is what the IMU fixes.
- **Hypothesis H2** (accuracy degrades monotonically with IMU grade none < tactical < industrial < consumer) is **refuted at the tested level**: the consumer-grade corrupted IMU (a different `imu.csv`, verified by checksum; gyro 1e-3 rad/s/sqrt(Hz), accel 1e-2 m/s^2/sqrt(Hz) white noise + bias random walk) gives SE(3) ATE {f('consumer_odom', 'ate_se3_rmse', 3)} m against {f('odom', 'ate_se3_rmse', 3)} m with the clean IMU (scale {f('consumer_odom', 'scale_sim3')} vs {f('odom', 'scale_sim3')}), i.e. no measurable effect, while removing the IMU entirely changes the scale from {f('odom', 'scale_sim3')} to {f('noimu_odom', 'scale_sim3')}. So the IMU matters through its presence, and this ablation is **uninformative about IMU quality**: the injected noise (accelerometer 0.1 m/s^2 white noise) is far below the dataset's own accelerometer spikes (99th percentile 36 m/s^2, `00_data_audit`), which already dominate the error budget. A coarser noise preset, or a de-spiked accelerometer, would be needed to find where FoundationVIO breaks (untested).
- Loop closure helps ({f('odom', 'ate_se3_rmse')} m to {f('slam', 'ate_se3_rmse')} m) but does not cure the scale error.
- Scale is under-estimated early: the per-batch step-length ratio is below 1 in the first batches (Fig. 3). Spearman correlation of the absolute scale error with motion excitation in the batch (Fig. 5): IMU |a| std rho = {rho['acc_std'][0]:+.2f} (p = {rho['acc_std'][1]:.2f}), true speed rho = {rho['speed_gt'][0]:+.2f}, yaw rate rho = {rho['gyro_mean'][0]:+.2f}: {'a significant' if min(v[1] for v in rho.values()) < 0.05 else 'no significant'} relation on {len(d)} batches (indicative only).
- Reconstruction before vs after inertial fusion (Fig. 6, `before_after_fusion.csv`): {('median distance to the reference falls from ' + format(ba.before_median.median(), '.2f') + ' m to ' + format(ba.after_median.median(), '.2f') + ' m (median over ' + str(len(ba)) + ' batches)') if len(ba) else 'not computed'}.

## 6. Assumptions and limitations
- One trajectory, one run per configuration (no seeds): differences of tens of centimetres between configurations are indicative; the factor-of-two scale difference with and without IMU is not.
- The IMU is synthetic: results for the consumer-grade variant depend on the injected noise model, which is an assumption (`tg_imu_noise.PRESETS`).
- A smaller DA3 variant than the paper's default was used (memory); quality may be below the published setting.
- The repo drops the last partial batch (6 of 295 images get no pose).
- The orientation error uses the same SE(3) alignment as the positions (a global rotation fit), so it contains the yaw-alignment uncertainty of a 58 s sequence.
- `results.rrd` (Rerun) was not produced: the SDK is not installed here and was not downloaded.
"""
(DEL / "evaluation.md").write_text(md); print("report written"); print(bt.groupby("run").scale_ratio.agg(["median", "min", "max"]).round(2).to_string()); print(ba.round(3).to_string() if len(ba) else "no before/after")
