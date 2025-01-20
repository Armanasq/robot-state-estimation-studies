"""SG-ODOM on TartanGround ANYmal (Downtown / P2000): analysis of the finished runs.   python3 sg_analysis.py -> deliverables/{metrics.csv, per_frame.csv, contact_stats.csv, touchdowns_gated.csv, failure_cases.csv}
Also the shared loader for sg_report.py and sg_videos.py (import sg_analysis as A).  Reads runs/sg_odom/{out,viz/common} only (never writes there).

Ground truth provenance (details in deliverables/evaluation.md)
  PROVIDED   trajectory GT = simulator pose (metadata/pose_lcam_front.txt = bag AnymalState.pose to 4 mm / 0.05 deg), 10 Hz;
             contact flag (0 open / 1 closed / 2 slipping), contact wrench and foot position (AnymalState.contacts), joint q/qd/effort, base twist (400 Hz, simulator)
  DERIVED    foot kinematics (FK from the /tf_static offsets + joint q), 'reference' foot velocity = base twist + w x p + dp/dt (provided twist, provided joints)
  ESTIMATED  SG-ODOM trajectory / velocity (invariant EKF), the gate's GRF estimate (J^T tau + RNEA) and its accept/reject decision
  UNAVAILABLE annotated ground-truth contact labels, URDF/mesh, real IMU, a second trajectory, a robot-independent contact truth
Definition of "true contact" used in this module: the robot's own reported flag (state != 0) together with a foot whose provided kinematic speed is small; there is no annotated label."""
import sys, json, functools
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial.transform import Rotation as R, Slerp
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; RUNS = ROOT / "runs/sg_odom"; OUT = RUNS / "out"; CM = RUNS / "viz/common"; DEL = HERE / "deliverables"; DEL.mkdir(exist_ok=True)
sys.path.insert(0, str(RUNS)); import evaluate as ev                      # read-only reuse of the original GT loader / Umeyama / RPE (pure functions)
FEET = ["LF", "RF", "LH", "RH"]; FK = ["fl", "fr", "hl", "hr"]; MOVING = 0.10     # m/s: a foot faster than this is 'moving' (not a plausible pinned stance foot)
T0_GT = ev.GT_T0
# run id -> (configuration, gate, classifier, imu, force on/off [N], native bias startup, full-contact init, role); from runs/sg_odom/NOTES.md sections 4-5
CFG = {
    "E_state_zb_ds":            ("P", "OFF", "state",        "dataset",       None,       False, True,  "P pair"),
    "F_gate95_zb_ds":           ("P", "ON",  "stability_gate", "dataset",     (95, 85),   False, True,  "P pair"),
    "D_state_noinit_ds":        ("Q", "OFF", "state",        "dataset",       None,       False, False, "Q pair (authors' thresholds)"),
    "C_gate_noinit_ds":         ("Q", "ON",  "stability_gate", "dataset",     (110, 100), False, False, "Q pair (authors' thresholds)"),
    "H_state_noinit_rec":       ("R", "OFF", "state",        "reconstructed", None,       False, False, "R pair (IMU from 400 Hz state)"),
    "G_gate_noinit_rec":        ("R", "ON",  "stability_gate", "reconstructed", (110, 100), False, False, "R pair (IMU from 400 Hz state)"),
    "A_state_ds":               ("N", "OFF", "state",        "dataset",       None,       True,  True,  "native bias startup (setup problem)"),
    "B_gate95_ds":              ("N", "ON",  "stability_gate", "dataset",     (95, 85),   True,  True,  "native bias startup (setup problem)"),
    "C2_gate_noinit_ds_repeat": ("Q", "ON",  "stability_gate", "dataset",     (110, 100), False, False, "repeat of C (determinism)"),
    "D2_state_noinit_ds_repeat": ("Q", "OFF", "state",       "dataset",       None,       False, False, "repeat of D (determinism)"),
    "I_gate_defaults_nativeinit": ("D", "ON", "stability_gate", "dataset",    (110, 100), True,  True,  "repo defaults (setup problem: no trajectory)"),
}
PAIRS = {"P": ("E_state_zb_ds", "F_gate95_zb_ds"), "Q": ("D_state_noinit_ds", "C_gate_noinit_ds"), "R": ("H_state_noinit_rec", "G_gate_noinit_rec"), "N": ("A_state_ds", "B_gate95_ds")}
MAIN = {"off": "E_state_zb_ds", "on": "F_gate95_zb_ds"}                       # the configuration shown in the videos
PAIR_NAME = {"P": "P: native thresholds scaled to the standing load (95/85 N)", "Q": "Q: authors' thresholds (110/100 N), no full-contact init", "R": "R: as Q, IMU rebuilt from the 400 Hz state"}

# ------------------------------------------------------------------ loaders
@functools.lru_cache(None)
def common():
    b = dict(np.load(CM / "base_pose_bag.npz")); c = dict(np.load(CM / "bag_contacts.npz")); j = dict(np.load(CM / "joints.npz")); fr = json.load(open(CM / "robot_frames.json"))
    gt = pd.read_csv(CM / "gt_pose.csv"); Rb = R.from_quat(b["quat_xyzw"]); p = j["foot_pos_base_fk"]; w = b["v_ang_base"]
    vk_body = np.stack([b["v_lin_base"] + np.cross(w, p[:, k]) + j["foot_vel_base_fk_fd"][:, k] for k in range(4)], 1)       # foot velocity relative to the ground-fixed frame, in the base frame
    vref = np.stack([Rb.apply(vk_body[:, k]) for k in range(4)], 1)                                                          # reference foot velocity in the world frame (m/s)
    pw = np.stack([Rb.apply(p[:, k]) + b["pos"] for k in range(4)], 1)                                                       # FK foot position in the world (z-up odom of the bag)
    return dict(t=b["t"], pos=b["pos"], Rb=Rb, v_lin_base=b["v_lin_base"], w=w, q=j["q"], qd=j["qd"], effort=j["effort"], foot_base=p, foot_w=pw, vref=vref, speed=np.linalg.norm(vref, axis=2),
                state=c["state"], wrench=c["wrench"], pos_odom=c["pos_odom"], gt=gt, gt_t=gt.t.values, gt_p=gt[["x", "y", "z"]].values, gt_R=R.from_quat(gt[["qx", "qy", "qz", "qw"]].values), frames=fr)

def load_run(tag):
    d = OUT / tag; tr = pd.read_csv(d / "invariant_ekf_trajectory.csv"); g = pd.read_csv(d / "rec_diag.csv"); g.columns = ["t"] + [f"{c}_{f}" for f in FK for c in ("grf", "valid", "cls", "wrench", "state")]
    nm = pd.read_csv(next(d.glob("*_metrics.csv"))).iloc[0].to_dict(); cpu = None
    if (d / "cpu.txt").exists():
        s = [l for l in open(d / "cpu.txt") if "ticks" in l]
        if s: u, sy = map(float, s[-1].split(":")[1].split()); cpu = (u + sy) / 100.0
    r = dict(tag=tag, tr=tr, g=g, node=nm, cpu=cpu, cls=np.stack([g[f"cls_{f}"].values.astype(bool) for f in FK], 1), grf=np.stack([g[f"grf_{f}"].values for f in FK], 1),
             flag=np.stack([g[f"state_{f}"].values for f in FK], 1).astype(int), meas_force=np.stack([g[f"wrench_{f}"].values for f in FK], 1))
    r["ok"] = len(tr) > 10
    if r["ok"]:
        e = tr.drop_duplicates("timestamp_s"); r["te"] = e.timestamp_s.values; r["pe"] = e[["x", "y", "z"]].values; r["Re"] = R.from_quat(e[["qx", "qy", "qz", "qw"]].values); r["ve"] = e[["vx", "vy", "vz"]].values
        tg, pg, rg = ev.load_gt(META)
        t0, t1 = max(r["te"][0], tg[0]), min(r["te"][-1], tg[-1]); sel = (tg >= t0) & (tg <= t1); tq = tg[sel]; pq, rq = ev.interp_pose(r["te"], r["pe"], r["Re"], tq); Rm, tr_ = ev.umeyama(pq, pg[sel])
        r.update(tq=tq, pq=pq, rq=rq, gq=pg[sel], grq=rg[sel], Ra=Rm, ta=tr_, pa=pq @ Rm.T + tr_, err=np.linalg.norm(pq @ Rm.T + tr_ - pg[sel], axis=1))
    return r
META = ROOT / "data_anymal/Downtown_P2000/metadata"
@functools.lru_cache(None)
def run(tag): return load_run(tag)

# ------------------------------------------------------------------ foot speed in contact sets
def est_foot_speed(r):
    """foot speed (m/s) implied by an arm's own estimated base velocity: |v_est + R_est (w x p + dp/dt)|, 400 Hz grid (estimator world frame; speed is rotation invariant)"""
    c = common(); t = c["t"]; sl = Slerp(r["te"], r["Re"]); tt = np.clip(t, r["te"][0], r["te"][-1]); Re = sl(tt); ve = np.stack([np.interp(tt, r["te"], r["ve"][:, k]) for k in range(3)], 1)
    j = np.load(CM / "joints.npz"); vk = np.stack([np.cross(c["w"], c["foot_base"][:, k]) + j["foot_vel_base_fk_fd"][:, k] for k in range(4)], 1)
    return np.linalg.norm(np.stack([ve + Re.apply(vk[:, k]) for k in range(4)], 1), axis=2)

def gate_series(tag):
    """the paired ON arm's classifier output (same joint/torque inputs, deterministic) = what the gate decides at every 400 Hz sample; thresholds of that configuration"""
    cfg = CFG[tag][0]; on = PAIRS[cfg][1]; return run(on)

# ------------------------------------------------------------------ touchdowns
def touchdowns(r):
    """one row per measured touchdown (robot flag open -> closed/slipping); accepted = the gate classifier rises before the next measured release (logic of build_viz_dump.py)"""
    g = r["g"]; t = g.t.values; rows = []
    for k, f in enumerate(FK):
        meas = r["flag"][:, k] != 0; cls = r["cls"][:, k]; mt = np.where(~meas[:-1] & meas[1:])[0] + 1; ct = np.where(~cls[:-1] & cls[1:])[0] + 1
        for i in mt:
            rel = np.where(~meas[i:])[0]; end = i + (rel[0] if len(rel) else len(meas) - i); nxt = ct[ct >= i - 2]; ok = len(nxt) > 0 and nxt[0] < end
            rows.append(dict(t=t[i], foot=FEET[k], k=k, i0=i, i_end=end, accepted=bool(ok), delay_s=float(t[nxt[0]] - t[i]) if ok else np.nan, stance_s=float(t[min(end, len(t) - 1)] - t[i])))
    return pd.DataFrame(rows).sort_values("t").reset_index(drop=True)

# ------------------------------------------------------------------ metrics
def metrics_row(tag):
    cfg, gate, cls, imu, thr, nat, fci, role = CFG[tag]; r = run(tag); c = common(); n = r["node"]; row = dict(run=tag, configuration=cfg, gate=gate, classifier=cls, imu_stream=imu, force_on_N=thr[0] if thr else np.nan, force_off_N=thr[1] if thr else np.nan,
        native_bias_startup=nat, full_contact_init=fci, role=role, trajectory_rows=int(n["trajectory_rows"]), status="ok" if r["ok"] else "no trajectory logged", contact_events=int(n["contact_events"]), contact_measurements=int(n["contact_measurements"]),
        contact_residual_mean_m=float(n["mean_contact_residual"]), contact_residual_rms_m=float(n["rms_contact_residual"]), contact_residual_max_m=float(n["max_contact_residual"]),
        node_cpu_s=r["cpu"] if r["cpu"] is not None else np.nan, replay_wall_s=float(n["wall_time_ms"]) / 1e3)
    row["node_cpu_pct_of_realtime"] = 100 * row["node_cpu_s"] / (c["t"][-1] - c["t"][0]) if r["cpu"] is not None else np.nan
    cs = r["cls"]; fl = r["flag"] != 0; row["frac_samples_any_foot_in_contact"] = float(cs.any(1).mean()); row["frac_samples_all4_in_contact"] = float((cs.sum(1) == 4).mean()); row["mean_feet_in_contact"] = float(cs.sum(1).mean())
    if gate == "ON":
        td = touchdowns(r); ac = td[td.accepted]; row.update(touchdowns_measured=len(td), touchdowns_accepted=len(ac), touchdown_acceptance_pct=100 * len(ac) / len(td), accept_delay_median_ms=1e3 * ac.delay_s.median(), accept_delay_p90_ms=1e3 * ac.delay_s.quantile(.9), accept_delay_mean_ms=1e3 * ac.delay_s.mean())
        row["frac_flag_contact_samples_rejected_pct"] = 100 * (fl & ~cs).sum() / fl.sum()
    if not r["ok"]: return row
    gt_path = float(np.linalg.norm(np.diff(r["gq"], axis=0), axis=1).sum()); est_path = float(np.linalg.norm(np.diff(r["pq"], axis=0), axis=1).sum()); e = r["err"]; span = r["te"][-1] - r["te"][0]
    Rz, tz = ev.umeyama_yaw(r["pq"], r["gq"]); ez = np.linalg.norm(r["pq"] @ Rz.T + tz - r["gq"], axis=1)
    row.update(duration_s=float(r["tq"][-1] - r["tq"][0]), gt_path_m=gt_path, est_path_m=est_path, path_ratio=est_path / gt_path, ate_se3_rmse_m=float(np.sqrt((e ** 2).mean())), ate_se3_mean_m=float(e.mean()), ate_se3_median_m=float(np.median(e)), ate_se3_max_m=float(e.max()),
               ate_se3_final_m=float(e[-1]), ate_se3_rmse_pct_of_path=float(100 * np.sqrt((e ** 2).mean()) / gt_path), ate_yaw4dof_rmse_m=float(np.sqrt((ez ** 2).mean())))
    for dt in (1.0, 5.0):
        te, re = ev.rpe(r["tq"], r["pq"], r["rq"], r["gq"], r["grq"], dt); row[f"rpe_{int(dt)}s_trans_rmse_m"] = float(np.sqrt((te ** 2).mean())); row[f"rpe_{int(dt)}s_trans_max_m"] = float(te.max()); row[f"rpe_{int(dt)}s_rot_rmse_deg"] = float(np.sqrt((re ** 2).mean()))
    k = r["tr"].kind.value_counts(); row.update(updates_touchdown=int(k.get("touchdown_contact", 0)), updates_timeout=int(k.get("periodic_contact", 0)))
    row["updates_total"] = row["updates_touchdown"] + row["updates_timeout"]; row["update_rate_hz"] = row["updates_total"] / span
    # contact reliability against the provided kinematics: reference foot speed over the samples this arm treats as contact
    ct = r["flag"] != 0 if gate == "OFF" else r["cls"]; sp = c["speed"]; fs = est_foot_speed(r);
    row.update(contact_samples=int(ct.sum()), ref_foot_speed_mean_ms=float(sp[ct].mean()), ref_foot_speed_p95_ms=float(np.quantile(sp[ct], .95)), moving_contact_pct=float(100 * (sp[ct] > MOVING).mean()),
               est_foot_speed_mean_ms=float(fs[ct].mean()), est_foot_speed_p95_ms=float(np.quantile(fs[ct], .95)))
    # velocity bias of the estimator (estimated speed over the true speed, base)
    vb = np.linalg.norm(c["v_lin_base"], axis=1); ve = np.linalg.norm(np.stack([np.interp(c["t"], r["te"], r["ve"][:, q]) for q in range(3)], 1), axis=1); mm = (c["t"] > r["te"][0]) & (c["t"] < r["te"][-1])
    row["speed_ratio_est_over_true"] = float(ve[mm].mean() / vb[mm].mean()); row["base_speed_err_rms_ms"] = float(np.sqrt(((ve - vb)[mm] ** 2).mean()))
    return row

def per_frame(tags):
    rows = []
    for tag in tags:
        r = run(tag)
        if not r["ok"]: continue
        te, re = ev.rpe(r["tq"], r["pq"], r["rq"], r["gq"], r["grq"], 5.0); n5 = len(te); dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(r["gq"], axis=0), axis=1))]
        rows.append(pd.DataFrame(dict(run=tag, t=r["tq"], gt_dist_m=dist, pos_err_m=r["err"], rpe5_trans_m=np.r_[te, np.full(len(r["tq"]) - n5, np.nan)])))
    return pd.concat(rows)

# ------------------------------------------------------------------ contact-measurement decomposition (what the gate removes)
def contact_stats():
    """For each ungated (flag) arm: every contact sample (400 Hz, flag != 0) split by robot flag (closed / slipping) and by the gate decision of the paired gated arm. Foot speeds = provided kinematics."""
    c = common(); sp = c["speed"]; rows = []
    for cfg, (off, on) in PAIRS.items():
        ro, rg = run(off), run(on); fl = ro["flag"]; cl = rg["cls"]
        for sname, sv in (("closed", 1), ("slipping", 2)):
            for dname, dm in (("gate accepts", True), ("gate rejects", False)):
                m = (fl == sv) & (cl == dm); n = int(m.sum())
                rows.append(dict(configuration=cfg, ungated_run=off, gated_run=on, robot_flag=sname, gate=dname, samples=n, share_of_flag_contact_pct=100 * n / (fl != 0).sum(), ref_foot_speed_mean_ms=float(sp[m].mean()) if n else np.nan,
                                 ref_foot_speed_p95_ms=float(np.quantile(sp[m], .95)) if n else np.nan, moving_pct=float(100 * (sp[m] > MOVING).mean()) if n else np.nan, measured_force_mean_N=float(np.abs(c["wrench"][..., 2])[m].mean()) if n else np.nan))
        # gate-only samples (gate says contact, robot says open): the gate never adds contacts beyond the flag?
        m = (fl == 0) & cl; rows.append(dict(configuration=cfg, ungated_run=off, gated_run=on, robot_flag="open", gate="gate accepts", samples=int(m.sum()), share_of_flag_contact_pct=np.nan))
        # update-event level (ungated arm): feet used in each accepted correction, gate decision at that instant
        tr = ro["tr"]; ev_ = tr[tr.kind.isin(["touchdown_contact", "periodic_contact"])]; idx = np.clip(np.searchsorted(c["t"], ev_.timestamp_s.values), 0, len(c["t"]) - 1)
        used = fl[idx] != 0; acc = cl[idx] & used; rows.append(dict(configuration=cfg, ungated_run=off, gated_run=on, robot_flag="all", gate="update-event level", samples=int(used.sum()), share_of_flag_contact_pct=100 * (used & ~cl[idx]).sum() / used.sum(),
                         ref_foot_speed_mean_ms=float(sp[idx][used].mean()), moving_pct=float(100 * (sp[idx][used] > MOVING).mean())))
    return pd.DataFrame(rows)

# ------------------------------------------------------------------ failure cases (data-driven selection; windows in the bag clock)
def failure_cases():
    c = common(); sp = c["speed"]; t = c["t"]; rg = run(MAIN["on"]); td = touchdowns(rg); rows = []
    # 1. true contact rejected: measured stance (flag closed) with a provided kinematic foot speed that stays small, never accepted by the gate
    rej = td[~td.accepted].copy(); rej["speed_med"] = [float(np.median(sp[a:b, k])) for a, b, k in zip(rej.i0, rej.i_end, rej.k)]; rej["force_med"] = [float(np.median(np.abs(c["wrench"][a:b, k, 2]))) for a, b, k in zip(rej.i0, rej.i_end, rej.k)]
    rej["force_max"] = [float(np.abs(c["wrench"][a:b, k, 2]).max()) for a, b, k in zip(rej.i0, rej.i_end, rej.k)]
    rej["score"] = rej.stance_s * (rej.speed_med < MOVING); rej.to_csv(DEL / "touchdowns_rejected.csv", index=False)
    r1 = rej.sort_values("score", ascending=False).iloc[0]; rows.append(dict(case="gate_rejects_true_contact", t=r1.t, foot=r1.foot, duration_s=r1.stance_s, detail=f"measured stance {r1.stance_s*1e3:.0f} ms, median foot speed {r1.speed_med:.3f} m/s, median measured force {r1.force_med:.0f} N: never accepted"))
    # 2. gate accepts a slipping foot: classified contact while the robot reports state 2 and the provided kinematic foot speed exceeds MOVING (longest run)
    best = None
    for k in range(4):
        m = rg["cls"][:, k] & (rg["flag"][:, k] == 2) & (sp[:, k] > MOVING); d = np.diff(np.r_[0, m.astype(int), 0]); s, e = np.where(d == 1)[0], np.where(d == -1)[0]
        for a, b in zip(s, e):
            if best is None or (b - a) > best[2]: best = (a, k, b - a)
    a, k, nn = best; rows.append(dict(case="gate_accepts_slipping_contact", t=t[a], foot=FEET[k], duration_s=nn * 0.0025, detail=f"gate in contact, robot flag = slipping, reference foot speed > {MOVING} m/s for {nn*2.5:.0f} ms (peak {sp[a:a+nn, k].max():.2f} m/s)"))
    # 3. both arms drift: the 5 s window where min(gated, ungated) translation RPE is largest
    ro_, rg_ = run(MAIN["off"]), run(MAIN["on"]); te_o, _ = ev.rpe(ro_["tq"], ro_["pq"], ro_["rq"], ro_["gq"], ro_["grq"], 5.0); te_g, _ = ev.rpe(rg_["tq"], rg_["pq"], rg_["rq"], rg_["gq"], rg_["grq"], 5.0); nn_ = min(len(te_o), len(te_g)); both = np.minimum(te_o[:nn_], te_g[:nn_]); i = int(np.argmax(both))
    rows.append(dict(case="both_arms_drift", t=ro_["tq"][i], foot="", duration_s=5.0, detail=f"worst 5 s window for both arms: RPE 5 s gated {te_g[i]:.2f} m, ungated {te_o[i]:.2f} m (window starts at the logged t)"))
    # 4. all-feet-in-contact startup: standing load vs the default threshold
    rows.append(dict(case="startup_all_feet", t=t[0], foot="", duration_s=3.0, detail="standing load 97-100 N on RF/LH, repo threshold 110 N; default config logs no trajectory"))
    out = pd.DataFrame(rows); out.to_csv(DEL / "failure_cases.csv", index=False); return out, td

# ------------------------------------------------------------------ main
def main():
    order = list(CFG); rows = [metrics_row(t) for t in order]; m = pd.DataFrame(rows); m.to_csv(DEL / "metrics.csv", index=False); print(m[["run", "gate", "ate_se3_rmse_m", "rpe_1s_trans_rmse_m", "rpe_5s_trans_rmse_m", "update_rate_hz", "node_cpu_s", "moving_contact_pct", "contact_residual_max_m"]].round(3).to_string())
    pf = per_frame([t for t in order if run(t)["ok"]]); pf.to_csv(DEL / "per_frame.csv", index=False)
    cs = contact_stats(); cs.to_csv(DEL / "contact_stats.csv", index=False); print(cs.round(3).to_string())
    td = pd.concat([touchdowns(run(t)).assign(run=t) for t in order if CFG[t][1] == "ON"]); td.to_csv(DEL / "touchdowns_gated.csv", index=False)
    fc, td_main = failure_cases(); print(fc.to_string())
    # check: the python replica of the gate (windowed dwell, 4-sample window off, parameters of the config) reproduces the C++ classifier output of the recorded runs
    for tag in ("F_gate95_zb_ds", "C_gate_noinit_ds", "G_gate_noinit_rec"):
        r = run(tag); on, off = CFG[tag][4]; agree = np.mean([(gate_replica(r["grf"][:, k], on, off) == r["cls"][:, k]).mean() for k in range(4)]); print("gate replica agreement", tag, f"{agree:.6f}")
def gate_internals(force, on, off, max_delta=40.0, on_samples=20, off_samples=3):
    """python re-implementation of StabilityGatedContactClassifier (windowed dwell, anymal_contact_use_force_window=false, use_absolute_force_z=true).
    Returns (classified, dwell counter in samples, |dF| between consecutive samples = the stability measure). Checked against the recorded C++ output in main()."""
    prev = None; act = False; onc = offc = 0; n = len(force); out = np.zeros(n, bool); cnt = np.zeros(n); dl = np.zeros(n)
    for i, x in enumerate(force):
        x = abs(x); d = None if prev is None else abs(x - prev); prev = x; dl[i] = 0 if d is None else d
        if act:
            offc = offc + 1 if (d is None or d > max_delta) else 0; act = x > off and offc < off_samples
            if not act: onc = offc = 0
        else:
            onc = onc + 1 if (x >= on and d is not None and d <= max_delta) else 0; act = onc >= on_samples
            if act: onc = offc = 0
        out[i] = act; cnt[i] = on_samples if act else onc
    return out, cnt, dl
def gate_replica(force, on, off, **kw): return gate_internals(force, on, off, **kw)[0]

def _rx(a): c, s = np.cos(a), np.sin(a); z, o = np.zeros_like(a), np.ones_like(a); return np.stack([np.stack([o, z, z], -1), np.stack([z, c, -s], -1), np.stack([z, s, c], -1)], -2)
def _ry(a): c, s = np.cos(a), np.sin(a); z, o = np.zeros_like(a), np.ones_like(a); return np.stack([np.stack([c, z, s], -1), np.stack([z, o, z], -1), np.stack([-s, z, c], -1)], -2)
@functools.lru_cache(None)
def fk_legs():
    """(N, 4 legs, 4 points [HAA, HFE, KFE, FOOT], 3) in the base frame. Link offsets are read from /tf_static (robot_frames.json), joint angles are the provided q.
    Chain (as in build_viz_dump.py): HAA rotates about x, HFE and KFE about y. Checked against the dump's foot_pos_base_fk (1e-6 m)."""
    c = common(); tf = c["frames"]["tf_static"]; q = c["q"]; out = np.zeros((len(q), 4, 4, 3))
    for k, leg in enumerate(FEET):
        g0, g1, g2, g3 = (np.array(tf[n]["t"]) for n in (f"{leg}_HAA_drive", f"{leg}_HFE_output", f"{leg}_KFE_drive", f"{leg}_FOOT"))
        qa, qf, qk = q[:, 3 * k], q[:, 3 * k + 1], q[:, 3 * k + 2]; Rh = _rx(qa); Rf = Rh @ _ry(qf); Rk = Rf @ _ry(qk)
        hfe = g0 + (Rh @ g1[:, None])[..., 0]; kfe = hfe + (Rf @ g2[:, None])[..., 0]; ft = kfe + (Rk @ g3[:, None])[..., 0]; out[:, k, 0] = g0; out[:, k, 1] = hfe; out[:, k, 2] = kfe; out[:, k, 3] = ft
    assert np.abs(out[:, :, 3] - c["foot_base"]).max() < 2e-3, np.abs(out[:, :, 3] - c["foot_base"]).max()
    return out
if __name__ == "__main__": main()
