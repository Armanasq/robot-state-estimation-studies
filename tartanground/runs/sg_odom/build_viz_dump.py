"""Assemble the visualisation dump in viz/ from dump/bag_state.npz, GT metadata and out/<run>/.
usage: build_viz_dump.py <metadata_dir> <run_tag>...   (first run is used for nothing special; every run gets its own folder)
Outputs (viz/common): bag_contacts.npz (measured contact state/wrench/position, 400 Hz), joints.npz (q, qd, effort, FK foot pos/vel in base frame), gt_pose.csv, robot_frames.json
          (viz/<run>):  est_pose.csv (raw), est_pose_aligned.csv (SE3-aligned to GT), gating.csv (per-foot GRF est/measured/classified/state at 400 Hz),
                        update_events.csv (every accepted update: kind, feet used), touchdown_events.csv (measured touchdown -> gate decision, delay)"""
import sys, json, shutil, numpy as np, pandas as pd
from pathlib import Path
from scipy.spatial.transform import Rotation as R
sys.path.insert(0, str(Path(__file__).parent)); import evaluate as ev
here = Path(__file__).parent; meta = sys.argv[1]; tags = sys.argv[2:]
b = dict(np.load(here / 'dump/bag_state.npz')); ts = b['t_stamp']; com = here / 'viz/common'; com.mkdir(parents=True, exist_ok=True)
FEET = ['LF', 'RF', 'LH', 'RH']  # bag/joint order; SG-ODOM foot order is fl,fr,hl,hr = same legs
def geom(leg):
    f = 1.0 if leg in ('LF', 'RF') else -1.0; l = 1.0 if leg in ('LF', 'LH') else -1.0   # constants copied from SG-ODOM JointTorqueGrfEstimator.cpp (ANYmal-D URDF zero config)
    return np.array([f * .304, l * .109, 0]), np.array([f * .069, l * .006, 0]), np.array([0, l * .1805, -.285]), np.array([f * .1, l * .02225, -.39246])
def rx(a): c, s = np.cos(a), np.sin(a); z, o = np.zeros_like(a), np.ones_like(a); return np.stack([np.stack([o, z, z], -1), np.stack([z, c, -s], -1), np.stack([z, s, c], -1)], -2)
def ry(a): c, s = np.cos(a), np.sin(a); z, o = np.zeros_like(a), np.ones_like(a); return np.stack([np.stack([c, z, s], -1), np.stack([z, o, z], -1), np.stack([-s, z, c], -1)], -2)
def fk(q):  # q (N,3) HAA,HFE,KFE -> foot position in base (N,3)
    return None
foot_pos = np.zeros((len(ts), 4, 3))
for k, leg in enumerate(FEET):
    g = geom(leg); q = b['joint_pos'][:, 3 * k:3 * k + 3]
    Rh = rx(q[:, 0]); Rf = Rh @ ry(q[:, 1]); Rk = Rf @ ry(q[:, 2])
    foot_pos[:, k] = g[0] + (Rh @ g[1][:, None])[..., 0] + (Rf @ g[2][:, None])[..., 0] + (Rk @ g[3][:, None])[..., 0]
foot_vel_fd = np.gradient(foot_pos, ts, axis=0)   # d/dt of FK foot position in base frame (finite difference, 400 Hz)
np.savez_compressed(com / 'joints.npz', t=ts, joint_names=np.array(json.load(open(here / 'dump/bag_frames.json'))['joint_names']), q=b['joint_pos'], qd=b['joint_vel'], effort=b['joint_effort'],
                    foot_pos_base_fk=foot_pos, foot_vel_base_fk_fd=foot_vel_fd, foot_order=np.array(FEET))
np.savez_compressed(com / 'bag_contacts.npz', t=ts, state=b['contact_state'], wrench=b['contact_wrench'], pos_odom=b['contact_pos_odom'], foot_order=np.array(['LF_FOOT', 'RF_FOOT', 'LH_FOOT', 'RH_FOOT']),
                    note=np.array('state: 0 open, 1 closed, 2 slipping (anymal_msgs/Contact); wrench in odom frame; pos_odom is 0 when open'))
np.savez_compressed(com / 'base_pose_bag.npz', t=ts, pos=b['pos'], quat_xyzw=b['quat_xyzw'], v_lin_base=b['v_lin_base'], v_ang_base=b['v_ang_base'])
tg, pg, rg = ev.load_gt(meta); q = rg.as_quat()
pd.DataFrame(dict(t=tg, x=pg[:, 0], y=pg[:, 1], z=pg[:, 2], qx=q[:, 0], qy=q[:, 1], qz=q[:, 2], qw=q[:, 3])).to_csv(com / 'gt_pose.csv', index=False)
shutil.copy(here / 'dump/bag_frames.json', com / 'robot_frames.json')
shutil.copy(here.parent.parent / 'third_party/SG-ODOM/sg_odom/urdf/anymal.urdf', com / 'anymal_sg_odom.urdf')
for tag in tags:
    run = here / 'out' / tag; o = here / 'viz' / tag; o.mkdir(parents=True, exist_ok=True)
    traj = next(run.glob('*_trajectory.csv')); d = pd.read_csv(traj); d.to_csv(o / 'est_pose.csv', index=False)
    t, p, r = ev.load_est(traj); sel = (tg >= t[0]) & (tg <= t[-1]); tq = tg[sel]; pq, rq = ev.interp_pose(t, p, r, tq)
    Rm, tr = ev.umeyama(pq, pg[sel]); pa = pq @ Rm.T + tr; ra = R.from_matrix(Rm) * rq; qa = ra.as_quat()
    pd.DataFrame(dict(t=tq, x=pa[:, 0], y=pa[:, 1], z=pa[:, 2], qx=qa[:, 0], qy=qa[:, 1], qz=qa[:, 2], qw=qa[:, 3])).to_csv(o / 'est_pose_aligned.csv', index=False)
    json.dump(dict(R=Rm.tolist(), t=tr.tolist(), note='p_gt = R p_est + t (SE3 Umeyama, 10 Hz GT)'), open(o / 'alignment.json', 'w'))
    g = pd.read_csv(run / 'rec_diag.csv'); g.columns = ['t'] + [f'{c}_{f}' for f in ('fl', 'fr', 'hl', 'hr') for c in ('grf_z_est', 'est_valid', 'classified', 'wrench_z_meas', 'state_meas')]
    g.to_csv(o / 'gating.csv', index=False)
    ev_rows = d[d.kind.isin(['touchdown_contact', 'periodic_contact'])][['kind', 'timestamp_s']].copy()
    gt_ = g.t.values; idx = np.searchsorted(gt_, ev_rows.timestamp_s.values).clip(0, len(gt_) - 1)
    for f in ('fl', 'fr', 'hl', 'hr'): ev_rows['used_' + f] = g[f'classified_{f}'].values[idx]
    ev_rows.rename(columns={'timestamp_s': 't'}).to_csv(o / 'update_events.csv', index=False)
    # touchdown events: measured (robot contact state open->closed/slipping) vs the classifier's rising edge
    rows = []
    for f, leg in zip(('fl', 'fr', 'hl', 'hr'), FEET):
        meas = (g[f'state_meas_{f}'].values != 0); cls = g[f'classified_{f}'].values.astype(bool)
        mt = np.where(~meas[:-1] & meas[1:])[0] + 1; ct = np.where(~cls[:-1] & cls[1:])[0] + 1
        for i in mt:
            nxt = ct[ct >= i - 2]; lag = (gt_[nxt[0]] - gt_[i]) if len(nxt) else np.nan
            # touchdown is "accepted" if the classifier rises while the foot is still in measured contact (before the next measured release)
            rel = np.where(meas[i:] == 0)[0]; end = i + (rel[0] if len(rel) else len(meas) - i)
            ok = len(nxt) > 0 and nxt[0] < end
            rows.append(dict(t_meas_touchdown=gt_[i], foot=leg, accepted=bool(ok), accept_delay_s=float(lag) if ok else np.nan, stance_len_s=float(gt_[min(end, len(gt_) - 1)] - gt_[i])))
    pd.DataFrame(rows).sort_values('t_meas_touchdown').to_csv(o / 'touchdown_events.csv', index=False)
    print(tag, 'viz written', len(ev_rows), 'updates', len(rows), 'measured touchdowns')
