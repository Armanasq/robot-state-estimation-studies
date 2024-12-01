"""IMU-only tilt vs estimator tilt as a drift flag (protocol: PREREGISTRATION.md).
usage: slam_eval/.venv_drsvpt/bin/python tilt_check.py [gyro_only]   -> results/results.json, figs/*.png
(arg gyro_only = POST-HOC exploratory run with the gyro-only reference -> results/results_posthoc_gyro_only.json, no figs)
"""
import sys, json, glob, hashlib, platform
from pathlib import Path
from datetime import datetime
import numpy as np, scipy
from scipy.spatial.transform import Rotation as Rot
from scipy.stats import rankdata, spearmanr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
B = Path("/home/arman/project/slam_paper")
CALIB = B / "data/2011_09_26_calib/2011_09_26"
DRIVES = {"0052": (B / "data/2011_09_26_drive_0052_sync/2011_09_26/2011_09_26_drive_0052_sync", B / "slam_eval/out"),
          "0009": (B / "data2/2011_09_26/2011_09_26_drive_0009_sync", B / "slam_eval/out2")}
W, FLOOR, TAUS, PRIMARY_TAU = 10, 0.05, (0.02, 0.05, 0.10), 0.02
KP, BLOCK, NBOOT, MINSHIFT = 0.5, 20, 2000, 20
D2R = np.pi / 180
REF = sys.argv[1] if len(sys.argv) > 1 else "cf"  # pre-registered: cf


def kv(path, key):
    for l in open(path):
        if l.startswith(key + ":"): return np.array(l.split(":")[1].split(), float)

def T(R, t):
    M = np.eye(4); M[:3, :3] = np.reshape(R, (3, 3)); M[:3, 3] = t; return M

T_velo_imu = T(kv(CALIB / "calib_imu_to_velo.txt", "R"), kv(CALIB / "calib_imu_to_velo.txt", "T"))
R_rect = np.eye(4); R_rect[:3, :3] = kv(CALIB / "calib_cam_to_cam.txt", "R_rect_00").reshape(3, 3)
T_cam0_velo = R_rect @ T(kv(CALIB / "calib_velo_to_cam.txt", "R"), kv(CALIB / "calib_velo_to_cam.txt", "T"))
Tvc = np.linalg.inv(T_cam0_velo)  # T_velo_cam0, as in slam_eval/compare.py
Tiv = np.linalg.inv(T_velo_imu)

def euler(R):  # KITTI: R = Rz(yaw) Ry(pitch) Rx(roll) -> (roll, pitch) rad
    R = np.asarray(R); return np.arctan2(R[..., 2, 1], R[..., 2, 2]), np.arcsin(np.clip(-R[..., 2, 0], -1, 1))

def load_oxts(drive):
    d = np.array([np.loadtxt(f) for f in sorted(glob.glob(str(drive / "oxts/data/*.txt")))])
    ts = [datetime.strptime(l.strip()[:26], "%Y-%m-%d %H:%M:%S.%f") for l in open(drive / "oxts/timestamps.txt")]
    t = np.array([(x - ts[0]).total_seconds() for x in ts])
    er, s = 6378137.0, np.cos(d[0, 0] * D2R)
    P = np.array([T(Rot.from_euler("ZYX", [yw, p, r]).as_matrix(),
                    [s * er * lo * D2R, s * er * np.log(np.tan((90 + la) * np.pi / 360)), al])
                  for la, lo, al, r, p, yw in d[:, :6]])
    return d, t, P  # P = T_world_imu

def cf(t, acc, gyr, r0, p0, kp):
    """SO(3) complementary filter (Mahony, Ki=0). kp=0 -> gyro only."""
    R = Rot.from_euler("ZYX", [0, p0, r0]).as_matrix(); out = [R]
    for k in range(1, len(t)):
        w = 0.5 * (gyr[k - 1] + gyr[k])
        a = acc[k] / np.linalg.norm(acc[k]); v = R.T @ [0, 0, 1]
        R = R @ Rot.from_rotvec((w + kp * np.cross(a, v)) * (t[k] - t[k - 1])).as_matrix(); out.append(R)
    return np.array(out)

def auroc(s, y):
    n1 = y.sum(); n0 = len(y) - n1
    return float((rankdata(s)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else np.nan

def block_boot(s, e, y, rng):
    n = len(s); nb = int(np.ceil(n / BLOCK)); A, Rh = [], []
    for _ in range(NBOOT):
        ix = np.concatenate([np.arange(st, st + BLOCK) for st in rng.integers(0, n - BLOCK + 1, nb)])[:n]
        A.append(auroc(s[ix], y[ix])); Rh.append(spearmanr(s[ix], e[ix])[0])
    q = lambda v: [float(x) for x in np.nanpercentile(v, [2.5, 97.5])]
    return q(A), q(Rh)

def score(s, e, y, seed=0):
    n, npos = len(y), int(y.sum()); r = dict(n=n, n_pos=npos, base_rate=npos / n, evaluable=bool(npos >= 5 and n - npos >= 5))
    r["auroc"] = auroc(s, y); r["spearman_rho"] = float(spearmanr(s, e)[0])
    if r["evaluable"]:
        r["auroc_ci"], r["rho_ci"] = block_boot(s, e, y, np.random.default_rng(seed))
        sh = np.array([auroc(np.roll(s, k), y) for k in range(MINSHIFT, n - MINSHIFT + 1)])
        r["shift_null_median_auroc"] = float(np.median(sh)); r["shift_null_p"] = float(np.mean(sh >= r["auroc"]))
    return r


def selfcheck():
    t = np.arange(0, 30, 0.1); g = np.zeros((len(t), 3)); r = 5 * D2R
    acc = np.tile([0, 9.81 * np.sin(r), 9.81 * np.cos(r)], (len(t), 1))
    rr, pp = euler(cf(t, acc, g, 0, 0, KP)[-1]); assert abs(rr - r) < 1e-4 and abs(pp) < 1e-4, (rr, pp)
    acc = np.tile([-9.81 * np.sin(r), 0, 9.81 * np.cos(r)], (len(t), 1))  # pitch +5 deg = nose down
    rr, pp = euler(cf(t, acc, g, 0, 0, KP)[-1]); assert abs(pp - r) < 1e-4 and abs(rr) < 1e-4, (rr, pp)


def sha(f): return hashlib.sha256(open(f, "rb").read()).hexdigest()[:16]

def main():
    selfcheck(); res = dict(meta=dict(cmd=" ".join(sys.argv), python=platform.python_version(), numpy=np.__version__,
                                      scipy=scipy.__version__, W=W, floor_m=FLOOR, taus=TAUS, kp=KP, block=BLOCK, nboot=NBOOT),
                           inputs={}, imu_tilt={}, cells=[])
    for drv, (ddir, odir) in DRIVES.items():
        d, t, Twi = load_oxts(ddir); N = len(t)
        roll_gt, pitch_gt = d[:, 3], d[:, 4]
        gt_vel = np.array([np.linalg.inv(Twi[0] @ Tiv) @ p @ Tiv for p in Twi])
        assert np.abs(gt_vel - np.load(odir / "gt_vel.npy")).max() < 1e-6
        Rinit = Rot.from_euler("ZYX", [0, pitch_gt[0], roll_gt[0]]).as_matrix()
        acc, gyr = d[:, 11:14], d[:, 17:20]
        tilts = {"cf": euler(cf(t, acc, gyr, roll_gt[0], pitch_gt[0], KP)),
                 "gyro_only": euler(cf(t, acc, gyr, roll_gt[0], pitch_gt[0], 0.0)),
                 "accel_only": (np.arctan2(acc[:, 1], acc[:, 2]), np.arctan2(-acc[:, 0], np.hypot(acc[:, 1], acc[:, 2])))}
        res["imu_tilt"][drv] = {k: dict(rmse_roll_deg=float(np.sqrt(np.mean((r - roll_gt) ** 2)) / D2R),
                                        rmse_pitch_deg=float(np.sqrt(np.mean((p - pitch_gt) ** 2)) / D2R),
                                        max_abs_combined_deg=float(np.max(np.hypot(r - roll_gt, p - pitch_gt)) / D2R))
                                for k, (r, p) in tilts.items()}
        res["imu_tilt"][drv]["dt_s"] = dict(median=float(np.median(np.diff(t))), max=float(np.diff(t).max()))
        r_imu, p_imu = tilts[REF]
        ids = np.load(odir / "lidar_ids.npy")
        orb = np.loadtxt(odir / "orb_run/r1/CameraTrajectory.txt").reshape(-1, 3, 4)
        orb = np.array([T(a[:, :3], a[:, 3]) for a in orb])
        ests = {"ORB-SLAM3 stereo": (np.array([Tvc @ p @ T_cam0_velo for p in orb]), np.arange(N), odir / "orb_run/r1/CameraTrajectory.txt"),
                "Stereo VO": (np.array([Tvc @ p @ T_cam0_velo for p in np.load(odir / "stereo_vo.npy")]), np.arange(N), odir / "stereo_vo.npy"),
                "KISS-ICP": (np.load(odir / "kiss_kitti.npy"), ids, odir / "kiss_kitti.npy"),
                "ICP scan2scan": (np.load(odir / "lidar_scan2scan.npy"), ids, odir / "lidar_scan2scan.npy"),
                "ICP scan2submap": (np.load(odir / "lidar_scan2submap.npy"), ids, odir / "lidar_scan2submap.npy")}
        for keep in (10, 3):
            f = HERE / f"results/kiss_keep{keep}.npy"
            if drv == "0009" and f.exists(): ests[f"KISS-ICP keep{keep}% (stress)"] = (np.load(f), ids, f)
        # pipeline self-check: GT velodyne poses through the estimator pipeline must reproduce OXTS tilt
        rc, pc = euler(np.array([Rinit @ (Tiv @ p @ T_velo_imu)[:3, :3] for p in gt_vel]))
        assert np.abs(rc - roll_gt).max() < 1e-6 and np.abs(pc - pitch_gt).max() < 1e-6
        Gimu = np.array([np.linalg.inv(Twi[0]) @ p for p in Twi])
        for name, (Pv, fr, src) in ests.items():
            res["inputs"][f"{drv}/{name}"] = dict(file=str(src), sha256_16=sha(src))
            assert len(Pv) == len(fr), (name, len(Pv), len(fr))
            Ei = {int(f): Tiv @ p @ T_velo_imu for f, p in zip(fr, Pv)}
            r_e, p_e = {}, {}
            for f, E in Ei.items(): r_e[f], p_e[f] = euler(Rinit @ E[:3, :3])
            win = [i for i in Ei if i + W in Ei]
            dr = lambda f, rr, pp: np.hypot(rr - r_e[f], pp - p_e[f]) / D2R  # deg
            e, dist, s_abs, s_del, o_abs = [], [], [], [], []
            for i in win:
                j = i + W; dG = np.linalg.inv(Gimu[i]) @ Gimu[j]; dE = np.linalg.inv(Ei[i]) @ Ei[j]
                e.append(np.linalg.norm((np.linalg.inv(dG) @ dE)[:3, 3])); dist.append(np.linalg.norm(dG[:3, 3]))
                s_abs.append(dr(j, r_imu[j], p_imu[j]))
                s_del.append(np.hypot((r_imu[j] - r_e[j]) - (r_imu[i] - r_e[i]), (p_imu[j] - p_e[j]) - (p_imu[i] - p_e[i])) / D2R)
                o_abs.append(dr(j, roll_gt[j], pitch_gt[j]))
            e, dist = np.array(e), np.array(dist)
            cell = dict(drive=drv, estimator=name, stress="stress" in name, n_windows=len(win),
                        rpe_t_median_m=float(np.median(e)), rpe_t_p90_m=float(np.percentile(e, 90)),
                        window_dist_median_m=float(np.median(dist)),
                        tilt_err_est_vs_oxts_median_deg=float(np.median(o_abs)),
                        s_abs_median_deg=float(np.median(s_abs)), results={})
            for tau in TAUS:
                y = e > np.maximum(tau * dist, FLOOR)
                for sn, s in (("S_abs", s_abs), ("S_delta", s_del), ("oracle_O_abs", o_abs)):
                    cell["results"][f"tau{round(tau * 100)}/{sn}"] = score(np.array(s), e, y)
            res["cells"].append(cell)
            cell["_series"] = dict(win=win, e=e.tolist(), s_abs=s_abs, o_abs=o_abs)
        res["imu_tilt"][drv]["_series"] = dict(t=t.tolist(), roll_gt=(roll_gt / D2R).tolist(), pitch_gt=(pitch_gt / D2R).tolist(),
                                              roll_cf=(r_imu / D2R).tolist(), pitch_cf=(p_imu / D2R).tolist())
    # pre-registered criterion
    key = f"tau{round(PRIMARY_TAU * 100)}/S_abs"
    nominal = [c for c in res["cells"] if not c["stress"]]
    hits = [f"{c['drive']}/{c['estimator']}" for c in nominal if c["results"][key]["evaluable"]
            and c["results"][key]["auroc_ci"][0] > 0.6 and c["results"][key]["shift_null_p"] < 0.05]
    res["criterion"] = dict(rule="AUROC CI low > 0.6 and shift p < 0.05 in >= 2 evaluable nominal cells (S_abs, tau 2%)",
                            evaluable_cells=sum(c["results"][key]["evaluable"] for c in nominal), passing_cells=hits,
                            verdict="POSITIVE" if len(hits) >= 2 else "NEGATIVE")
    res["meta"]["reference_tilt"] = REF + ("" if REF == "cf" else " (POST-HOC, not pre-registered)")
    if REF == "cf": figs(res)
    for c in res["cells"]: c.pop("_series")
    for v in res["imu_tilt"].values(): v.pop("_series")
    json.dump(res, open(HERE / ("results/results.json" if REF == "cf" else f"results/results_posthoc_{REF}.json"), "w"), indent=1)
    print_table(res)

def figs(res):
    fig, ax = plt.subplots(2, 1, figsize=(10, 6))
    for a, drv in zip(ax, res["imu_tilt"]):
        s = res["imu_tilt"][drv]["_series"]
        for k, c in (("roll", "C0"), ("pitch", "C1")):
            a.plot(s["t"], s[f"{k}_gt"], c, lw=2, label=f"{k} OXTS"); a.plot(s["t"], s[f"{k}_cf"], c + "--", label=f"{k} IMU-only CF")
        a.set_title(f"drive {drv}"); a.set_ylabel("deg"); a.legend(fontsize=7); a.grid(alpha=.3)
    ax[-1].set_xlabel("time (s)"); plt.tight_layout(); plt.savefig(HERE / "figs/imu_tilt_vs_oxts.png", dpi=110); plt.close()
    cells = [c for c in res["cells"] if c["drive"] == "0009"]
    fig, ax = plt.subplots(len(cells), 1, figsize=(10, 2.2 * len(cells)), sharex=True)
    for a, c in zip(ax, cells):
        s = c["_series"]; a.plot(np.array(s["win"]) / 10, s["e"], "k", label="window RPE_t (m)"); a.set_ylabel("m")
        b = a.twinx(); b.plot(np.array(s["win"]) / 10, s["s_abs"], "C3", label="S_abs (deg)"); b.plot(np.array(s["win"]) / 10, s["o_abs"], "C2", alpha=.6, label="oracle (deg)")
        a.set_title(c["estimator"], fontsize=9); b.set_ylabel("deg")
    ax[0].legend(loc="upper left", fontsize=7); b.legend(loc="upper right", fontsize=7); ax[-1].set_xlabel("window start (s), drive 0009")
    plt.tight_layout(); plt.savefig(HERE / "figs/signal_vs_rpe_0009.png", dpi=100); plt.close()

def print_table(res):
    for drv, v in res["imu_tilt"].items():
        print(drv, {k: (round(x["rmse_roll_deg"], 3), round(x["rmse_pitch_deg"], 3)) for k, x in v.items() if k != "dt_s"}, v["dt_s"])
    for c in res["cells"]:
        print(f"\n{c['drive']} {c['estimator']:28s} N={c['n_windows']} rpe_med={c['rpe_t_median_m']:.3f} dist_med={c['window_dist_median_m']:.2f} tilt_err_med={c['tilt_err_est_vs_oxts_median_deg']:.3f} S_med={c['s_abs_median_deg']:.3f}")
        for k, r in c["results"].items():
            ci = r.get("auroc_ci", [np.nan] * 2); rci = r.get("rho_ci", [np.nan] * 2)
            print(f"   {k:22s} pos={r['n_pos']:3d} br={r['base_rate']:.2f} AUC={r['auroc']:.3f} [{ci[0]:.3f},{ci[1]:.3f}] rho={r['spearman_rho']:+.3f} [{rci[0]:+.3f},{rci[1]:+.3f}] null={r.get('shift_null_median_auroc', np.nan):.3f} p={r.get('shift_null_p', np.nan):.3f}")
    print("\nCRITERION:", res["criterion"])


if __name__ == "__main__":
    main()
