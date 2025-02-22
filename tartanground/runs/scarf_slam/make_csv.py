import json, csv, glob, os, numpy as np
rows = []
for d in sorted(glob.glob("e/*/")):
    if not os.path.exists(d + "metrics.json") or not os.path.exists(d + "run_stats.json"): continue
    m, s = json.load(open(d + "metrics.json")), json.load(open(d + "run_stats.json")); sc = np.array(list(s["submap_scales"].values()))
    r = dict(run=os.path.basename(d.rstrip("/")), n_keyframes=m["n_keyframes"], pose_ate_sim3_m=m["ate_rmse_input_poses_vs_gt_sim3_m"], sim3_scale=m["alignment"]["sim3_scale"])
    # ref = official cloud (<=12 m of trajectory), whole region; _viewed = completeness over reference points visible in mapped keyframes; _proxy = depth-derived proxy GT
    r.update({k: v for k, v in m.items() if isinstance(v, (int, float)) and k not in ("n_keyframes", "ate_rmse_input_poses_vs_gt_sim3_m")})
    r.update(run_time_s=s["run_time_s"], peak_gpu_allocated_mib=s["peak_gpu_allocated_mib"], peak_gpu_reserved_mib=s["peak_gpu_reserved_mib"], t_da3_s=s.get("model_inference_time"), t_featmatch_s=s.get("feature_match_time"),
             t_frame_scale_s=s.get("frame_scale_opt_time"), t_submap_scale_s=s.get("submap_scale_opt_time"), t_fusion_s=s.get("fuse_pts_time"), n_submaps=s["n_submaps"],
             submap_scale_min=sc.min(), submap_scale_max=sc.max(), submap_scale_std=sc.std())
    rows.append(r)
w = csv.DictWriter(open("metrics_all.csv", "w", newline=""), fieldnames=list(rows[0]))
w.writeheader(); [w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}) for r in rows]
for r in rows: print(r["run"], {k: round(r[k], 3) for k in ("pose_ate_sim3_m", "accuracy_mean_m", "precision_5cm", "recall_5cm", "f1_5cm", "f1_10cm", "chamfer_l1_m", "chamfer_l1_m_viewed", "run_time_s", "peak_gpu_allocated_mib", "submap_scale_std")})
