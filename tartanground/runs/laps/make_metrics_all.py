"""metrics_all.csv: one row per run (official-reference metrics, proxy F10, runtime, peak GPU, forgetting if forgetting.csv exists). Re-run after seeds/forgetting finish."""
import json, csv, os, numpy as np
runs = [("LAPS_main","laps_probe"),("random_retention+sampling_off","ablation_random"),("random_retention","ablation_retention"),("sampling_off(=retention on)","ablation_sampling"),("LAPS_unc_sampling_active_T50","laps_unc_T50")]
runs += [(f"seed{s}_{k}", f"seeds/{k}_s{s}") for s in (1,2) for k in ("laps","T50")]
rows = []
for name, d in runs:
    if not os.path.exists(f"{d}/metrics.json"): continue
    m = json.load(open(f"{d}/metrics.json")); o = m["official"]; s = json.load(open(f"{d}/run_summary.json")); r = dict(run=name, dir=d, n_triangles=m["n_triangles"])
    for k in ("precision_5cm","recall_5cm","fscore_5cm","precision_10cm","recall_10cm","fscore_10cm","accuracy_mean_m","accuracy_median_m","completeness_mean_m","chamfer_l1_m"): r[k] = o[k]
    r["proxy_fscore_10cm_supported"] = m["proxy"]["fscore_10cm"]; r["proxy_precision_10cm"] = m["proxy"]["precision_10cm"]; r["proxy_recall_10cm"] = m["proxy"]["recall_10cm"]
    r["mapping_wall_s"] = s["mapping_wall_s"]; r["mean_frame_s"] = s["mean_frame_s"]; r["peak_gpu_alloc_MB"] = s["peak_mem_alloc_MB"]
    f = f"{d}/forgetting.csv"
    if os.path.exists(f):
        F = list(csv.DictReader(open(f))); r["early_recall_10cm_final"] = float(F[-1]["early_recall_10cm"]); r["early_recall_10cm_max"] = max(float(x["early_recall_10cm"]) for x in F)
        r["early_recall_10cm_drop"] = r["early_recall_10cm_max"] - r["early_recall_10cm_final"]; r["early_precision_10cm_final"] = float(F[-1]["early_precision_10cm"])
    rows.append(r)
keys = list(dict.fromkeys(k for r in rows for k in r)); w = csv.DictWriter(open("metrics_all.csv", "w", newline=""), keys, restval="NaN"); w.writeheader(); w.writerows(rows); print(len(rows), "rows")
