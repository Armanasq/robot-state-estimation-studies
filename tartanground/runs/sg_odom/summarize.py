"""Table of metrics.json over out/*: usage summarize.py <tag>... -> results.md"""
import sys, json
from pathlib import Path
here = Path(__file__).parent; rows = []
for tag in sys.argv[1:]:
    m = json.load(open(here / 'out' / tag / 'metrics.json')); cpu = ''
    c = here / 'out' / tag / 'cpu.txt'
    if c.exists():
        u, s = map(int, c.read_text().split(':')[1].split()); cpu = f'{(u + s) / 100:.1f}'
    nm = m.get('node_metrics', {})
    rows.append(f"| {tag} | {m['ate_se3']['rmse']:.2f} | {m['ate_yaw4dof']['rmse']:.2f} | {m['final_drift_se3_m']:.2f} | {m['rpe_1s_trans_m']['rmse']:.3f} | {m['rpe_1s_rot_deg']['rmse']:.2f} | {m['rpe_5s_trans_m']['rmse']:.3f} | {m['rpe_5s_rot_deg']['rmse']:.2f} | {m['est_path_m']:.1f}/{m['gt_path_m']:.1f} | {m['n_touchdown_contact']}+{m['n_periodic_contact']} | {m['update_rate_hz']:.1f} | {cpu} |")
hdr = "| run | ATE SE3 rmse [m] | ATE 4-DoF [m] | final err [m] | RPE 1 s t [m] | RPE 1 s r [deg] | RPE 5 s t [m] | RPE 5 s r [deg] | path est/GT [m] | updates touchdown+timeout | update rate [Hz] | node CPU [s] |\n|---|---|---|---|---|---|---|---|---|---|---|---|"
out = hdr + "\n" + "\n".join(rows); print(out); (here / 'results.md').write_text(out + "\n")
