"""Instrumented FoundationVIO run (repo code unmodified; monkeypatches only record).
usage: python fvio_wrap.py <name> <sequence_dir_name> [--no-lc] [--no-imu]
Runs in ablation/<name>/ and writes there: results/P0000*/<ts>/ (repo outputs), graph_events.csv, imu_factors.csv, lc_events.csv,
scale_over_time.csv, before_after/batch_XXXX.npz (raw model cloud in model units BEFORE scale/IMU fusion vs metric world cloud AFTER), run_info.json."""
import sys, os, time, json, argparse
from pathlib import Path
import numpy as np, pandas as pd, torch, yaml
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("seq"); ap.add_argument("--no-lc", action="store_true"); ap.add_argument("--no-imu", action="store_true")
ap.add_argument("--snap", default="0,6,12,18,24,30")
a = ap.parse_args()
out = HERE / "ablation" / a.name; out.mkdir(parents=True, exist_ok=True); os.chdir(out)
from foundation_vio.run import set_key
from foundation_vio.io.load import load_yaml
from foundation_vio.app import FoundationVIO
from foundation_vio.graph.graph import Graph
from foundation_vio.math.matrix import get_base_idx, transform_cloud_by_pose
from gtsam.symbol_shorthand import S, X

cfg = load_yaml(HERE / "p0000.yaml"); seqs = cfg.pop("sequences"); [set_key(cfg, k, v) for k, v in seqs["P0000"].items()]
set_key(cfg, "sequence.sequence_name", a.seq)
if a.no_lc: set_key(cfg, "loop_closure.enabled", False)
if a.no_imu: set_key(cfg, "imu.use_imu", False)

cur = {"b": 0}; counts = {}; imu_rows = []; lc_rows = []; scale_rows = {}
def bump(key, n=1): counts.setdefault(cur["b"], {}).setdefault(key, 0); counts[cur["b"]][key] += n
def wrap_graph(meth, key, cond=None):
    orig = getattr(Graph, meth)
    def f(self, *args, **kw):
        if cond is None or cond(args, kw): bump(key)
        return orig(self, *args, **kw)
    setattr(Graph, meth, f)
wrap_graph("add_imu_factor", "n_imu")
wrap_graph("add_vel_factor", "n_vel_fallback")
wrap_graph("add_scale_pose_factor", "n_visual_scale_pose", lambda a_, k: k.get("target_graph") is None)   # GFM relative pose x scale node
wrap_graph("add_scale_factor", "n_scale_scale")
for m in ("add_pose_prior", "add_vel_prior", "add_bias_prior", "add_scale_prior"): wrap_graph(m, "n_prior")

class W(FoundationVIO):
    def _imu_segment(self, p, c):
        seg = super()._imu_segment(p, c); imu_rows.append((cur["b"], p * 1e-9, c * 1e-9, len(seg))); return seg
    def _estimate_scale(self, state, submap):
        r = super()._estimate_scale(state, submap); scale_rows[state.batch_id] = dict(irls_rel_scale=r); return r
    def _update_isam(self, state):
        res = super()._update_isam(state); b = state.batch_id
        sid = get_base_idx(b, self.batch_size, self.batch_overlap)[1]
        scale_rows.setdefault(b, {})["online_b2m_scale"] = float(np.exp(res.atDouble(S(sid)))); scale_rows[b]["accum_scale_ratio"] = state.accum_scale_ratio
        return res
    def _add_loop_closure(self, lc_submap, match, query_id, match_id, results, isam):
        ok = super()._add_loop_closure(lc_submap, match, query_id, match_id, results, isam)
        lc_rows.append(dict(batch=cur["b"], query_img=query_id, match_img=match_id, t_query=self.t_ns[query_id] * 1e-9, t_match=self.t_ns[match_id] * 1e-9, applied=bool(ok))); bump("n_lc_scale_pose"); return ok
    def iterate(self, state):
        cur["b"] = state.batch_id; return super().iterate(state)
    def optimize(self, state):
        final = super().optimize(state)
        snaps = [int(x) for x in a.snap.split(",")]; (out / "before_after").mkdir(exist_ok=True)
        for b in snaps:
            m = self.global_map.submaps.get(b)
            if m is None: continue
            sp = m.points is None
            if sp: m.reload()                      # raw points, scale not applied yet (set_optimised runs in save_data)
            first, sid = get_base_idx(b, self.batch_size, self.batch_overlap)
            sc = float(np.exp(final.atDouble(S(sid)))); Tw = final.atPose3(X(first)).matrix()
            sel = np.where(m.confs > 0)[0][::10]
            raw = m.points[sel].copy(); fr = (sel // (m.H * m.W)).astype(np.int16)
            after = transform_cloud_by_pose(raw / sc, Tw)
            n = len(m.T_local_bodies)
            Tfused = np.stack([final.atPose3(X(first + i)).matrix() for i in range(n)])
            np.savez_compressed(out / "before_after" / f"batch_{b:04d}.npz", raw_model_units=raw.astype(np.float32), after_world_m=after.astype(np.float32), frame_idx=fr, colors=m.colors[sel],
                                T_local_bodies_model_units=m.T_local_bodies.copy(), T_world_body_fused=Tfused, scale_model_units_per_m=sc, t_ns=np.array(m.t_ns))
            if sp: m.release_points()
        return final

tr = time.perf_counter(); torch.cuda.reset_peak_memory_stats()
app = W(cfg); app.load(); state, total = app.prep_iterate(); t0 = time.perf_counter()
while state.batch_id < total and app.iterate(state) is not None: pass
state.pbar.close(); loop_s = time.perf_counter() - t0
final = app.optimize(state); opt_s = time.perf_counter() - t0 - loop_s
app.save_data(final); total_s = time.perf_counter() - tr
info = dict(name=a.name, seq=a.seq, use_imu=not a.no_imu, loop_closure=not a.no_lc, result_path=str(app.result_path.resolve()), loop_s=loop_s, optimize_s=opt_s, total_wall_s=total_s,
            gpu_peak_alloc_MB=torch.cuda.max_memory_allocated() / 2**20, gpu_peak_reserved_MB=torch.cuda.max_memory_reserved() / 2**20, n_batches=state.batch_id)
json.dump(info, open("run_info.json", "w"), indent=1)

# tables
rows = []
for b in range(state.batch_id):
    m = app.global_map.submaps[b]; c = counts.get(b, {}); first, sid = get_base_idx(b, app.batch_size, app.batch_overlap)
    rows.append(dict(batch=b, first_img=first, last_img=first + app.batch_size - 1, t_start=m.t_ns[0] * 1e-9, t_end=m.t_ns[-1] * 1e-9, n_imu_factors=c.get("n_imu", 0), n_visual_factors=c.get("n_visual_scale_pose", 0),
                     n_scale_scale_factors=c.get("n_scale_scale", 0), n_prior_factors=c.get("n_prior", 0), n_vel_fallback_factors=c.get("n_vel_fallback", 0), n_loop_closure_factors=c.get("n_lc_scale_pose", 0),
                     loop_closure_pairs=";".join(f"{r['query_img']}-{r['match_img']}" for r in lc_rows if r["batch"] == b)))
pd.DataFrame(rows).to_csv("graph_events.csv", index=False)
pd.DataFrame(imu_rows, columns=["batch", "t_prev", "t_curr", "n_imu_samples"]).to_csv("imu_factors.csv", index=False)
pd.DataFrame(lc_rows).to_csv("lc_events.csv", index=False)
sc = app.global_map.scales(); so = []
for b in range(state.batch_id):
    m = app.global_map.submaps[b]; first = get_base_idx(b, app.batch_size, app.batch_overlap)[0]
    so.append(dict(batch=b, first_img=first, last_img=first + app.batch_size - 1, t_start=m.t_ns[0] * 1e-9, t_end=m.t_ns[-1] * 1e-9, final_b2m_scale=m.scale, **scale_rows.get(b, {}),
                   model_rel_trans_model_units=float(sc.opt_rel_trans.iloc[b] * m.scale), fused_rel_trans_m=float(sc.opt_rel_trans.iloc[b])))
pd.DataFrame(so).to_csv("scale_over_time.csv", index=False)
print("DONE", json.dumps(info))
