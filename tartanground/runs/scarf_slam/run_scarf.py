"""Runner for ScaRF-SLAM file mode (does not modify the repo). Differences from `python run_mapping.py ...`:
 - DA3 source from the local FoundationVIO copy via sys.path (no pip install of depth_anything_3); pycolmap stubbed (only used by the COLMAP exporter)
 - DepthAnything3.from_pretrained('depth-anything/DA3NESTED-GIANT-LARGE') redirected to the model dir in $SCARF_DA3_DIR (hub id is hard-coded in mapping_app.py)
 - measurement hooks (monkeypatches, no change to the algorithm): wall time + torch.cuda.max_memory_allocated -> run_stats.json;
   per-keyframe DA3 predicted depth (float16) -> $SCARF_DUMP_DIR/depth/*.npz; per-keyframe frame-scale; per-submap world clouds before (scale=1) / after (final scale)
   the submap scale correction -> $SCARF_DUMP_DIR/submaps.npz; save_graph disabled (1.5 GB, not needed).
Usage: SCARF_DA3_DIR=<dir> SCARF_DUMP_DIR=<dir> python run_scarf.py --slam_folder ... --image_folder ... --poses ... --config ..."""
import os, sys, types, time, json
REPO = "/home/arman/project/slam_paper/tartanground/third_party/ScaRF-SLAM"
sys.path[:0] = [REPO, "/home/arman/project/slam_paper/tartanground/third_party/FoundationVIO/models/depth-anything-3/src"]
sys.modules.setdefault("pycolmap", types.ModuleType("pycolmap"))
import numpy as np, torch
from depth_anything_3.api import DepthAnything3
_orig = DepthAnything3.from_pretrained.__func__
def _fp(cls, name, *a, **k):
    d = os.environ.get("SCARF_DA3_DIR"); print(f"[run_scarf] from_pretrained({name!r}) -> {d or name}")
    return _orig(cls, d or name, *a, **k)
DepthAnything3.from_pretrained = classmethod(_fp)
import scarf_slam.mapping_app as MA

DUMP = os.environ.get("SCARF_DUMP_DIR"); SUB_STRIDE = int(os.environ.get("SCARF_SUBMAP_STRIDE", "8"))
raw_depth, frame_scales, _cur = {}, {}, []
_do = MA.depthanything_insta.do_processing
def do_processing(app, ts_sub, *a, **k):                        # raw DA3 output (depth aligned to the input-pose scale by DA3, before any ScaRF scale)
    out = _do(app, ts_sub, *a, **k); P = out[0]
    for i, key in enumerate(ts_sub):
        if key not in raw_depth:
            raw_depth[key] = dict(depth=np.asarray(P.depth[i], np.float16), conf=np.asarray(P.conf[i], np.float16), K=np.asarray(P.intrinsics[i], np.float32),
                                  sky=None if getattr(P, "sky", None) is None else np.asarray(P.sky[i], bool))
    return out
MA.depthanything_insta.do_processing = do_processing
_ofs = MA.gtsam_optimization.optimize_frame_scales_gtsam
def ofs(*a, **k):
    s = _ofs(*a, **k)
    for key, v in zip(_cur, np.asarray(s).ravel()): frame_scales.setdefault(key, []).append(float(v))
    return s
MA.gtsam_optimization.optimize_frame_scales_gtsam = ofs
_os = MA.ScaRFSLAM.optimize_submap
def optimize_submap(self, est_poses_sub, predictions):
    _cur[:] = [f"{p[0].sec:010d}_{p[0].nsec:09d}" for p in est_poses_sub]
    return _os(self, est_poses_sub, predictions)
MA.ScaRFSLAM.optimize_submap = optimize_submap
MA.ScaRFSLAM.save_graph = lambda self, *a, **k: None

def dump_submaps(self):
    keys = sorted(self.submaps); B, A, C, S, ID = [], [], [], [], []
    for n, k in enumerate(keys):
        sm = self.submaps[k]; s_final = sm.scale; sm.scale = 1.0
        pb, col = self._submap_to_world_pointcloud(sm); sm.scale = s_final; pa, _ = self._submap_to_world_pointcloud(sm)
        sel = slice(None, None, SUB_STRIDE); B.append(pb[sel, :3]); A.append(pa[sel, :3]); C.append(col[sel]); S.append(s_final); ID.append(np.full(len(pb[sel]), n, np.int32))
    np.savez_compressed(os.path.join(DUMP, "submaps.npz"), pts_before=np.concatenate(B), pts_after=np.concatenate(A), colors=np.concatenate(C), submap_idx=np.concatenate(ID),
                        submap_keys=np.array(keys), scales=np.array(S, np.float64), stride=SUB_STRIDE)
_sp = MA.ScaRFSLAM.save_per_frame_local_pointclouds
def save_pf(self, out):
    if DUMP: dump_submaps(self)
    return _sp(self, out)
MA.ScaRFSLAM.save_per_frame_local_pointclouds = save_pf

_outer = MA.ScaRFSLAM.do_processing_outer
def outer(self):
    torch.cuda.reset_peak_memory_stats(); t0 = time.perf_counter()
    try: _outer(self)
    finally:
        st = dict(run_time_s=time.perf_counter() - t0, peak_gpu_allocated_mib=torch.cuda.max_memory_allocated() / 2**20, peak_gpu_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                  **{a: float(getattr(self, a)) for a in ("model_inference_time", "feature_match_time", "frame_scale_opt_time", "submap_scale_opt_time", "fuse_pts_time") if hasattr(self, a)},
                  n_submaps=len(self.submaps), submap_scales={k: v.scale for k, v in self.submaps.items()}, config=self.config_filename)
        json.dump(st, open(os.path.join(self.slam_folder, "run_stats.json"), "w"), indent=1)
        if DUMP:
            os.makedirs(os.path.join(DUMP, "depth"), exist_ok=True)
            for key, d in raw_depth.items():
                sec, nsec = key.split("_"); np.savez_compressed(os.path.join(DUMP, "depth", f"depth_{key}.npz"), t=int(sec) + int(nsec) * 1e-9, key=key, frame_scale=np.array(frame_scales.get(key, [])), **{k: v for k, v in d.items() if v is not None})
MA.ScaRFSLAM.do_processing_outer = outer
MA.main()
