# LAPS on TartanGround P0000 (GT LiDAR poses) - run notes

Result: ran the full sequence (589 frames, skip_frame=1, no subsampling) and produced a mesh. Tags: V = measured/observed in this run, U = unverified.

## Final commands (V)
```
python3 /home/arman/project/slam_paper/tartanground/05_laps/adapter_laps.py runs/laps/input     # 589 scans + poses.txt (387 MB)
uv venv envs/laps --python 3.10
UV_HTTP_TIMEOUT=900 uv pip install -p envs/laps/bin/python torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
UV_HTTP_TIMEOUT=900 uv pip install -p envs/laps/bin/python matplotlib open3d scikit-image tabulate pyyaml tqdm numpy-quaternion "numpy<2" scipy
cd runs/laps && flock /tmp/tg_gpu.lock timeout 840 ../../envs/laps/bin/python run_laps_snap.py $PWD/laps_tartanground.yaml 15   # main run
MESH_RES=0.05 flock /tmp/tg_gpu.lock timeout 840 ../../envs/laps/bin/python run_laps_snap.py $PWD/laps_tartanground_res05.yaml 0  # fine-mesh variant
../../envs/laps/bin/python eval_mesh.py mesh.ply metrics.json ; ... eval_mesh.py mesh_res005.ply metrics_res005.json
```
Env: torch 2.5.1+cu121, py3.10.12, as the README. Driver reports CUDA 13.0; cu121 wheel runs fine (V, torch.cuda.is_available True, run on RTX 4090 Laptop).

## Challenges, root causes, fixes
1. **Adapter YAML is invalid for LAPS (V).** `adapter_laps.py` writes a flat file (`scan_path: ...`). `utils/config.py` reads nested sections (`setting:`, `preprocess:`, `hash_grid:`, ...), so a flat file would silently fall back to defaults (empty scan_path, viz on). Fix: own nested config `laps_tartanground.yaml` (adapter and common/ untouched).
2. **Keys not settable from YAML (V, config.py):** `mesh_resolution` (0.1), `loss_type` (l2), `random_seed` (42) have no loader line. Repo is read-only, so `run_laps_snap.py` (own wrapper, imports repo code unchanged) sets `config.mesh_resolution` from env `MESH_RES`.
3. **No per-frame output in repo.** Wrapper replicates `Mapper.mapping()` and every 15 frames calls the repo's `Mesher.recon_mesh_simple()` -> `snapshots/mesh_<frame>.ply` (39 meshes, frames 14..584) for the video. Snapshot meshing cost 342 s of the 401 s run; mapping alone is ~64 s (V, MESH_RES run with no snapshots).
4. **Install:** the first `uv pip install` of torch died on uv's 30 s HTTP timeout (several other jobs were downloading torch concurrently on shared bandwidth); fixed with UV_HTTP_TIMEOUT=900 (~25 min). My first wait-monitors used `pgrep -f` on their own command line and never terminated (killed).
5. First launch used a relative config path; the wrapper does chdir to the repo -> FileNotFound. Use an absolute config path.
6. Normals are estimated by open3d in the sensor frame (data_loader.py) and not used by the SDF loss in this config (U, not traced further); no problems seen.

## Config choices (V in laps_tartanground.yaml; U whether optimal)
ncd defaults except: max_range 40 (indoor/medium), min_range 1.5, voxel 0.05, free_sample_num 5, max_sample_per_voxel 256, iters 15, truncation 0.3, viz off, verbose off. No tuning sweep was done (single configuration).

## Outputs
- `mesh.ply` (default mesh res 0.1 m; 463,573 verts / 647,264 tris; from out/ncd_20261127_111706/)
- `mesh_res005.ply` (0.05 m variant, 223 MB, 5.9 M tris), `snapshots/` progression, `run.log`, `metrics*.json`, `eval_mesh.py`
- Runtime: 589 frames, 401 s incl. snapshots; peak GPU allocated 2.68 GB (V); final meshing 13 s.

## Evaluation (V, eval_mesh.py; GT = data/proxy_gt/front_depth_gt.npy, 468,092 pts)
Mesh sampled uniformly (3 M pts), nearest-neighbour distances via KD-tree.
| metric | mesh 0.10 m | mesh 0.05 m |
|---|---|---|
| accuracy mean / median, all mesh samples | 0.583 / 0.162 m | 0.497 / 0.126 m |
| precision@5 / @10 cm (all samples) | 0.236 / 0.380 | 0.236 / 0.425 |
| accuracy mean / median, samples within 1 m of GT | 0.185 / 0.118 m | 0.158 / 0.104 m |
| precision@5 / @10 cm (within-1 m samples) | 0.282 / 0.454 | 0.271 / 0.487 |
| recall@5 / @10 cm, GT within 0.5 m of mesh | 0.657 / 0.778 (65% of GT in region) | 0.852 / 0.942 |
| F-score@10 cm (supported precision x region recall) | 0.573 | 0.642 |

Caveats (important):
- The proxy GT is front-FOV depth only, so the mesh (which covers everything LiDAR saw, including behind the robot) is penalised on "all samples" accuracy for surfaces the GT never observed. The "within 1 m of GT" numbers are the fairer accuracy but are biased optimistic (they drop far-from-GT surface). Completeness is only over GT points within 0.5 m of the mesh (region the mesh could cover); `recall_10cm_allgt` is 0.508 / 0.915 (0.1 / 0.05 m mesh).
- The GT is itself depth-derived (noise tens of mm vs LiDAR, per conventions.md) so cm-level precision has a floor; marching cubes at 0.1 m limits recall@5cm. Mesh resolution is the dominant lever, not the model (0.05 m mesh -> recall@10 cm 0.78 -> 0.94).
- Poses are GT (= proxy-GT frame), so this measures LAPS itself, not pose error.

# Follow-up: mechanism ablations, internals dumps, official-reference scoring (tags V = measured here)

## What the repo implements (V, read from third_party/LAPS)
- **Retention** = `DataManager.update_pool` ("active pooling", utils/data_manager.py): after a sliding-window drop (samples farther than max_range+truncation from the current position are discarded: the only "forgetting by design"), samples are sorted by (hash-voxel key, weight) descending and the top `max_sample_per_voxel`=256 per voxel are kept. `weight` = `sigma_dist**2 + bias_ang**2` (+ 1e-3 noise) from data_sampler.py = "expected squared supervision error" proxy (range^2/max_range^2 + (1-|cos(ray,normal)|)^2). The repo even carries the ablation as a comment: `weights = randn` ("Random weights for ablation").
- **Uncertainty-driven sampling** = `DataManager.get_batch`/`get_uncertainty`: after frame 5, per 0.3 m voxel the score `1/(sum(grad_x SDF^2)+1e-2)`; voxels above a threshold form a "uncertain" set from which 1000 of each 16384-sample batch are drawn; the rest uniform.
- **Finding (V): the sampling threshold is unreachable.** The score is bounded by 1/1e-2 = 100 but `get_batch` hard-codes `thresh = 0.98*1e3` = 980. `u_idx` is therefore always empty and the code falls to the uniform `else` branch. Measured: max pool score 100, fraction above 980 = 0.0 at every snapshot (dumps `frac_uncertain_all`). Consequence: **"sampling off" is bit-identical to LAPS as released** (`cmp` of final-snapshot meshes identical; identical vertex/triangle counts and metrics), while active sampling still costs the per-frame grid deepcopy + gradient pass (about +330 MB peak GPU, 3012 vs 2681 MB). The paper's effect is only reachable with a lower threshold (U: the intended value is unknown); I added `UNC_T` (rescales the score so the repo's own 980 test fires at UNC_T) and ran `UNC_T=50` (about 3.6% of pool samples uncertain at frame 584).

## Runs (all: same config, GT poses, SNAP=15 -> snapshots frames 14..584, 39 each; all under runs/laps/<dir>/)
| dir | change | mesh |
|---|---|---|
| laps_probe | LAPS as released (re-run under the probe wrapper; same maths as the first run, mesher batch enlarged to 2^19 for speed) | = reference |
| ablation_random | random retention AND sampling off | differs |
| ablation_retention | random retention only (sampling as released) | byte-identical to ablation_random (sampling is dead code) |
| ablation_sampling | sampling off only | byte-identical to laps_probe |
| laps_unc_T50 | extra: uncertainty sampling made reachable (thresh 50) | differs |
| seeds/{laps,T50}_s{1,2} | seed noise (config.random_seed 1,2), no snapshots | - |
Wrapper: `run_laps_probe.py cfg OUT MODE SNAP` (modes laps / random_retention / no_unc_sampling / random_both; env UNC_T, SEED); drivers `run_all_probe.sh`, `run_seeds.sh`; scoring `eval_mesh.py` (official + proxy), `forgetting_curve.py`, `make_metrics_all.py` -> `metrics_all.csv`.

## Scoring (V)
Reference = `tg_gt.reference(12.0,'lidar0')` (official global RGB cloud within 12 m of the trajectory, 2,489,582 pts). Completeness/recall over ALL reference points; accuracy/precision over mesh samples within 12 m of the trajectory (others have no reference; `*_all_samples` also stored). Proxy numbers kept under `proxy` in each metrics.json.
| run | P5 | R5 | F5 | P10 | R10 | F10 |
|---|---|---|---|---|---|---|
| LAPS (seed 42) | .621 | .475 | .538 | .767 | .585 | .664 |
| random retention + sampling off | .614 | .479 | .538 | .759 | .591 | .664 |
| random retention only | .615 | .479 | .539 | .760 | .591 | .665 |
| sampling off only (= LAPS) | .621 | .475 | .538 | .767 | .585 | .664 |
| uncertainty sampling reachable (T50, seed 42) | .633 | .493 | .554 | .782 | .613 | .687 |
| LAPS seeds 1 / 2 | F10 .650 / .680 | | | | | |
| T50 seeds 1 / 2 | F10 .765 / .679 | | | | | |
Reading (V for numbers, my inference for the rest): (1) random vs reliability-ranked retention changes F10 by 0.000-0.001, far inside the seed spread of LAPS itself (0.650-0.680); on this 59 s single-room sequence the ablation shows **no measurable benefit of the retention rule** (hypothesis "random retention lowers F10" is refuted here, not for long multi-session data). (2) Reachable uncertainty sampling: mean F10 0.710 (3 seeds) vs 0.665 for LAPS, but T50 seeds range 0.679-0.765, 3 seeds, U on significance. (3) Final accuracy median is 3.2-3.3 cm for all variants.
Forgetting curve (V, `*/forgetting.csv`, every 2nd snapshot, 600k-point subsample of the reference, "early region" = within 8 m of poses of frames 0-29): early-region precision@10cm drifts 0.77 (frame 14) -> 0.70 (frame 554) for LAPS, 0.77 -> 0.69 random retention, 0.77 -> 0.70 T50; recall in that region rises 0.29 -> 0.64 as coverage grows. Differences between variants are <= 0.02: no variant shows catastrophic forgetting on this sequence; ablation_retention/ablation_sampling forgetting.csv are copies of ablation_random / laps_probe (meshes byte-identical).

## Internals dumps (V): `<dir>/dumps/snap_<frame>.npz` for the 5 snapshot runs (39 each), world = frame-0 LiDAR frame
`pool_pos` (300000x3 float32, random subset without replacement of the pool, seeded; `pool_total` = full pool size, 0.8-12.4 M), `pool_weight` (retention score), `pool_label` (SDF target), `pool_frame` (insertion frame), `pool_unc` (per-sample score of its 0.3 m voxel, 1/(sum grad^2+1e-2), raw scale, `unc_thresh`, `frac_uncertain_all` over the full pool), `pool_frame_hist` (full-pool samples per insertion frame), `robot_pos`, `heading` (horizontal, LiDAR +y), `slice_h_sdf` (301x301, 0.1 m, z = sensor height, origin `slice_h_origin`, index [ix,iy]), `slice_v_sdf` (301x151, along heading +-15 m, z +-7.5 m about the sensor; `slice_v_origin`, `slice_v_axes` = [heading, up]; index [along, up]), NaN where fewer than 8 hash corners are mapped. Per-frame csv `frames.csv`: wall_s, torch.cuda.memory_allocated MB, per-frame max_memory_allocated MB, pool_size, snapshot time/peak.
Not dumped / caveats: pool arrays are a 300k subset (full pool 12 M x several fields x 39 snapshots x 5 runs would be about 50 GB); only the frame histogram is full. Seed runs have no dumps. SDF slices are the network output (mask = 8 mapped corners), not clipped to the truncation band.

## Runtime / GPU (V but contaminated)
Peak torch memory allocated (training frames): 3012 MB LAPS, 2680-3011 MB ablations; sampling-off variants 2681 MB, others about 3010 MB. Wall times (mapping only, excluding snapshots) 176-426 s depend mostly on other jobs sharing the GPU/CPU (load average 20-40; identical computations ran 288 s vs 426 s); the first clean run took 64 s. Do not use these as a speed comparison. The first probe attempt exceeded the 15-min cap at 3 s/frame because of the repo's 16384-point mesher query batches under CPU load; the wrapper enlarges `config.batch_size` to 2^19 only while meshing (same maths, 10x faster).

Note: `metrics.json` / `metrics_res005.json` were re-scored with the new eval_mesh.py and are now nested {official, proxy}; the proxy-only table above ("Evaluation") stays valid under `proxy`. Official numbers for the first run (0.1 m mesh): accuracy median 3.2 cm, P5 .621, R5 .475, P10 .767, R10 .585, F10 .664; 0.05 m mesh: P10 .853, R10 .772, F10 .810.
