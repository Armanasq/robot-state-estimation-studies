#!/bin/bash
# seed-noise check: no snapshots/dumps (SNAP=1e9), seeds 1,2 for LAPS (thresh 980 = effectively uniform sampling) and uncertainty-sampling-active (UNC_T=50)
cd /home/arman/project/slam_paper/tartanground/runs/laps; Y=$PWD/laps_probe.yaml; mkdir -p seeds
for s in 1 2; do for v in laps:980 T50:50; do name=${v%%:*}_s$s; t=${v##*:}
  SEED=$s UNC_T=$t OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 flock /tmp/tg_gpu.lock timeout 880 ../../envs/laps/bin/python run_laps_probe.py $Y $PWD/seeds/$name laps 1000000000 > seeds/$name.log 2>&1
  OMP_NUM_THREADS=8 ../../envs/laps/bin/python eval_mesh.py seeds/$name/mesh.ply seeds/$name/metrics.json > /dev/null 2>&1; echo done $name; done; done
