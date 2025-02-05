#!/bin/bash
# sequential, each under the GPU lock and <15 min
cd /home/arman/project/slam_paper/tartanground/runs/laps
Y=$PWD/laps_probe.yaml; sed 's/save_log_pool: True/save_log_pool: False/; s#/runs/laps/out"#/runs/laps/out_probe"#' laps_tartanground.yaml > $Y
run() { name=$1; mode=$2; shift 2; env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 "$@" flock /tmp/tg_gpu.lock timeout 880 ../../envs/laps/bin/python run_laps_probe.py $Y $PWD/$name $mode 15 > $name.log 2>&1
  [ -f $name/mesh.ply ] && ../../envs/laps/bin/python eval_mesh.py $name/mesh.ply $name/metrics.json > /dev/null 2>&1; echo done $name; }
run laps_probe laps X=1
run ablation_random random_both X=1
run ablation_retention random_retention X=1
run ablation_sampling no_unc_sampling X=1
run laps_unc_T50 laps UNC_T=50
