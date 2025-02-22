#!/bin/bash
# sequential E2/ablation runs, each under the shared GPU lock (<15 min each)
cd /home/arman/project/slam_paper/tartanground/runs/scarf_slam; mkdir -p e
export SCARF_DA3_DIR=/home/arman/project/slam_paper/tartanground/envs/hf_models/DA3-BASE HF_HUB_OFFLINE=1
PY=../../envs/scarf_slam/bin/python
run() { name=$1; poses=$2; cfg=$3; [ -f e/$name/run_stats.json ] && return
  mkdir -p e/$name; SCARF_DUMP_DIR=$PWD/e/$name flock /tmp/tg_gpu.lock timeout 880 $PY run_scarf.py --slam_folder e/$name --image_folder input/images --poses $poses --config $cfg > e/$name/run.log 2>&1
  $PY eval_scarf.py e/$name/recon/gt e/$name/metrics.json $poses > e/$name/eval.log 2>&1; }
run gt_main input/poses_tum.txt config.yaml
run gt_no_submap_scale input/poses_tum.txt config_ablate_submap_scale.yaml
run gt_no_scale_opt input/poses_tum.txt config_ablate_all_scale.yaml
run kiss input/poses_kiss.txt config.yaml
run pert_0.1m_1deg input/poses_pert01.txt config.yaml
run pert_0.3m_3deg input/poses_pert03.txt config.yaml
echo ALL_DONE > e/ALL_DONE
