#!/bin/bash
set -m  # job control: background jobs keep default SIGINT (non-interactive shells would set SIG_IGN, and the node would not flush its CSVs)
# usage: run_one.sh <tag> <state|stability_gate> <dataset|reconstructed> <rate> [max_seconds]

TAG=$1; CLS=$2; IMU=$3; RATE=$4; MAXS=${5:-1e9}
H=/home/arman/project/slam_paper/tartanground; R=$H/runs/sg_odom; OUT=$R/out/$TAG; rm -rf $OUT; mkdir -p $OUT
source $H/third_party/sg_odom_ws/env.sh
export ROS_DOMAIN_ID=$((60 + RANDOM % 30)) ROS_LOCALHOST_ONLY=1
cd $OUT
$H/third_party/sg_odom_ws/install/gtsam_legged_replay_example/lib/gtsam_legged_replay_example/LeggedEstimatorRos2Node --ros-args --params-file $R/params_anymal_tg.yaml \
    -p robot.type:=anymal -p estimator.output_dir:=$OUT -p topics.odom_prefix:=/legged_estimator \
    -p conversion.anymal_contact_classifier:=$CLS ${EXTRA:-} > node.log 2>&1 &
LP=$!
python3 $R/record_diag.py $OUT/rec > rec.log 2>&1 &
RP=$!
sleep 6
python3 $R/play_replay.py $R/dump $IMU $RATE $MAXS > play.log 2>&1
sleep 3
echo "node cpu ticks (utime stime, 100/s): $(awk '{print $14, $15}' /proc/$LP/stat)" >> $OUT/cpu.txt
kill -INT $RP $LP; for i in 1 2 3 4 5 6 7 8 9 10; do sleep 1; kill -0 $LP 2>/dev/null || break; done
kill -TERM $LP $RP 2>/dev/null; wait $LP; echo "node exit code $?" >> node.log
echo "finished $TAG"; ls $OUT
