#!/bin/bash
cd /home/arman/project/slam_paper/tartanground/runs/foundationvio; export PATH=$PWD/../../envs/foundationvio/bin:$PATH
flock /tmp/tg_gpu.lock python fvio_wrap.py noimu_odom P0000 --no-lc --no-imu > wrap_noimu_odom.log 2>&1
flock /tmp/tg_gpu.lock python fvio_wrap.py noimu_slam P0000 --no-imu > wrap_noimu_slam.log 2>&1
flock /tmp/tg_gpu.lock python fvio_wrap.py consumer_odom P0000_consumer --no-lc > wrap_consumer_odom.log 2>&1
flock /tmp/tg_gpu.lock python fvio_wrap.py consumer_slam P0000_consumer > wrap_consumer_slam.log 2>&1
echo ALLDONE > run_all.done
