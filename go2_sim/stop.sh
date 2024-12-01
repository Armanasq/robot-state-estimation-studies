#!/bin/bash
# stop every sim process started from this workspace
for pat in gt_odom.py 'ros2 launch' gzserver gzclient champ_ quadruped_controller state_estimation robot_state_publisher ekf_node controller_manager/spawner 'lifecycle_manager|nav2_|bt_navigator|planner_server|controller_server|behavior_server|slam_toolbox|map_server|amcl|smoother_server|waypoint_follower|velocity_smoother|rviz2|record_video|goto_goal'; do
  pkill -f -- "$pat" 2>/dev/null
done; sleep 2; pkill -9 -f 'gzserver|gzclient' 2>/dev/null; true
