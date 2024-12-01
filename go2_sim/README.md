# go2_sim: Unitree Go2 point-to-point navigation in ROS 2 Humble (Gazebo Classic + CHAMP + Nav2)

**Simulation only** (no robot hardware). A Unitree Go2 walks with the CHAMP gait controller in a generated Gazebo arena
and navigates from marker A to marker B with Nav2 (map server, AMCL on a 2D LiDAR, planner, RPP controller,
behaviour tree).

![Go2 A to B](../media/go2_sim.gif)

Full run (overview + chase camera, 70 s): [`../media/go2_A_to_B.mp4`](../media/go2_A_to_B.mp4)

## Result (run of 2026-11-27, `logs/go_to_goal_2026-11-27.log`)
A (-4.5, -3.5) -> B (4.0, 3.0): **SUCCEEDED**, 54.5 s sim time, 0 recoveries, final ground-truth position error 0.30 m.
An earlier run in the first arena layout succeeded in 82.6 s with 6 recoveries; one run failed because a 0.85 m gap
was too narrow for the 0.33 m-radius footprint (fixed by widening the gap and tuning inflation).

## State estimation in this setup (read before reusing)
- CHAMP's `state_estimation_node` and its `base_to_footprint_ekf` (robot_localization) run as upstream.
- CHAMP's leg odometry is **not usable in Gazebo** here: foot contacts are disabled upstream, and it reported 0.55 m
  for 3.2 m travelled. `odom -> base_footprint` therefore comes from simulator ground truth (`scripts/gt_odom.py`,
  enabled by the `gt_odom` launch argument added in the upstream patch). AMCL localisation and planning are real;
  the odometry is not. A real robot needs its own legged state estimator (for example contact-gated leg-inertial
  odometry, see `../tartanground/07_sg_odom`).

## Package `ws/src/go2_nav_sim` (own code)
| path | purpose |
|---|---|
| `launch/sim.launch.py` | Gazebo + Go2 (CHAMP bringup with `gt_odom:=true`) + `gt_odom.py`; `headless:=True` by default |
| `launch/nav.launch.py` | Nav2 bringup on `maps/arena.yaml` with `config/nav2_params.yaml` |
| `urdf/go2_nav.xacro` | Go2 description + 2D LiDAR + chase camera |
| `scripts/make_arena.py` | generates `worlds/arena.world` and `maps/arena.{pgm,yaml}` from one obstacle list |
| `scripts/make_nav2_params.py` | stock Humble Nav2 parameters + the deltas used here |
| `scripts/go_to_goal.py` | sends A -> B through the Nav2 simple commander, prints `RESULT` |
| `scripts/record_video.py` | records the spectator and chase cameras to MP4, paced by sim time |
| `scripts/gt_odom.py` | simulator ground truth -> `/odom` and TF `odom -> base_footprint` |

## Build and run
Upstream robot packages: [anujjain-dev/unitree-go2-ros2](https://github.com/anujjain-dev/unitree-go2-ros2) (branch
`humble`, commit `fdac259`), with [`../third_party_patches/unitree-go2-ros2-fdac259.patch`](../third_party_patches/unitree-go2-ros2-fdac259.patch)
applied (2 launch files: controller spawner fix and the `gt_odom` argument).
```bash
mkdir -p ws/src && cd ws/src
git clone -b humble https://github.com/anujjain-dev/unitree-go2-ros2 && (cd unitree-go2-ros2 && git checkout fdac259 && git apply ../../../../third_party_patches/unitree-go2-ros2-fdac259.patch)
cd .. && colcon build --symlink-install && cd ..
source env.sh
ros2 launch go2_nav_sim sim.launch.py        # terminal 1
ros2 launch go2_nav_sim nav.launch.py        # terminal 2
python3 ws/src/go2_nav_sim/scripts/go_to_goal.py
bash stop.sh                                 # stops every process started from this workspace
```
`env.sh` also expects the `gazebo_ros` sensor plugins (`ros-humble-gazebo-plugins`); if they are not installed
system-wide it looks for them unpacked under `overlay/root` (not committed).

## Gotchas found
1. Without `ros-humble-gazebo-plugins` the camera/ray/IMU plugins are silently absent: the sensors exist in Gazebo but nothing reaches ROS.
2. Upstream launch calls `ros2 control load_controller`, which needs `ros2controlcli`; patched to `controller_manager/spawner`.
3. CHAMP keeps walking on the last `cmd_vel` (no timeout); always publish zero to stop.
4. `gui:=false` does not stop gzclient upstream; use `headless:=True`.

Not done: SLAM instead of a prebuilt map, uneven terrain, real hardware.
