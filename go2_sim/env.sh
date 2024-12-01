# source me: ROS 2 Humble + go2 workspace, system python (venv breaks rosidl/empy)
unset VIRTUAL_ENV; export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '/.venv/' | paste -sd:)
source /opt/ros/humble/setup.bash
source "$(dirname "${BASH_SOURCE[0]}")/ws/install/setup.bash"
export ROS_DOMAIN_ID=42 ROS_LOCALHOST_ONLY=1   # isolate from other robots on the LAN
export GAZEBO_MODEL_DATABASE_URI=""            # no online model fetch (hangs when offline/slow)
# gazebo_ros sensor plugins (camera/ray/imu/p3d) are not installed system-wide and there is no sudo:
# unpacked locally from ros-humble-gazebo-plugins + camera-info-manager + camera-calibration-parsers (see overlay/README)
_OV="$(dirname "${BASH_SOURCE[0]}")/overlay/root/opt/ros/humble/lib"
export GAZEBO_PLUGIN_PATH="$(readlink -f "$_OV"):${GAZEBO_PLUGIN_PATH}"
export LD_LIBRARY_PATH="$(readlink -f "$_OV"):/usr/lib/x86_64-linux-gnu/gazebo-11/plugins:${LD_LIBRARY_PATH}"
# render Gazebo cameras on the NVIDIA GPU (default GL is the Intel iGPU: ~5 fps for two 720p cameras)
export __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia
