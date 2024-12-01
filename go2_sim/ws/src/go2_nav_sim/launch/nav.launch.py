"""Nav2 (map_server + AMCL + planner + RPP controller + BT) on the arena map. Start sim.launch.py first."""
import os
from ament_index_python.packages import get_package_share_directory as share
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource


def generate_launch_description():
    me = share('go2_nav_sim')
    return LaunchDescription([IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(share('nav2_bringup'), 'launch/bringup_launch.py')),
        launch_arguments={'map': os.path.join(me, 'maps/arena.yaml'), 'params_file': os.path.join(me, 'config/nav2_params.yaml'),
                          'use_sim_time': 'true', 'autostart': 'true', 'use_composition': 'False'}.items())])
