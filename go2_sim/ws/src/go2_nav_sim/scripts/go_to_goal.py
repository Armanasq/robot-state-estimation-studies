#!/usr/bin/env python3
"""Send the Go2 from A to B with Nav2 and report the result against simulator ground truth.
usage: go_to_goal.py [x y yaw]   (map frame; default = marker B)"""
import math, sys, time
import rclpy
from geometry_msgs.msg import PoseStamped
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult
from nav_msgs.msg import Odometry

A, B = (-4.5, -3.5), (4.0, 3.0)                        # == make_arena.py


def main():
    rclpy.init()
    gx, gy, gyaw = (float(v) for v in sys.argv[1:4]) if len(sys.argv) >= 4 else (*B, math.atan2(B[1] - A[1], B[0] - A[0]))
    nav = BasicNavigator()
    nav.set_parameters([rclpy.parameter.Parameter('use_sim_time', rclpy.Parameter.Type.BOOL, True)])
    gt = {}
    nav.create_subscription(Odometry, '/odom_gt', lambda m: gt.update(x=m.pose.pose.position.x + A[0], y=m.pose.pose.position.y + A[1]), 10)
    nav.waitUntilNav2Active(localizer='amcl')
    goal = PoseStamped(); goal.header.frame_id = 'map'; goal.header.stamp = nav.get_clock().now().to_msg()
    goal.pose.position.x, goal.pose.position.y = gx, gy
    goal.pose.orientation.z, goal.pose.orientation.w = math.sin(gyaw / 2), math.cos(gyaw / 2)
    nav.get_logger().info(f'goal -> ({gx:.2f}, {gy:.2f}, yaw {gyaw:.2f})')
    t0 = nav.get_clock().now(); nav.goToPose(goal); last = 0.0
    while not nav.isTaskComplete():
        rclpy.spin_once(nav, timeout_sec=0.2)
        fb = nav.getFeedback()
        if fb and time.time() - last > 5:
            last = time.time(); nav.get_logger().info(f'distance remaining {fb.distance_remaining:.2f} m, recoveries {fb.number_of_recoveries}')
    res = nav.getResult(); dt = (nav.get_clock().now() - t0).nanoseconds / 1e9
    for _ in range(10): rclpy.spin_once(nav, timeout_sec=0.1)
    err = math.hypot(gt['x'] - gx, gt['y'] - gy) if gt else float('nan')
    print(f'RESULT {res.name}  sim_time {dt:.1f} s  ground-truth final error {err:.2f} m  final pos ({gt.get("x", 0):.2f}, {gt.get("y", 0):.2f})')
    sys.exit(0 if res == TaskResult.SUCCEEDED else 1)


if __name__ == '__main__':
    main()
