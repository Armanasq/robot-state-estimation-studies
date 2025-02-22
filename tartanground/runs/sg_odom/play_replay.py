"""Replay the TartanGround ANYmal trajectory to SG-ODOM over ROS 2 (stand-in for `ros2 bag play`, the bag being ROS 1).
/anymal/state_estimator/anymal_state <- bag /state_estimator/anymal_state (400 Hz, fields copied verbatim)
/anymal/imu                          <- imu_{dataset,reconstructed}.npz (see prepare_imu.py)
usage (system python, ROS 2 sourced): play_replay.py <dump_dir> <dataset|reconstructed> <rate> [max_seconds]"""
import sys, time, json, numpy as np, rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu
from anymal_msgs.msg import AnymalState, Contact
from any_msgs.msg import ExtendedJointState
from builtin_interfaces.msg import Time

dump, imu_kind, rate = sys.argv[1], sys.argv[2], float(sys.argv[3])
max_s = float(sys.argv[4]) if len(sys.argv) > 4 else 1e9
b = dict(np.load(f'{dump}/bag_state.npz')); fr = json.load(open(f'{dump}/bag_frames.json')); im = dict(np.load(f'{dump}/imu_{imu_kind}.npz'))  # dict: NpzFile re-decompresses on every access
jn, cn = fr['joint_names'], fr['contact_names']

def stamp(t):
    s = int(np.floor(t)); m = Time(); m.sec = s; m.nanosec = int(round((t - s) * 1e9)); return m

def state_msg(i):
    t = b['t_stamp'][i]; m = AnymalState(); m.header.stamp = stamp(t); m.header.frame_id = 'odom'; m.state = 0
    m.pose.header = m.header; p = m.pose.pose
    p.position.x, p.position.y, p.position.z = map(float, b['pos'][i]); q = b['quat_xyzw'][i]
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = map(float, q)
    m.twist.header = m.header; m.twist.header.frame_id = 'base'
    m.twist.twist.linear.x, m.twist.twist.linear.y, m.twist.twist.linear.z = map(float, b['v_lin_base'][i])
    m.twist.twist.angular.x, m.twist.twist.angular.y, m.twist.twist.angular.z = map(float, b['v_ang_base'][i])
    j = ExtendedJointState(); j.header = m.header; j.name = list(jn)
    j.position = b['joint_pos'][i].tolist(); j.velocity = b['joint_vel'][i].tolist(); j.effort = b['joint_effort'][i].tolist(); j.acceleration = [0.0] * len(jn)
    m.joints = j
    for k, name in enumerate(cn):
        c = Contact(); c.header = m.header; c.name = name; c.state = int(b['contact_state'][i, k])
        c.wrench.force.x, c.wrench.force.y, c.wrench.force.z = map(float, b['contact_wrench'][i, k])
        c.position.x, c.position.y, c.position.z = map(float, b['contact_pos_odom'][i, k]); c.normal.z = 1.0
        m.contacts.append(c)
    return m

def imu_msg(i):
    m = Imu(); m.header.stamp = stamp(im['t'][i]); m.header.frame_id = 'base'
    m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z = map(float, im['gyro'][i])
    m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z = map(float, im['acc'][i])
    m.orientation_covariance[0] = -1.0  # orientation not provided
    return m

rclpy.init(); node = Node('tg_anymal_player')
qos = QoSProfile(depth=1000, reliability=ReliabilityPolicy.BEST_EFFORT)
ps = node.create_publisher(AnymalState, '/anymal/state_estimator/anymal_state', qos); pi = node.create_publisher(Imu, '/anymal/imu', qos)
t0 = b['t_stamp'][0]
ev = [(t, 0, i) for i, t in enumerate(b['t_stamp'])] + [(t, 1, i) for i, t in enumerate(im['t'])]
ev = sorted((e for e in ev if e[0] - t0 <= max_s), key=lambda e: (e[0], e[1]))
# IMU must not precede the first state by construction; drop IMU before the first state stamp
ev = [e for e in ev if not (e[1] == 1 and e[0] < t0)]
print(f'{len(ev)} events, imu={imu_kind}, rate={rate}', flush=True)
while ps.get_subscription_count() < 1 or pi.get_subscription_count() < 1:
    time.sleep(0.2)
time.sleep(1.0)
w0 = time.monotonic(); n = 0
for t, kind, i in ev:
    dt = w0 + (t - ev[0][0]) / rate - time.monotonic()
    if dt > 0: time.sleep(dt)
    (ps if kind == 0 else pi).publish(state_msg(i) if kind == 0 else imu_msg(i)); n += 1
print('done', n, 'wall', time.monotonic() - w0, flush=True)
time.sleep(2.0); rclpy.shutdown()
