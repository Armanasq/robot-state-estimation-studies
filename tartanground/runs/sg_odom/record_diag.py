"""Record /legged_estimator/anymal_contact_diagnostics (+ /legged_estimator/odom) to CSV until SIGINT.
usage: record_diag.py <out_prefix>"""
import sys, signal, csv, rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from legged_estimator_msgs.msg import AnymalContactDiagnostics
pre = sys.argv[1]
rclpy.init(); n = Node('diag_recorder')
fd = open(pre + '_diag.csv', 'w', newline=''); wd = csv.writer(fd)
wd.writerow(['t'] + [f'{k}_{f}' for f in ('fl', 'fr', 'hl', 'hr') for k in ('grf_z_est', 'est_valid', 'classified', 'wrench_z_meas', 'state_meas')])
fo = open(pre + '_odom.csv', 'w', newline=''); wo = csv.writer(fo); wo.writerow(['t', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw'])
def cd(m):
    row = [m.header.stamp.sec + m.header.stamp.nanosec * 1e-9]
    for f in sorted(m.feet, key=lambda f: f.foot_index):
        row += [f.estimated_grf_z, int(f.has_estimated_grf), int(f.classified_contact), f.measured_wrench_z, f.measured_contact_state]
    wd.writerow(row)
def co(m):
    p, q = m.pose.pose.position, m.pose.pose.orientation
    wo.writerow([m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, p.x, p.y, p.z, q.x, q.y, q.z, q.w])
n.create_subscription(AnymalContactDiagnostics, '/legged_estimator/anymal_contact_diagnostics', cd, 10000)
n.create_subscription(Odometry, '/legged_estimator/odom', co, 10000)
signal.signal(signal.SIGINT, lambda *a: rclpy.shutdown())
try: rclpy.spin(n)
except Exception: pass
fd.close(); fo.close()
