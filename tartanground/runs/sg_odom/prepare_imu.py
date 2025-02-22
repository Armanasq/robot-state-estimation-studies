"""Build the two IMU streams (ANYmal base frame FLU, specific force, stamps on the bag clock) fed to SG-ODOM as /anymal/imu.
 dataset       : imu.zip gyro/acc (100 Hz, FRD body) -> FLU via diag(1,-1,-1); stamp = imu_time + OFFSET
 reconstructed : from the 400 Hz AnymalState (twist.angular; specific force = R^T (a_odom + g), a_odom = d/dt of twist.linear rotated to odom)
usage: prepare_imu.py <imu_dir> <bag_state.npz> <out_dir>"""
import sys, numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation as R
imu_dir, bag, out = Path(sys.argv[1]), np.load(sys.argv[2]), Path(sys.argv[3])
OFFSET = 16.92  # s, fitted: IMU clock (starts 0) -> bag header-stamp clock (position + gyro-z cross-correlation, see NOTES.md)
it = np.load(imu_dir / 'imu_time.npy'); gyro = np.load(imu_dir / 'gyro.npy'); acc = np.load(imu_dir / 'acc.npy')
flip = np.array([1, -1, -1.0])
np.savez(out / 'imu_dataset.npz', t=it + OFFSET, gyro=gyro * flip, acc=acc * flip)
ts = bag['t_stamp']; r = R.from_quat(bag['quat_xyzw'])
v_odom = r.apply(bag['v_lin_base'])
w = 3; k = np.ones(w) / w
vs = np.stack([np.convolve(v_odom[:, i], k, mode='same') for i in range(3)], 1)
a_odom = np.gradient(vs, ts, axis=0)
f = r.inv().apply(a_odom + np.array([0, 0, 9.81]))
np.savez(out / 'imu_reconstructed.npz', t=ts, gyro=bag['v_ang_base'], acc=f)
print('dataset', len(it), 'reconstructed', len(ts), 'f mean', f.mean(0))
