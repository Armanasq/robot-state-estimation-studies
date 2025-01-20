"""TartanGround geometry, with every convention MEASURED in 00_data_audit (not assumed).
Pose files: per frame  x y z qx qy qz qw  =  T_world_body of the camera rig, body axes NED-style: x forward, y right, z down.
  - LiDAR frame  : x right, y forward, z up  = C0 @ body          (depth<->LiDAR NN 25 mm median; KISS-ICP rotation error 2.6 deg median)
  - Camera optical frame (x right, y down, z forward) = R_CB @ body, R_CB = R_CAM_LIDAR @ C0 = [[0,1,0],[0,0,1],[1,0,0]]
  - LiDAR and camera share the origin (no measurable offset); rcam is +0.25 m along body y from lcam.
"""
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from tg_data import R_CAM_LIDAR, K, FX, FY, CX, CY

C0 = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1.0]])      # body -> LiDAR axes
R_CB = R_CAM_LIDAR @ C0                                   # body -> camera optical axes
G_NED = np.array([0, 0, 9.8])                             # gravity vector in the world (z down); specific force = a - g

def T_world_body(pose7):
    T = np.tile(np.eye(4), (len(pose7), 1, 1)); T[:, :3, :3] = Rot.from_quat(pose7[:, 3:7]).as_matrix(); T[:, :3, 3] = pose7[:, :3]; return T

def _with_axes(Twb, R_axes):  # pose of a sensor whose axes are R_axes @ body axes, same origin
    T = Twb.copy(); T[:, :3, :3] = Twb[:, :3, :3] @ R_axes.T; return T
def T_world_lidar(Twb): return _with_axes(Twb, C0)
def T_world_cam(Twb): return _with_axes(Twb, R_CB)

def rel0(T): inv0 = np.linalg.inv(T[0]); return np.array([inv0 @ t for t in T])   # express relative to frame 0

def backproject_depth(depth, zmin=0.3, zmax=60.0):
    """planar depth (H,W) -> (N,3) points in the camera optical frame"""
    h, w = depth.shape; u, v = np.meshgrid(np.arange(w), np.arange(h)); z = depth
    X = np.stack([(u - CX) * z / FX, (v - CY) * z / FY, z], -1).reshape(-1, 3); m = (z.reshape(-1) > zmin) & (z.reshape(-1) < zmax); return X[m]

def lidar_to_cam(P): return (R_CAM_LIDAR @ P.T).T

def specific_force_body(imu):
    """accelerometer reading (body frame, gravity included): the dataset's `acc` IS the specific force in the body frame
    (= acc_nograv_body + (0,0,-9.8); roll and pitch are identically 0, so g is exactly along body z) - verified in 00_data_audit."""
    return imu["acc"]
