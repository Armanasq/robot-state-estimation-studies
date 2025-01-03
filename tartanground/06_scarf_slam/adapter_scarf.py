"""TartanGround -> ScaRF-SLAM file-mode input (V from the repo reader: scarf_slam/integrations/slam_bag_time_sync.py, depthanything.py, camera.py):
  <dst>/images/image_<sec>_<nsec>.png   left camera, pinhole, one forward camera 'cam0'
  <dst>/poses_tum.txt                   T_world_cam0 as 'ts tx ty tz qx qy qz qw' (xyzw), camera = OPTICAL frame; the pose SOURCE is a parameter:
                                        'gt' (ground truth) or a path to another TUM file (e.g. a SLAM estimate)
  <dst>/camera.yaml                     pinhole_intrinsics [fx,fy,cx,cy], pinhole_resolution [w,h]
Image/pose timestamps must agree within 5 ms (image_pose_timestamp_tolerance_sec); file mode needs use_slam: false.
Usage: python3 adapter.py <dst> [max_frames]"""
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import tg_data as T, tg_geom as G

def export(dst, max_frames=None, poses=None):
    dst = Path(dst); (dst / "images").mkdir(parents=True, exist_ok=True); seq = T.TartanGroundSeq(); ids = seq.frame_ids[:max_frames]
    Tc = G.T_world_cam(G.T_world_body(seq.pose7())) if poses is None else poses
    for k in ids:
        s, ns = T.stamp(seq.t[k]); link = dst / "images" / f"image_{s}_{ns:09d}.png"; src = seq.root / f"image_lcam_front/image_lcam_front/{k:06d}_lcam_front.png"
        if not link.exists(): link.symlink_to(src)
    q = Rot.from_matrix(Tc[ids, :3, :3]).as_quat(); np.savetxt(dst / "poses_tum.txt", np.c_[seq.t[ids], Tc[ids, :3, 3], q], fmt="%.9f")
    (dst / "camera.yaml").write_text(f"pinhole_intrinsics: [{T.FX}, {T.FY}, {T.CX}, {T.CY}]\npinhole_resolution: [{T.IMG_W}, {T.IMG_H}]\n")
    return dst

if __name__ == "__main__": export(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
