"""TartanGround sequence loader (pure numpy + cv2; no other dependency, works in every venv).
Layout expected (as extracted from the archives, each zip in its own dir, which nest one level):
  <root>/image_lcam_front/image_lcam_front/000000_lcam_front.png ... same for rcam_front, depth_lcam_front (…_depth.png),
  seg_lcam_front (…_seg.png), lidar/lidar/000000_lcam_front_lidar.ply, imu/imu/*.npy, metadata/pose_*.txt
Conventions are the ones MEASURED in 00_data_audit (see conventions.md), not assumed.
"""
from pathlib import Path
import numpy as np

def _cv2():  # lazy: LiDAR/IMU users (e.g. the KISS-ICP venv) need no OpenCV
    import cv2; return cv2

ROOT_DEFAULT = Path(__file__).resolve().parents[1] / "data" / "raw"
# Pinhole intrinsics of the 640x640 cube-face cameras (90 deg FOV). Verified in 00_data_audit by depth-vs-LiDAR consistency (median NN 6 mm).
IMG_W = IMG_H = 640; FX = FY = 320.0; CX = CY = 319.5
K = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1.0]])
BASELINE_M = 0.25                  # lcam -> rcam along the body y axis of the pose frame (measured)
IMG_HZ, IMU_HZ, LIDAR_MAX_RANGE = 10.0, 100.0, 100.0
# LiDAR frame -> camera optical frame (x right, y down, z forward): measured rotation (depth/LiDAR consistency)
R_CAM_LIDAR = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)

def read_xyz_ply(path):
    """binary_little_endian PLY with exactly float x,y,z vertex properties -> (N,3) float32"""
    with open(path, "rb") as f:
        head = b""
        while not head.endswith(b"end_header\n"):
            c = f.readline()
            if not c: raise ValueError(f"{path}: no end_header")
            head += c
        txt = head.decode("ascii", "replace")
        if "binary_little_endian" not in txt: raise ValueError(f"{path}: not binary_little_endian")
        n = int(next(l.split()[-1] for l in txt.splitlines() if l.startswith("element vertex")))
        props = [l.split()[1:] for l in txt.splitlines() if l.startswith("property")]
        if props != [["float", "x"], ["float", "y"], ["float", "z"]]: raise ValueError(f"{path}: unexpected properties {props}")
        return np.frombuffer(f.read(n * 12), "<f4").reshape(n, 3).copy()

class TartanGroundSeq:
    def __init__(self, root=ROOT_DEFAULT):
        self.root = Path(root); r = self.root
        self.frame_ids = sorted(int(p.name.split("_")[0]) for p in (r / "image_lcam_front/image_lcam_front").glob("*.png"))
        self.n = len(self.frame_ids)
        self.t = np.load(r / "imu/imu/cam_time.npy").astype(np.float64)
        self.imu_t = np.load(r / "imu/imu/imu_time.npy")
        self._pose = {c: np.loadtxt(r / f"metadata/pose_{c}.txt") for c in ("lcam_front", "rcam_front")}   # x y z qx qy qz qw per frame

    # ---- raw modalities
    def image(self, k, cam="l"): c = _cv2(); return c.imread(str(self.root / f"image_{cam}cam_front/image_{cam}cam_front/{k:06d}_{cam}cam_front.png"), c.IMREAD_COLOR)
    def depth(self, k):  # float32 metres (planar depth), packed as 4 uint8 channels in the PNG
        c = _cv2(); d = c.imread(str(self.root / f"depth_lcam_front/depth_lcam_front/{k:06d}_lcam_front_depth.png"), c.IMREAD_UNCHANGED)
        return np.ascontiguousarray(d).view("<f4")[..., 0]
    def seg(self, k): c = _cv2(); return c.imread(str(self.root / f"seg_lcam_front/seg_lcam_front/{k:06d}_lcam_front_seg.png"), c.IMREAD_UNCHANGED)
    def lidar(self, k): return read_xyz_ply(self.root / f"lidar/lidar/{k:06d}_lcam_front_lidar.ply")
    def imu(self):
        d = self.root / "imu/imu"; return {n: np.load(d / f"{n}.npy") for n in ("acc", "acc_nograv", "acc_nograv_body", "gyro", "ori_global", "pos_global", "vel_body", "vel_global")}
    def pose7(self, cam="lcam_front"): return self._pose[cam]

def stamp(t):
    """seconds (float) -> (sec, nsec) integers, used for the <sec>_<nsec> file names several projects require"""
    s = int(np.floor(t + 1e-9)); return s, int(round((t - s) * 1e9))
