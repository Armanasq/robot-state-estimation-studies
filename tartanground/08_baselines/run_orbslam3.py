"""ORB-SLAM3 stereo on the TartanGround front pair (lcam_front / rcam_front, 640x640, 90 deg FOV, baseline 0.25 m).
Uses the instrumented driver slam_eval/adv/build/orb_dump (links the already-built ORB-SLAM3; no GUI) and its vocabulary.
Run: python3 run_orbslam3.py [out_dir]   -> runs/orb/{CameraTrajectory.txt (KITTI rows, T_w_cam0 in the first optical frame), KeyFrameTrajectory.txt, orb_frames.txt, orb.log}"""
import sys, subprocess
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[0] / "common"))
import tg_data as T

SLAM = Path("/home/arman/project/slam_paper/slam_eval")
BIN, VOC = SLAM / "adv/build/orb_dump", SLAM / "third_party/ORB_SLAM3/Vocabulary/ORBvoc.txt"
out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "runs/orb"; seq = out / "seq"
for d in (seq / "image_0", seq / "image_1"): d.mkdir(parents=True, exist_ok=True)
s = T.TartanGroundSeq()
for cam, name in (("l", "image_0"), ("r", "image_1")):
    for k in s.frame_ids:
        link = seq / name / f"{k:06d}.png"; src = s.root / f"image_{cam}cam_front/image_{cam}cam_front/{k:06d}_{cam}cam_front.png"
        if not link.exists(): link.symlink_to(src)
(seq / "times.txt").write_text("\n".join(f"{t:.6f}" for t in s.t) + "\n")
yaml = f"""%YAML:1.0
File.version: "1.0"
Camera.type: "Rectified"
Camera1.fx: {T.FX}
Camera1.fy: {T.FY}
Camera1.cx: {T.CX}
Camera1.cy: {T.CY}
Camera.width: {T.IMG_W}
Camera.height: {T.IMG_H}
Camera.fps: 10
Stereo.b: {T.BASELINE_M}
Camera.RGB: 0
Stereo.ThDepth: 60.0
ORBextractor.nFeatures: 2000
ORBextractor.scaleFactor: 1.2
ORBextractor.nLevels: 8
ORBextractor.iniThFAST: 20
ORBextractor.minThFAST: 7
Viewer.KeyFrameSize: 0.6
Viewer.KeyFrameLineWidth: 2.0
Viewer.GraphLineWidth: 1.0
Viewer.PointSize: 2.0
Viewer.CameraSize: 0.7
Viewer.CameraLineWidth: 3.0
Viewer.ViewpointX: 0.0
Viewer.ViewpointY: -100.0
Viewer.ViewpointZ: -0.1
Viewer.ViewpointF: 2000.0
"""
(out / "tg_stereo.yaml").write_text(yaml)
with open(out / "orb.log", "w") as log:
    r = subprocess.run([str(BIN), str(VOC), str(out / "tg_stereo.yaml"), str(seq), str(out)], stdout=log, stderr=subprocess.STDOUT, cwd=out)
print("orb_dump exit", r.returncode, "->", out)
