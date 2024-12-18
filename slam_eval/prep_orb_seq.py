"""Adapt a KITTI raw drive to the odometry layout ORB-SLAM3's stereo_kitti expects.
usage: python3 prep_orb_seq.py <drive_dir> <seq_dir> <KITTI03.yaml>   (yaml: same-day calibration; size patched to 1242x375)
"""
import sys, glob, datetime as dt
from pathlib import Path
drive, seq, yaml = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
for cam, name in (("image_00", "image_0"), ("image_01", "image_1")):
    d = seq / name; d.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(sorted(glob.glob(str(drive / cam / "data/*.png")))):
        l = d / f"{i:06d}.png"
        if l.is_symlink() or l.exists(): l.unlink()
        l.symlink_to(f)
ts = [dt.datetime.strptime(l.strip()[:26], "%Y-%m-%d %H:%M:%S.%f") for l in open(drive / "image_00/timestamps.txt")]
(seq / "times.txt").write_text("\n".join(f"{(t - ts[0]).total_seconds():.6f}" for t in ts) + "\n")
(seq / "KITTI_0926.yaml").write_text(yaml.read_text().replace("Camera.width: 1241", "Camera.width: 1242").replace("Camera.height: 376", "Camera.height: 375"))
print(len(ts), "frames; mean dt %.4f s" % ((ts[-1] - ts[0]).total_seconds() / (len(ts) - 1)))
