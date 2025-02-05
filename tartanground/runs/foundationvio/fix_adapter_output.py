"""Post-process adapter output: PyYAML (YAML 1.1) reads '1e-05' as a STRING (needs '1.0e-05'); rewrite all floats of kalibr_imu_chain.yaml."""
import sys, re
from pathlib import Path
p = Path(sys.argv[1]) / "kalibr_imu_chain.yaml"
out = []
for l in p.read_text().splitlines():
    m = re.match(r"(\s+\w+:) ([-+0-9.eE]+)$", l)
    out.append(f"{m.group(1)} {float(m.group(2)):.6e}" if m else l)
p.write_text("\n".join(out) + "\n")
