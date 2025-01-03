"""T0 checks of the LAPS analysis helpers (no GPU, no data): plane/mesh intersection and F-score."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import laps_analysis as A

def test_plane_section_unit_cube_slice():
    # two triangles of the face x = 0 crossing... build a single triangle crossing the plane z = 0.5 and check the segment lies on the plane with the right length
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1.0]]); F = np.array([[0, 1, 2]]); s = A.plane_section(V, F, np.array([0, 0, 1.0]), 0.5)
    assert s.shape == (1, 2, 3) and np.allclose(s[0, :, 2], 0.5) and np.isclose(np.linalg.norm(s[0, 0] - s[0, 1]), 0.5)
    assert A.plane_section(V, F, np.array([0, 0, 1.0]), 2.0).shape[0] == 0

def test_prf():
    assert np.isclose(A.prf(0.5, 0.5), 0.5) and A.prf(0, 0) == 0.0
