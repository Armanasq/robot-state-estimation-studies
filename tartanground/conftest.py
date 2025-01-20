import sys
from pathlib import Path
import numpy as np, pytest
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "common"))
import tg_data as T, tg_geom as G

@pytest.fixture(scope="session")
def seq(): return T.TartanGroundSeq()
@pytest.fixture(scope="session")
def Twb(seq): return G.T_world_body(seq.pose7())
@pytest.fixture(scope="session")
def gt_lidar(Twb): return G.rel0(G.T_world_lidar(Twb))      # LiDAR poses relative to scan 0
@pytest.fixture(scope="session")
def gt_cam(Twb): return G.rel0(G.T_world_cam(Twb))
@pytest.fixture(scope="session")
def imu(seq): return seq.imu()
