"""SG-ODOM (arXiv 2611.20710, Iotti ... Fallon, Dellaert; 16 Nov 2026): stability-gated contact updates for LEGGED proprioceptive state estimation."""
import json
import pytest

@pytest.mark.blocked
@pytest.mark.xfail(reason="SG-ODOM consumes IMU + foot contact states + joint states (repo README); this download has an IMU only", strict=False)
def test_contact_and_joint_states_present(seq):
    names = {p.name.lower() for p in seq.root.rglob("*")}
    assert any("contact" in n for n in names) and any("joint" in n for n in names)

@pytest.mark.blocked
@pytest.mark.xfail(reason="trajectory P0000 is an omnidirectional WHEELED robot (project page: P0000 omni, P1000 differential, P2000 legged); SG-ODOM needs a legged sequence", strict=False)
def test_trajectory_is_a_legged_robot(seq):
    assert (seq.root / "metadata/P2000_metadata.json").exists()
