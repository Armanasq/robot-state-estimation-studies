# Third-party code (referenced, not copied)

No upstream source is included in this repository. Clone each project at the commit below into the path shown
(the scripts expect these locations); local changes, where any were needed, are provided as patches in
[`third_party_patches/`](third_party_patches/).

| project | upstream | commit | used by | local changes | licence (upstream) |
|---|---|---|---|---|---|
| FoundationVIO | https://github.com/ori-drs/FoundationVIO | `a4148a6c6769a4cd16be3ab8908cf34939ec1f89` | `tartanground/01_foundationvio` -> `tartanground/third_party/FoundationVIO` | none | GPL-3.0 |
| DRS-VPT | https://github.com/ori-drs/drs-vpt | `a13d571c0906635f53d98bd6293c0378b61e9f7c` | `tartanground/04_drs_vpt`, `slam_eval`, `portfolio/01_drsvpt_uncertainty` -> `slam_eval/third_party/drs-vpt` | none | Apache-2.0 |
| LAPS | https://github.com/dongjae0107/LAPS | `eda0a3788709a79baac5423c9e1b296cc7c1496c` | `tartanground/05_laps` -> `tartanground/third_party/LAPS` | none | no licence file at this commit |
| ScaRF-SLAM | https://github.com/ori-drs/ScaRF-SLAM | `1f7f203479cb528662d9c0ace575464bd732045b` | `tartanground/06_scarf_slam` -> `tartanground/third_party/ScaRF-SLAM` | none | GPL-3.0 |
| SG-ODOM | https://github.com/ori-drs/SG-ODOM | `b628c670287e8532777fb79db703045e723ef44f` | `tartanground/07_sg_odom` -> `tartanground/third_party/sg_odom_ws/src/SG-ODOM` | none | BSD-3-Clause |
| GTSAM (SG-ODOM dependency) | https://github.com/borglab/gtsam | `93859425e7501c925d1c6e86a0c819286ebf5653` | SG-ODOM build | none | BSD |
| ORB-SLAM3 | https://github.com/UZ-SLAMLab/ORB_SLAM3 | `4452a3c4ab75b1cde34e5505a36ec3f9edcdc4c4` | `slam_eval`, `tartanground/08_baselines` -> `slam_eval/third_party/ORB_SLAM3` | [`ORB_SLAM3-4452a3c.patch`](third_party_patches/ORB_SLAM3-4452a3c.patch) (build flags, headless stereo_kitti, two settings/loop-closing build fixes) | GPL-3.0 |
| KISS-ICP | https://github.com/PRBonn/kiss-icp (pip `kiss-icp==1.3.0`) | `1ffa7d7512f10bfc8b1185095011fa31184019e3` | `slam_eval`, `tartanground/08_baselines` | none | MIT |
| GenZ-ICP / GenZ-LIO / RKO-LIO | pip `genz_icp==0.3.2`, `genz_lio==0.1.1`, `rko_lio==0.4.3` | (PyPI releases) | `slam_eval/adv_lio_run.py` | none | see each package |
| unitree-go2-ros2 (CHAMP) | https://github.com/anujjain-dev/unitree-go2-ros2 (branch `humble`) | `fdac259518930c8f03e79189c4d0fdd00fc47483` | `go2_sim` -> `go2_sim/ws/src/unitree-go2-ros2` | [`unitree-go2-ros2-fdac259.patch`](third_party_patches/unitree-go2-ros2-fdac259.patch) (controller spawner, `gt_odom` launch argument) | see upstream |

The own code in this repository is MIT-licensed (see `LICENSE`). Scripts that import or link the GPL-3.0 projects
above (for example `slam_eval/adv/orb_dump.cc`) form combined works that are subject to those projects' licences
when built and distributed together with them.

## Datasets (not included)
- TartanGround (Patel et al., 2025): https://tartanair.org/tartanground
- KITTI raw (Geiger et al., IJRR 2013): https://www.cvlibs.net/datasets/kitti/raw_data.php
- Oxford Spires (Tao et al., IJRR 2025): https://huggingface.co/datasets/ori-drs/oxford_spires_dataset
