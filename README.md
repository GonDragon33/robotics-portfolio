# Robotics Portfolio: Gonzalo Prieto

MSc student in Biomedical Engineering and Medical Physics at the Technical University of Munich (TUM), with a First-Class B.Sc. in Theoretical Physics from University College Dublin. Member of the Bimanual project (Software cluster) at RoboTUM, a student robotics club.

This repository documents what I build and learn in robot learning: training imitation learning policies, running them on real robot arms, and simulation.

## Projects

| # | Project | What it shows | Status |
|---|---|---|---|
| 01 | [Training an ACT policy on Kaggle](projects/01-act-training-on-kaggle/) | End-to-end training pipeline for a LeRobot ACT policy on free cloud GPUs, debugging the environment, reading the loss | ✅ Done |
| 02 | Recording a teleoperation dataset on the SO-101 | Leader-follower teleoperation, camera setup, dataset quality checks | 🔜 Next |
| 03 | ACT on the real SO-101 arm | Policy rollout on hardware, success rate over 10 trials | 🔜 Planned |
| 04 | ACT in MuJoCo simulation | Training and automatic evaluation in a physics simulator | 🔜 Planned |

## Tools

Python · PyTorch · Hugging Face LeRobot · ACT · Kaggle GPUs · uv · MuJoCo (learning) · Git

## Hardware I work with

- **SO-101**: 3D-printed 6-DoF arms (5 joints + gripper) with Feetech STS3215 servos on a TTL serial bus, used in leader-follower teleoperation
- **TRLC-DK1**: arms with Damiao motors on a CAN bus
