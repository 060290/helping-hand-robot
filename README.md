# Helping Hand Robot

An assistive robot that gives people with limited mobility their independence back. It picks up things they drop, follows them around the home, takes voice commands, and helps with small tasks like opening a marker.

Built first for my sister, who uses a walker at home and has to wait for someone whenever she drops something. The end goal is a small four-legged robot with an arm, designed for homes and schools.

---

## Hardware

| | Now (prototype) | Earlier |
|---|---|---|
| Platform | WowRobo XLeRobot (two SO-101 arms, 2-DOF head, two-wheel base) | Yahboom ROSMASTER X3 |
| Motors | Feetech STS3215 servos on two serial buses | — |
| Compute | MacBook over USB (onboard computer being chosen) | NVIDIA Jetson Orin NX |
| Cameras | Head camera + wrist cameras | LiDAR + depth camera |

## Tech Stack

| Layer | Tools |
|---|---|
| Robot framework | LeRobot 0.6.1, XLeRobot |
| Language | Python 3.12 (conda env `lerobot`) |
| Motor control | feetech-servo-sdk (`scservo_sdk`) |
| Vision | YOLO (Ultralytics), OpenCV |

---

## MVP Goals (target: January 4, 2027)

- **Pick up dropped items:** pens, pencils, markers and phones from the floor
- **Follow a person:** autonomously, at a safe distance
- **Voice control:** offline commands like "follow me", "stop", "pick up the pen"
- **Open a marker:** hold the cap, resist the pull, drop the cap once it comes off

## Project Status

As of November 2026:
- Recognizes a pencil and picks it up from a set spot on a table on its own; from other spots with keyboard control
- Follows a person who walks away from it, starting at about three feet
- Wheels drive straight within 1% (see [docs/successful-runs.md](docs/successful-runs.md))
- Grip needs higher-friction pads before the marker-opening task works
- Next: floor pickup, voice control, onboard computer

Schedule: [planning/](planning/)

---

## Repo Guide

| Where | What |
|---|---|
| [PROGRAMS.csv](PROGRAMS.csv) | Every program: what it does, how to run it, whether it works |
| [AGENTS.md](AGENTS.md) | Hardware map, ports, environment and conventions (also read by coding agents) |
| `apps/` | Full programs (teleop, pickup, follow, voice) |
| `tests/` | Hardware tests |
| `tools/` | Utilities (`scan_ports.py`, `build_catalog.py`) |
| `robot/` | Shared robot code |
| `vision/` | YOLO training and dataset configs |
| `planning/` | MVP schedule and desktop widget |

---

## Build Log

Weekly notes on what's working, what's broken, and what's next.

→ [docs/build-log.md](docs/build-log.md)

## Successful Runs

→ [docs/successful-runs.md](docs/successful-runs.md)

## User Research

Research with people with limited mobility, disabled students, and caregivers to check whether this problem is real and worth solving.

→ [docs/user-research.md](docs/user-research.md) · [research/competitive-analysis.md](research/competitive-analysis.md)
