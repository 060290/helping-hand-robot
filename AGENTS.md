# AGENTS.md

Instructions for coding agents (Codex, Claude) working in this repo. Read this before answering questions about the software or hardware.

## What this project is

Helping Hand is an assistive robot for people with limited mobility, built first for the owner's sister, who uses a walker at home and often drops things she can't pick back up. The end goal is a small four-legged robot with an arm. The current prototype is a **WowRobo XLeRobot** (two-wheel version).

MVP target: **January 4, 2027**. The four MVP goals:
1. Pick up dropped items (pens, pencils, markers, phones) from the floor
2. Follow a person around the home autonomously
3. Voice control (offline)
4. Help open a marker: hold the cap, resist the pull, drop the cap on the table once it comes off

The earlier prototype was a Yahboom ROSMASTER X3 with a Jetson and ROS2 Humble. That platform is no longer the main one, and this repo's code is for the XLeRobot unless a file's header says otherwise.

## Hardware

- Two SO-101 style arms, a 2-DOF head, and a two-wheel base, all on Feetech STS3215 serial-bus servos at **1,000,000 baud**.
- Two servo buses, each on its own USB servo board:

| Bus | Motors | IDs |
|---|---|---|
| Bus 1 ("port 1") | Left arm (shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper) | 1–6 |
| | Head (pan, tilt) | 7–8 |
| Bus 2 ("port 2") | Right arm (same order) | 1–6 |
| | Wheels: **9 = right, 10 = left** (velocity mode). Do not change these IDs. | 9–10 |

- Wheel direction: driving **forward = left wheel negative, right wheel positive**.
- Arm and head motors run in position mode (0–4095 ticks per turn). Wheels run in velocity mode (steps/s, 4096 steps per turn).
- Each arm's gripper has a torque cap and overload protection set by LeRobot's setup. Don't change EEPROM settings without asking.
- Cameras: a head camera and wrist cameras on a powered USB hub.
- No leader arms.

### Ports

| Computer | Ports |
|---|---|
| MacBook (current) | `/dev/tty.usbmodem5B3E0900061` and `/dev/tty.usbmodem5B141137621`. Which one is bus 1 vs bus 2 is not confirmed: run `python tools/scan_ports.py`. |
| Linux (Pi/Jetson) | `/dev/ttyACM0` / `/dev/ttyACM1` (order can swap on reboot; use udev rules that create fixed names like `/dev/xlerobot_a` and `/dev/xlerobot_b`). |

### Compute

Programs currently run on an Apple Silicon MacBook connected by USB. An onboard computer has not been chosen yet. A Jetson Orin Nano Super (runs the YOLO models as-is) and a Raspberry Pi 5 are the candidates.

## Software environment

- conda env `lerobot`, Python 3.12, **LeRobot 0.6.1**, `feetech-servo-sdk` (imported as `scservo_sdk`).
- The XLeRobot repo lives at `~/XLeRobot`. Its `xlerobot_2wheels` module was copied manually into the installed LeRobot package. The reference copy belongs in `robot/xlerobot_2wheels/`.
- Keyboard teleop: `4_xlerobot_2wheels_teleop_keyboard.py` from the XLeRobot repo. It needs a desktop session, not plain SSH.
- Arm calibration files: `~/.cache/huggingface/lerobot/calibration/` (copies in `calibration/`).
- Vision: YOLO (Ultralytics). Classes and weights paths are listed in `vision/`.

## Rules when running or changing code

- Only one program can use a servo port at a time. Close teleop before running a test.
- Never move motors in a test without a way to stop: Ctrl+C must stop the wheels and release the gripper.
- Before turning arm torque off, tell the user to support the arm.
- Keep wheel IDs 9/10 and the forward signs as listed above.
- Stop if any motor reaches 60 °C.

## Repo layout

| Folder | What goes there |
|---|---|
| `robot/` | Shared code programs import (robot module, config, bus helpers). Not run directly. |
| `apps/` | Full programs that do a job (Type: run): teleop, pickup, follow, voice. |
| `tests/` | Hardware checks (Type: test): drive_straight_test, marker_hold. |
| `tools/` | Utilities (Type: tool): scan_ports, build_catalog, calibration, data collection. |
| `vision/` | YOLO training/eval code and `data.yaml`. `weights/` and `datasets/` are git-ignored. |
| `calibration/` | Copies of LeRobot calibration files. |
| `logs/` | Example CSV outputs from runs. |
| `archive/` | Old versions no longer run (Type: archive). |
| `planning/` | MVP schedule page and desktop widget (`python planning/build.py` rebuilds them). |
| `docs/`, `research/` | Build log, successful runs, user research, competitive analysis. |

## Every program starts with a header

Put this block at the top of every program (inside the docstring for Python, as `//` or `#` comments otherwise). `tools/build_catalog.py` reads it to build `PROGRAMS.csv`:

```
Name:        drive_straight_test.py
Type:        test            (run / test / tool / library / archive)
Robot:       XLeRobot
Purpose:     One or two sentences on what it does.
Run:         python tests/drive_straight_test.py --port ...
Hardware:    Which bus and motors it uses
Output:      Files it writes / what it prints
Depends on:  Libraries or other files it needs
Status:      works / broken / in progress (plus a short note)
Last tested: YYYY-MM-DD
```

After adding, moving, or changing a program, run `python tools/build_catalog.py` to update `PROGRAMS.csv`.
