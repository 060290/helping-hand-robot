#!/usr/bin/env python3
"""
Name:        wrist_calibration.py
Type:        tool
Robot:       XLeRobot
Purpose:     Teach the LEFT wrist camera what "lined up over a pen, ready to grab" looks like: for 2-3 spots,
             record where the pen sits in the wrist image and the arm pose, then save wrist_calib.json
             (offsets, grasp height, gripper opening, roll-vs-angle) for apps/pick_pen.py.
Run:         PYTHONPATH=. python tools/wrist_calibration.py --port1 /dev/tty.usbmodem5B141137621 --port2 /dev/tty.usbmodem5B3E0900061 --wrist-cam left_wrist --id <robot id>
Hardware:    Bus 1 left arm (1-6) + head (7-8), left-wrist camera; wheels never driven
Output:      wrist_calib.json; live wrist window
Depends on:  vision/pen_detector.py, robot/xle_common.py (repo root on PYTHONPATH)
Status:      works (produced the wrist_calib.json used by the on-its-own table pickup)
Last tested: 2026-10-29

Teach the LEFT WRIST camera what "lined up over a pen, ready to grab" looks like.

The wrist camera sits off to the side of the fingers, so when the gripper is really centred over a
pen, the pen is usually NOT in the middle of the wrist image. This records where it actually is.

    python wrist_calibration.py --port1 /dev/tty.usbmodemXXXX --port2 /dev/tty.usbmodemYYYY --wrist-cam left_wrist

For each sample (2-3 samples at different table spots is plenty):
  1. Put a pen on the table. Jog the LEFT arm until the OPEN gripper sits right above the pen,
     fingers either side of it, at the height where closing would grab it.
  2. Press  o  -> the pen's spot in the wrist image + the arm pose are recorded.
  3. Move the pen somewhere else and repeat.
Press  v  to save wrist_calib.json (medians over your samples), ESC to quit.

Arm keys (same as the official teleop):
    w / s  reach out / in        a / d  up / down        q / e  turn (shoulder pan)
    z / x  pitch                 r / f  wrist roll       t / g  gripper open / close
    - / =  finer / coarser steps c      arm back to start
Other keys:   o  record sample     b  undo last sample     v  save     ESC  quit

What gets saved (used by pick_pen.py):
    target_offset_x / y   where the pen sits in the wrist image when lined up (-1..+1 from centre)
    grasp_y               arm height (metres, teleop IK frame) at "ready to grab"
    open_gripper          how far the gripper was open
    roll_minus_angle      wrist_roll minus the pen's image angle, so a new pen's angle gives the roll
    pitch                 gripper pitch used while grabbing
"""
import argparse
import json
import os
import time

import cv2
import numpy as np

from pen_detector import PenDetector, cam_index, draw, open_cam
from xle_common import STOP_WHEELS, HeadHold, LeftArm, TermKeys, connect_robot

N_FRAMES = 8     # detections averaged per sample


def _median_offset(vals):
    return float(np.median(np.array(vals)))


def _roll_minus_angle(samples):
    """wrist_roll - pen angle per sample, wrapped to [-90, 90), then the median."""
    diffs = [((s["wrist_roll"] - s["pen_angle"]) + 90.0) % 180.0 - 90.0 for s in samples]
    return float(np.median(np.array(diffs)))


def main():
    ap = argparse.ArgumentParser(description="Teach the left wrist camera the 'lined up' pen position.")
    ap.add_argument("--port1", required=True, help="bus with left arm + head")
    ap.add_argument("--port2", required=True, help="bus with right arm + wheels")
    ap.add_argument("--id", default=None, help="name of your saved motor calibration (found by itself if you only have one)")
    ap.add_argument("--wrist-cam", default="left_wrist", help="number, or saved name like left_wrist")
    ap.add_argument("--pose", default="head_pose.json", help="head pose to hold (ignored if missing)")
    ap.add_argument("--out", default="wrist_calib.json")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--release", action="store_true", help="let the motors go limp when quitting")
    args = ap.parse_args()

    det = PenDetector(None, PenDetector.WRITING_TOOLS, args.conf)
    cap = open_cam(cam_index(args.wrist_cam))
    robot = connect_robot(args.port1, args.port2, args.id, keep_torque=not args.release)
    term = TermKeys()

    head_pose = json.load(open(args.pose)) if os.path.exists(args.pose) else None
    samples, grabbing = [], None
    if os.path.exists(args.out):
        print(f"Note: {args.out} exists and will be overwritten when you press v.")
    print("Jog the open gripper right above a pen (ready to grab), press o. 2-3 samples, then v to save.")
    try:
        obs = robot.get_observation()
        head = HeadHold(obs, head_pose)       # holds the head still (at the saved pose if there is one)
        arm = LeftArm(obs)
        arm.go_start()

        while True:
            obs = robot.get_observation()
            robot.send_action({**arm.action(obs), **head.action(obs), **STOP_WHEELS})

            ok, frame = cap.read()
            if not ok:
                if (cv2.waitKey(1) & 0xFF) == 27 or term.get() == chr(27):
                    break
                continue
            dets = det.detect(frame, "left_wrist")
            if grabbing is not None:
                if dets:
                    d = dets[0]
                    grabbing.append((d.offset_x, d.offset_y, d.angle_deg))
                if len(grabbing) >= N_FRAMES:
                    ox = _median_offset([g[0] for g in grabbing])
                    oy = _median_offset([g[1] for g in grabbing])
                    ang = _median_offset([g[2] for g in grabbing])
                    s = arm.state()
                    samples.append({"offset_x": ox, "offset_y": oy, "pen_angle": ang,
                                    "x": s["x"], "y": s["y"], "pan": s["shoulder_pan"],
                                    "pitch": s["pitch"], "wrist_roll": s["wrist_roll"],
                                    "gripper": s["gripper"]})
                    grabbing = None
                    print(f"[wrist] sample {len(samples)}: pen at offset ({ox:+.2f},{oy:+.2f}) "
                          f"angle {ang:.0f} deg, height {s['y']*100:.1f}cm, gripper {s['gripper']:.0f}. "
                          "Move the pen, line up again, press o. v saves.")

            img = draw(frame, dets, "left_wrist")
            h = img.shape[0]
            step = ("recording..." if grabbing is not None else
                    f"samples {len(samples)}  |  line up over a pen, press o   (v saves, b undoes)")
            cv2.putText(img, step, (6, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            cv2.putText(img, arm.text(), (6, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            for s in samples:
                w2 = img.shape[1]
                u = int((s["offset_x"] + 1) * w2 / 2)
                v = int((s["offset_y"] + 1) * h / 2)
                cv2.drawMarker(img, (u, v), (0, 200, 0), cv2.MARKER_TILTED_CROSS, 16, 2)
            cv2.imshow("wrist calibrate", img)

            key = cv2.waitKey(1) & 0xFF
            ch = chr(key) if key not in (0, 255) else term.get()
            if ch is None:
                continue
            if ch == chr(27):
                break
            if ch == "o":
                if not dets:
                    print("[wrist] no pen in the wrist image. Lower the arm a little or lower --conf.")
                else:
                    grabbing = []
            elif ch == "b":
                if samples:
                    samples.pop()
                    print(f"[wrist] removed last sample, {len(samples)} left")
            elif ch == "v":
                if not samples:
                    print("[wrist] record at least one sample with o first.")
                    continue
                calib = {
                    "target_offset_x": _median_offset([s["offset_x"] for s in samples]),
                    "target_offset_y": _median_offset([s["offset_y"] for s in samples]),
                    "grasp_y": _median_offset([s["y"] for s in samples]),
                    "open_gripper": _median_offset([s["gripper"] for s in samples]),
                    "roll_minus_angle": _roll_minus_angle(samples),
                    "pitch": _median_offset([s["pitch"] for s in samples]),
                    "n_samples": len(samples),
                    "samples": samples,
                    "robot_id": robot.config.id,
                    "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "units": "offsets -1..+1 from image centre; grasp_y in metres (teleop IK frame)",
                }
                with open(args.out, "w") as f:
                    json.dump(calib, f, indent=2)
                print(f"[wrist] saved {args.out}: pen target ({calib['target_offset_x']:+.2f},"
                      f"{calib['target_offset_y']:+.2f}), grasp height {calib['grasp_y']*100:.1f}cm, "
                      f"gripper open {calib['open_gripper']:.0f}")
            else:
                arm.handle_key(ch)
    finally:
        term.restore()
        cap.release()
        cv2.destroyAllWindows()
        robot.disconnect()
        if samples and not os.path.exists(args.out):
            print("You quit without pressing v, so nothing was saved.")


if __name__ == "__main__":
    main()
