#!/usr/bin/env python3
"""
Name:        head_calibration.py
Type:        tool
Robot:       XLeRobot
Purpose:     Teach the head-camera-to-arm map: for ~9 pen spots, record where the pen sits in the head
             image and where the left arm had to go, then fit and save head_calib.json.
Run:         python tools/head_calibration.py --port1 ... --port2 ... --head-cam head --id <robot id>
Hardware:    Bus 1 left arm (1-6) + head (7-8); wheels never commanded
Output:      head_calib.json; live calibrate window
Depends on:  robot/xle_common.py, vision/pen_detector.py, robot/table_map.py (repo root on PYTHONPATH)
Status:      in progress (blocked in chat before a clean run)
Last tested: 2026-10-27

Step 2 of the head-camera reference: teach the robot "pen at THIS spot in the head camera = move the
left arm THERE".  Run head_lock.py first (saves head_pose.json).

    python head_calibration.py --port1 /dev/tty.usbmodemXXXX --port2 /dev/tty.usbmodemYYYY --head-cam 0

The head goes to the saved pose and is held there the whole time. The left arm starts at the teleop's
start pose. Click the "calibrate" window so it gets the keys.

For each spot (do 9: a 3 x 3 grid over the table area the left arm can reach, near / middle / far,
left / centre / right):
  1. Put a pen flat on the table, arm out of the way.  Press  p  -> the pen's pixel is grabbed
     (average of 5 detections). A yellow dot marks it.
  2. Jog the left arm until the middle of the open gripper is right above the pen's middle,
     fingertips about 1 cm above the table. Press  o  -> that arm position is recorded with the pixel.
  3. Press  c  to send the arm back to start, move the pen to the next spot, repeat.
Keep the same pitch (z/x) for every spot; set it once so the gripper points down.

Arm keys (same as the official teleop):
    w / s  reach out / in        a / d  up / down        q / e  turn (shoulder pan)
    z / x  pitch                 r / f  wrist roll       t / g  gripper open / close
    - / =  finer / coarser steps c      arm back to start
Calibration keys:
    p  grab pen pixel     o  record arm here     b  undo last spot
    v  fit + save head_calib.json (after 3+ spots, 7+ for the curved fit)      ESC  quit
"""
import argparse
import json
import os
import time

import cv2
import numpy as np

from pen_detector import PenDetector, cam_index, draw, open_cam
from table_map import TableMap, fit
from xle_common import STOP_WHEELS, HeadHold, LeftArm, connect_robot, load_head_pose


def main():
    ap = argparse.ArgumentParser(description="Head camera -> left arm calibration for XLeRobot.")
    ap.add_argument("--port1", required=True, help="bus with left arm + head")
    ap.add_argument("--port2", required=True, help="bus with right arm + wheels")
    ap.add_argument("--id", default="my_xlerobot_2wheels_lab")
    ap.add_argument("--head-cam", default="0", help="number, or saved name like head")
    ap.add_argument("--pose", default="head_pose.json")
    ap.add_argument("--out", default="head_calib.json")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--release", action="store_true", help="let the motors go limp when quitting")
    args = ap.parse_args()

    pose = load_head_pose(args.pose)
    det = PenDetector(None, PenDetector.WRITING_TOOLS, args.conf)
    cap = open_cam(cam_index(args.head_cam))
    robot = connect_robot(args.port1, args.port2, args.id, keep_torque=not args.release)

    points, pending, grabbing, tmap = [], None, [], None
    if os.path.exists(args.out):
        print(f"Note: {args.out} exists and will be overwritten when you press v.")
    print(__doc__.split("For each spot")[1])
    try:
        obs = robot.get_observation()
        head = HeadHold(obs, pose)
        arm = LeftArm(obs)
        arm.go_start()
        frame_wh = None

        while True:
            obs = robot.get_observation()
            robot.send_action({**arm.action(obs), **head.action(obs), **STOP_WHEELS})

            ok, frame = cap.read()
            if not ok:
                if cv2.waitKey(1) & 0xFF == 27:
                    break
                continue
            frame_wh = (frame.shape[1], frame.shape[0])
            dets = det.detect(frame, "head")
            if grabbing is not None and dets:
                grabbing.append(dets[0].center_px)
                if len(grabbing) >= 5:
                    pending = tuple(np.median(np.array(grabbing), axis=0).round(1))
                    grabbing = None
                    print(f"[calib] pen pixel {pending}. Now jog the arm above the pen and press o.")

            img = draw(frame, dets, "head")
            if tmap:
                tmap.draw(img, dets)
            for i, p in enumerate(points):
                cv2.circle(img, (int(p["u"]), int(p["v"])), 5, (0, 200, 0), -1)
                cv2.putText(img, str(i + 1), (int(p["u"]) + 6, int(p["v"]) - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1)
            if pending:
                cv2.circle(img, (int(pending[0]), int(pending[1])), 7, (0, 255, 255), 2)
            h = img.shape[0]
            step = ("grabbing pen..." if grabbing is not None else
                    "jog arm above the yellow-ring pen, press o" if pending else
                    "place pen (arm out of view), press p")
            cv2.putText(img, f"spots {len(points)}  |  {step}", (6, h - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            cv2.putText(img, arm.text(), (6, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            if head.error(obs) > 3:
                cv2.putText(img, "HEAD NOT AT SAVED POSE", (6, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            cv2.imshow("calibrate", img)

            key = cv2.waitKey(1) & 0xFF
            if key == 255:
                continue
            if key == 27:
                break
            ch = chr(key)
            if ch == "p":
                if not dets:
                    print("[calib] no pen seen. Move the arm out of the view or lower --conf.")
                else:
                    grabbing = []
            elif ch == "o":
                if not pending:
                    print("[calib] press p first (with the arm out of the way) to grab the pen pixel.")
                    continue
                s = arm.state()
                points.append({"u": float(pending[0]), "v": float(pending[1]), "x": s["x"], "y": s["y"],
                               "pan": s["shoulder_pan"], "pitch": s["pitch"], "wrist_roll": s["wrist_roll"]})
                pending = None
                print(f"[calib] spot {len(points)}: pixel ({points[-1]['u']:.0f},{points[-1]['v']:.0f}) -> "
                      f"reach {s['x']*100:.1f}cm height {s['y']*100:.1f}cm pan {s['shoulder_pan']:+.1f}. "
                      "Press c, move the pen, next spot.")
            elif ch == "b":
                if points:
                    points.pop()
                    print(f"[calib] removed last spot, {len(points)} left")
                pending = None
            elif ch == "v":
                try:
                    calib, report = fit(points, *frame_wh)
                except ValueError as e:
                    print(f"[calib] {e}")
                    continue
                calib.update({"head_pose": pose, "robot_id": args.id,
                              "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                              "units": "reach x / height y in metres (teleop IK frame); pan in the robot's own "
                                       "shoulder_pan units, same numbers the teleop prints"})
                with open(args.out, "w") as f:
                    json.dump(calib, f, indent=2)
                tmap = TableMap(calib)
                print(f"[calib] saved {args.out}\n{report}\n"
                      "Pens inside the green area now show their arm target. Check a few new spots: put a "
                      "pen down and compare with where you'd jog the arm.")
            else:
                arm.handle_key(ch)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        robot.disconnect()
        if points and not os.path.exists(args.out):
            print("You quit without pressing v, so nothing was saved.")


if __name__ == "__main__":
    main()
