#!/usr/bin/env python3
"""
Name:        head_lock.py
Type:        tool
Robot:       XLeRobot
Purpose:     Aim the 2-DOF head at the table with the keyboard, save that pose to head_pose.json, and hold it
             stiff so the head is a fixed reference for the pickup. Shows arm targets once head_calib.json exists.
Run:         PYTHONPATH=. python tools/head_lock.py --port1 /dev/tty.usbmodem5B141137621 --port2 /dev/tty.usbmodem5B3E0900061 --head-cam head --id <robot id>
Hardware:    Bus 1 head motors (7 pan, 8 tilt); arms held, wheels never driven
Output:      head_pose.json; live head-camera window
Depends on:  robot/xle_common.py, vision/pen_detector.py, robot/table_map.py (repo root on PYTHONPATH)
Status:      works (produced the head_pose.json used by the pickup)
Last tested: 2026-10-29

Step 1 of the head-camera reference: point the head at the table, save that pose, and hold it.

    python head_lock.py --port1 /dev/tty.usbmodemXXXX --port2 /dev/tty.usbmodemYYYY --head-cam 0

In the "head" window (click on it first so it gets the keys):
    j / l   head_motor_1  +/-        i / k   head_motor_2  +/-
    [ / ]   smaller / bigger head steps
    s       SAVE this pose to head_pose.json
    g       go back to the saved pose
    ESC     quit (motors stay stiff so the head keeps its pose; add --release to let them go limp)

One head motor turns the head side to side and the other tilts it; try each key once to see which.
Aim so the table area in front of the LEFT arm fills the lower part of the image, with the left gripper
visible when it reaches forward. The arms are held where they are; the wheels are not driven.

Once head_calib.json exists (from head_calibration.py), this window also shows where the arm would go
for each pen it sees.
"""
import argparse
import os

import cv2

from xle_common import STOP_WHEELS, HeadHold, TermKeys, connect_robot, hold_arms_action
from pen_detector import PenDetector, cam_index, draw, open_cam

try:
    from table_map import TableMap
except Exception:
    TableMap = None


def main():
    ap = argparse.ArgumentParser(description="Aim, save and hold the XLeRobot head pose.")
    ap.add_argument("--port1", required=True, help="bus with left arm + head (e.g. /dev/tty.usbmodem58FA...)")
    ap.add_argument("--port2", required=True, help="bus with right arm + wheels")
    ap.add_argument("--id", default=None, help="name of your saved motor calibration (found by itself if you only have one)")
    ap.add_argument("--head-cam", default="0", help="number, or saved name like head")
    ap.add_argument("--pose", default="head_pose.json")
    ap.add_argument("--calib", default="head_calib.json")
    ap.add_argument("--no-detect", action="store_true", help="just the camera, no YOLOE (faster)")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--release", action="store_true", help="let the motors go limp when quitting")
    args = ap.parse_args()

    det = None if args.no_detect else PenDetector(None, PenDetector.WRITING_TOOLS, args.conf)
    tmap = TableMap.load(args.calib) if (TableMap and os.path.exists(args.calib)) else None
    cap = open_cam(cam_index(args.head_cam))

    robot = connect_robot(args.port1, args.port2, args.id, keep_torque=not args.release)
    term = TermKeys()
    try:
        obs = robot.get_observation()
        robot.send_action({**hold_arms_action(obs), **STOP_WHEELS})   # arms stay put
        saved = None
        if os.path.exists(args.pose):
            import json
            saved = json.load(open(args.pose))
            print(f"Found {args.pose}: {saved}  (press g to go there)")
        head = HeadHold(obs)
        print(__doc__.split("In the")[1].split("One head")[0])

        while True:
            obs = robot.get_observation()
            robot.send_action({**head.action(obs), **STOP_WHEELS})

            ok, frame = cap.read()
            if ok:
                dets = det.detect(frame, "head") if det else []
                img = draw(frame, dets, "head")
                if tmap:
                    tmap.draw(img, dets)
                h, w = img.shape[:2]
                for k in (1, 2):   # thirds grid to help aim
                    cv2.line(img, (w * k // 3, 24), (w * k // 3, h), (90, 90, 90), 1)
                    cv2.line(img, (0, h * k // 3), (w, h * k // 3), (90, 90, 90), 1)
                t = head.target
                cv2.putText(img, f"head_motor_1 {t['head_motor_1']:+.1f}   head_motor_2 {t['head_motor_2']:+.1f}"
                            f"   step {head.step}   s=save g=saved ESC=quit",
                            (6, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                cv2.imshow("head", img)

            key = cv2.waitKey(1) & 0xFF
            ch = chr(key) if key not in (0, 255) else term.get()
            if ch is None:
                continue
            if ch == chr(27):
                break
            if head.handle_key(ch):
                continue
            if ch == "s":
                head.save(args.pose)
                saved = dict(head.target)
            elif ch == "g" and saved:
                head.target.update(saved)
    finally:
        term.restore()
        cap.release()
        cv2.destroyAllWindows()
        robot.disconnect()
        print("Done." + ("" if args.release else " Motors left stiff; head stays at its pose until power-off."))


if __name__ == "__main__":
    main()
