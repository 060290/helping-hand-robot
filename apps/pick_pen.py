#!/usr/bin/env python3
"""
Name:        pick_pen.py
Type:        run
Robot:       XLeRobot
Purpose:     Pick up a pen/pencil with the LEFT arm: the head camera finds it (YOLOE) and aims the arm
             from head_calib.json, the left-wrist camera lines up, then the gripper lowers, grabs and lifts;
             optional hand-off to a person. Safe stages: --hover-only, --align-only, --no-lift.
Run:         PYTHONPATH=. python apps/pick_pen.py --port1 /dev/tty.usbmodem5B141137621 --port2 /dev/tty.usbmodem5B3E0900061 --id <robot id>
Hardware:    Bus 1 left arm (1-6) + head (7-8); head + left-wrist cameras; wheels never driven
Output:      Live head + wrist windows; prints each stage; no files written
Depends on:  robot/xle_common.py (needs TermKeys), vision/pen_detector.py, robot/table_map.py;
             head_calib.json (head_calibration.py) and wrist_calib.json (wrist_calibration.py). Repo root on PYTHONPATH.
Status:      works (picks a pen/pencil from a calibrated table spot on its own; other spots via keyboard). NOTE: needs the newer xle_common.py that defines TermKeys - the repo copy does not yet.
Last tested: 2026-10-29

Pick up a pen with the LEFT arm: head camera finds it, wrist camera lines up, gripper grabs it.

Needs, in this order (all one-time):
    head_calib.json    from head_calibration.py   (head pixel -> arm target, + the head pose)
    wrist_calib.json   from wrist_calibration.py  (where a lined-up pen sits in the wrist image)

    python pick_pen.py --port1 /dev/tty.usbmodemXXXX --port2 /dev/tty.usbmodemYYYY

Test in safe stages first (keep a hand near the power switch):
    python pick_pen.py ... --hover-only     # find pen, hover ~5 cm above it, stop
    python pick_pen.py ... --align-only     # + wrist-camera line-up and roll, but never lowers
    python pick_pen.py ... --no-lift        # + lowers and closes, but doesn't lift
    python pick_pen.py ...                  # the whole pick, with up to --tries attempts

How it works:
  FIND     head camera, YOLOE. Picks the best pen whose predicted arm target is INSIDE the green
           calibrated area; stops if every pen is outside it.
  HOVER    arm moves to the target with the gripper open, --hover (5 cm) above grasp height.
  ALIGN    small pan / reach corrections until the pen sits where wrist_calibration.py taught
           (tolerance --tol); wrist roll turns to match the pen's angle on screen (small angle
           noise is ignored, --roll-deadband). While roughly over the pen it sinks (--sink per
           step) down to --commit above grasp height - closer means the camera sees it better.
           Losing the pen from view down there means it slid UNDER the gripper: it grasps
           instead of starting over.
           If the arm walks AWAY from the pen here, add --flip-x and/or --flip-y once.
  GRAB     lowers to the taught grasp height, closes to --close-grip, lifts.
  CHECK    head camera looks at the pen's old spot. Still a pen there -> open up, try again
           (--tries times, then give up).

Thicker things (markers): --open-grip 60  (or whatever you taught, see wrist_calib.json).
ESC always stops the arm where it is and quits. Wheels are never driven.
"""
import argparse
import json
import math
import os
import time

import cv2
import numpy as np

from pen_detector import PenDetector, cam_index, draw, open_cam
from table_map import TableMap
from xle_common import JOINTS, START_X, START_Y, STOP_WHEELS, HeadHold, LeftArm, TermKeys, connect_robot


class Mover:
    """Feeds the arm its target in small steps so every move is slow and smooth."""

    def __init__(self, arm):
        self.arm, self.queue = arm, []

    def go(self, x=None, y=None, pitch=None, pan=None, roll=None, grip=None, steps=35):
        a = self.arm
        cur = (a.x, a.y, a.pitch, a.target["shoulder_pan"], a.target["wrist_roll"], a.target["gripper"])
        goal = tuple(g if g is not None else c
                     for c, g in zip(cur, (x, y, pitch, pan, roll, grip)))
        self.queue = [tuple(c + (g - c) * (i + 1) / steps for c, g in zip(cur, goal))
                      for i in range(max(1, steps))]

    def tick(self):
        if self.queue:
            x, y, pitch, pan, roll, grip = self.queue.pop(0)
            self.arm.pitch = pitch            # before set_xy: the wrist coupling reads it there
            self.arm.set_xy(x, y)
            self.arm.target["shoulder_pan"] = pan
            self.arm.target["wrist_roll"] = roll
            self.arm.target["gripper"] = grip
        return not self.queue


def wrap90(a):
    """Wrap an angle difference to [-90, 90) - a pen looks the same turned 180 degrees."""
    return (a + 90.0) % 180.0 - 90.0


def main():
    ap = argparse.ArgumentParser(description="XLeRobot: pick up a pen (head camera + left wrist camera).")
    ap.add_argument("--port1", required=True, help="bus with left arm + head")
    ap.add_argument("--port2", required=True, help="bus with right arm + wheels")
    ap.add_argument("--id", default=None, help="name of your saved motor calibration (found by itself if you only have one)")
    ap.add_argument("--head-cam", default="head", help="number, or saved name like head")
    ap.add_argument("--wrist-cam", default="left_wrist", help="number, or saved name like left_wrist")
    ap.add_argument("--calib", default="head_calib.json")
    ap.add_argument("--wrist-calib", default="wrist_calib.json")
    ap.add_argument("--backend", choices=["yoloe", "yoloe-pf", "oiv7", "gdino"], default="yoloe")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--wrist-conf", type=float, default=None,
                    help="looser detection threshold for the wrist camera only (default: same as --conf)")
    # stages
    ap.add_argument("--hover-only", action="store_true", help="stop after hovering above the pen")
    ap.add_argument("--align", action="store_true", help="line up with the wrist camera before descending "
                    "(default: trust the head camera, descend and close blind)")
    ap.add_argument("--align-only", action="store_true", help="line up with the wrist camera but never lower")
    ap.add_argument("--no-lift", action="store_true", help="lower and close, but don't lift")
    # tuning
    ap.add_argument("--hover", type=float, default=0.05, help="metres above grasp height to hover (default 5 cm)")
    ap.add_argument("--open-grip", type=float, default=None, help="gripper opening; default = what wrist_calibration taught")
    ap.add_argument("--close-grip", type=float, default=-15.0, help="gripper value that counts as closed "
                    "(negative = squeeze past the contact point so the pen can't slip)")
    ap.add_argument("--tol", type=float, default=0.05, help="align tolerance in image offset units")
    ap.add_argument("--sink", type=float, default=0.006, help="metres to sink per correction once roughly over the pen")
    ap.add_argument("--commit", type=float, default=0.02, help="metres above grasp height where aligning ends; losing "
                    "sight of the pen this low (it slides under the gripper) commits to the grasp instead of retrying")
    ap.add_argument("--roll-deadband", type=float, default=6.0, help="ignore wrist roll corrections smaller than this (degrees)")
    ap.add_argument("--pitch-down", type=float, default=10.0, help="tilt the gripper this many degrees further "
                    "DOWN when descending to grab (if it tilts the wrong way, use a negative number)")
    ap.add_argument("--max-roll-fixes", type=int, default=0, help="wrist roll corrections allowed per attempt "
                    "(default 0: the wrist NEVER turns - place the pencil to match the gripper's fixed "
                    "orientation; pass e.g. 10 to re-enable matching the pencil's angle)")
    ap.add_argument("--gain-x", type=float, default=3.0, help="pan degrees per unit of sideways error")
    ap.add_argument("--gain-y", type=float, default=0.02, help="reach metres per unit of forward error")
    ap.add_argument("--flip-x", action="store_true", help="invert the sideways correction")
    ap.add_argument("--flip-y", action="store_true", help="invert the forward correction")
    ap.add_argument("--no-roll-comp", action="store_true",
                    help="don't rotate wrist-camera errors by the current wrist roll")
    ap.add_argument("--tries", type=int, default=3)
    ap.add_argument("--handoff", action="store_true", help="after a successful pick, hold the pen out for "
                    "--handoff-wait seconds, then open the gripper")
    ap.add_argument("--handoff-wait", type=float, default=20.0, help="seconds to hold the pen out before releasing")
    ap.add_argument("--release", action="store_true", help="let the motors go limp when quitting")
    args = ap.parse_args()

    for f in (args.calib, args.wrist_calib):
        if not os.path.exists(f):
            raise SystemExit(f"Missing {f}. Run head_calibration.py then wrist_calibration.py first.")
    tmap = TableMap.load(args.calib)
    head_pose = tmap.c.get("head_pose")
    if not head_pose:
        raise SystemExit(f"{args.calib} has no head_pose - redo head_calibration.py.")
    wc = json.load(open(args.wrist_calib))
    open_grip = args.open_grip if args.open_grip is not None else wc["open_gripper"]
    grasp_y = wc["grasp_y"]
    commit_y = grasp_y + max(0.005, args.commit)
    calib_roll = float(np.median([s["wrist_roll"] for s in wc.get("samples", [])]) if wc.get("samples") else 0.0)
    print(f"head calib: {tmap.c['n_points']} spots | wrist calib: pen target "
          f"({wc['target_offset_x']:+.2f},{wc['target_offset_y']:+.2f}), grasp {grasp_y*100:.1f}cm, "
          f"gripper open {open_grip:.0f}")

    det = PenDetector(None, PenDetector.WRITING_TOOLS, args.conf, backend=args.backend)
    head_cap = open_cam(cam_index(args.head_cam))
    wrist_cap = open_cam(cam_index(args.wrist_cam))
    robot = connect_robot(args.port1, args.port2, args.id, keep_torque=not args.release)
    term = TermKeys()

    state, attempt, settle = "FIND", 1, 0
    find_buf, target, pen_px = [], None, None
    align_ok_streak, align_lost, align_steps, align_seen, roll_fixes = 0, 0, 0, False, 0
    check_buf = []
    msg = ""

    try:
        obs = robot.get_observation()
        head = HeadHold(obs, head_pose)
        arm = LeftArm(obs)
        arm.go_start()
        mover = Mover(arm)
        mover.go(grip=open_grip, steps=20)

        while True:
            obs = robot.get_observation()
            arrived = mover.tick()           # one small step of the current move per loop
            robot.send_action({**arm.action(obs), **head.action(obs), **STOP_WHEELS})
            if settle:
                settle -= 1

            ok_h, hframe = head_cap.read()
            ok_w, wframe = wrist_cap.read()
            hdets = det.detect(hframe, "head") if ok_h else []
            wdets = det.detect(wframe, "left_wrist", conf=args.wrist_conf) if (ok_w and state in ("ALIGN", "DESCEND")) else []

            # ---------------- state machine (one small step per loop) ----------------
            if state == "FIND":
                msg = f"attempt {attempt}/{args.tries}: looking for a pen in reach"
                if settle or not arrived or head.error(obs) > 3:
                    pass                      # wait till the arm is parked and the head at its pose
                elif hdets:
                    best = next((d for d in hdets if tmap.predict(*d.center_px,
                                hframe.shape[1], hframe.shape[0])["inside"]), None)
                    if best is None:
                        msg = "pen(s) seen but OUTSIDE the green calibrated area - move one inside"
                        find_buf = []
                    else:
                        find_buf.append(best.center_px)
                        if len(find_buf) >= 5:
                            pen_px = tuple(np.median(np.array(find_buf), axis=0))
                            target = tmap.predict(*pen_px, hframe.shape[1], hframe.shape[0])
                            find_buf = []
                            arm.pitch = target["pitch"]
                            mover.go(x=target["x"], y=grasp_y + args.hover,
                                     pan=target["pan"], grip=open_grip, steps=45)
                            state, settle = "HOVER", 15
                            print(f"[pick] pen at head pixel ({pen_px[0]:.0f},{pen_px[1]:.0f}) -> "
                                  f"reach {target['x']*100:.1f}cm pan {target['pan']:+.1f}. Hovering.")

            elif state == "HOVER":
                msg = "moving to hover above the pen"
                if arrived and not settle:
                    if args.hover_only:
                        state, msg = "HOLD", "HOVER-ONLY done - ESC to finish"
                        print("[pick] hover-only: holding here. ESC to finish.")
                    elif args.align or args.align_only:
                        state, settle = "ALIGN", 5
                        align_ok_streak = align_lost = align_steps = roll_fixes = 0
                        align_seen = False
                    else:
                        # trust the head camera's aim: no wrist-camera check, just go get it
                        mover.go(y=grasp_y, pitch=arm.pitch + args.pitch_down,   # ramp the tilt all the way down
                                 grip=open_grip * 0.6, steps=22)
                        state, settle = "DESCEND", 10
                        print("[pick] hover reached - descending and closing, no wrist-camera check.")

            elif state == "ALIGN":
                msg = "lining up with the wrist camera"
                if settle or not arrived:
                    pass
                elif not wdets:
                    align_lost += 1
                    # low + already lined up once + pen gone from view = it slid under the gripper: commit
                    if align_lost > 15 and align_seen and arm.y <= commit_y + 0.005:
                        if args.align_only:
                            state, msg = "HOLD", "ALIGN-ONLY done (pen under gripper) - ESC to finish"
                            print("[pick] align-only: pen low and under the gripper, holding. ESC to finish.")
                        else:
                            mover.go(y=grasp_y, pitch=arm.pitch + args.pitch_down,
                                     grip=open_grip * 0.6, steps=22)   # pre-close + tilt on the way down
                            state, settle = "DESCEND", 10
                            print("[pick] pen out of wrist view but low and lined up - committing to grasp.")
                    elif align_lost > 60:
                        print("[pick] lost the pen in the wrist camera - starting over.")
                        state = "RETRY"
                else:
                    align_lost = 0
                    align_seen = True
                    d = wdets[0]
                    ex = d.offset_x - wc["target_offset_x"]
                    ey = d.offset_y - wc["target_offset_y"]
                    # the wrist camera turns with the wrist: rotate the error back to pan/reach axes
                    if not args.no_roll_comp:
                        th = math.radians(arm.target["wrist_roll"] - calib_roll)
                        ex, ey = ex * math.cos(th) - ey * math.sin(th), ex * math.sin(th) + ey * math.cos(th)
                    if abs(ex) < args.tol and abs(ey) < args.tol and arm.y <= commit_y + 0.005:
                        align_ok_streak += 1
                        if align_ok_streak >= 2:
                            if args.align_only:
                                state, msg = "HOLD", "ALIGN-ONLY done - ESC to finish"
                                print("[pick] align-only: lined up, holding. ESC to finish.")
                            else:
                                mover.go(y=grasp_y, pitch=arm.pitch + args.pitch_down,
                                         grip=open_grip * 0.6, steps=22)   # pre-close + tilt on the way down
                                state, settle = "DESCEND", 10
                                print("[pick] lined up - lowering to grasp height.")
                    else:
                        align_ok_streak = 0
                        align_steps += 1
                        if align_steps > 120:
                            print("[pick] can't line up (120 corrections) - starting over. "
                                  "If the arm moved AWAY from the pen, try --flip-x / --flip-y.")
                            state = "RETRY"
                        else:
                            sx = -1.0 if args.flip_x else 1.0
                            sy = -1.0 if args.flip_y else 1.0
                            # per-axis deadband: an axis already inside tolerance is left alone
                            dpan = 0.0 if abs(ex) < args.tol else max(-1.5, min(1.5, -sx * args.gain_x * ex))
                            dreach = 0.0 if abs(ey) < args.tol else max(-0.008, min(0.008, -sy * args.gain_y * ey))
                            droll = wrap90(d.angle_deg + wc["roll_minus_angle"] - arm.target["wrist_roll"])
                            if abs(droll) < args.roll_deadband or roll_fixes >= args.max_roll_fixes:
                                droll = 0.0   # don't chase angle noise; roll is frozen after its quota
                            else:
                                roll_fixes += 1
                            # funnel: always sink toward the commit height while the pen is in view,
                            # at half speed while the error is still large
                            dy = -args.sink if (abs(ex) < 2 * args.tol and abs(ey) < 2 * args.tol) else -args.sink / 2
                            mover.go(x=arm.x + dreach, y=max(commit_y, arm.y + dy),
                                     pan=arm.target["shoulder_pan"] + dpan,
                                     roll=arm.target["wrist_roll"] + max(-8, min(8, droll)), steps=6)
                            settle = 4

            elif state == "DESCEND":
                msg = "lowering to grasp height"
                if arrived and not settle:
                    mover.go(grip=args.close_grip, steps=7)   # snap shut - fingers are already half closed
                    state, settle = "CLOSE", 5
                    print("[pick] closing the gripper.")

            elif state == "CLOSE":
                msg = "closing the gripper"
                if arrived and not settle:
                    if args.no_lift:
                        state, msg = "HOLD", "NO-LIFT done (gripper closed) - ESC to finish"
                        print("[pick] no-lift: gripper closed on the pen, holding. ESC to finish.")
                    else:
                        mover.go(y=grasp_y + args.hover + 0.03, steps=35)
                        state, settle = "LIFT", 10
                        print("[pick] lifting.")

            elif state == "LIFT":
                msg = "lifting the pen"
                if arrived and not settle:
                    if args.handoff:
                        # straight to the offer - no trip back to start (that knocked the pen loose)
                        mover.go(x=0.25, y=0.0, pitch=0.0, pan=0.0, steps=50)   # full extension straight out
                        state, settle = "OFFER", 10
                        print("[pick] lifted - offering the pen. Tug it to take it.")
                    else:
                        mover.go(x=START_X, y=START_Y, pan=0.0, steps=45)   # clear the head's view
                        state, settle = "PARK", 15

            elif state == "PARK":
                msg = "moving clear to check the table"
                if arrived and not settle:
                    check_buf = []
                    state = "CHECK"

            elif state == "CHECK":
                msg = "head camera: is the pen gone?"
                if ok_h:
                    r = 60.0
                    still = any(math.hypot(d.center_px[0] - pen_px[0], d.center_px[1] - pen_px[1]) < r
                                for d in hdets)
                    check_buf.append(still)
                    if len(check_buf) >= 15:
                        if sum(check_buf) <= 4:
                            state, msg = "HOLD", "PICKED THE PEN UP - ESC to finish"
                            print("[pick] SUCCESS: the pen is gone from the table. ESC to finish.")
                        else:
                            print(f"[pick] the pen is still on the table (attempt {attempt}).")
                            state = "RETRY"

            elif state == "RETRY":
                attempt += 1
                if attempt > args.tries:
                    mover.go(x=START_X, y=START_Y, pan=0.0, grip=open_grip, steps=45)
                    state, msg = "HOLD", f"gave up after {args.tries} attempts - ESC to finish"
                    print(f"[pick] giving up after {args.tries} attempts. ESC to finish.")
                else:
                    mover.go(x=START_X, y=START_Y, pan=0.0, grip=open_grip, steps=45)
                    find_buf, pen_px, target = [], None, None
                    state, settle = "FIND", 30

            elif state == "OFFER":
                msg = "bringing the pen to you"
                if arrived and not settle:
                    offer_t0 = time.time()
                    print(f"[pick] holding the pen out - releasing in {args.handoff_wait:.0f}s. Take it!")
                    state = "WAIT_TAKE"

            elif state == "WAIT_TAKE":
                left = args.handoff_wait - (time.time() - offer_t0)
                msg = f"take the pen - letting go in {max(0, int(left))}s"
                if left <= 0:
                    mover.go(grip=open_grip, steps=8)
                    state, settle = "RELEASE", 5
                    print("[pick] time's up - opening the gripper.")

            elif state == "RELEASE":
                msg = "released"
                if arrived and not settle:
                    mover.go(x=START_X, y=START_Y, pan=0.0, grip=open_grip, steps=45)
                    state, msg = "HOLD", "HANDED THE PEN OVER - ESC to finish"
                    print("[pick] handed over! ESC to finish.")

            elif state == "HOLD":
                pass

            # ---------------- windows ----------------
            if ok_h:
                img = draw(hframe, hdets, "head")
                tmap.draw(img, hdets)
                if pen_px:
                    cv2.circle(img, (int(pen_px[0]), int(pen_px[1])), 8, (0, 255, 255), 2)
                cv2.putText(img, f"{state}: {msg}", (6, img.shape[0] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
                cv2.imshow("head", img)
            if ok_w:
                wimg = draw(wframe, wdets, "left_wrist")
                hh, ww = wimg.shape[:2]
                tu = int((wc["target_offset_x"] + 1) * ww / 2)
                tv = int((wc["target_offset_y"] + 1) * hh / 2)
                cv2.drawMarker(wimg, (tu, tv), (0, 200, 0), cv2.MARKER_TILTED_CROSS, 20, 2)
                cv2.putText(wimg, arm.text(), (6, hh - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
                cv2.imshow("left_wrist", wimg)

            if (cv2.waitKey(1) & 0xFF) == 27 or term.get() == chr(27):
                print("[pick] ESC - stopping where it is.")
                break
    finally:
        term.restore()
        head_cap.release()
        wrist_cap.release()
        cv2.destroyAllWindows()
        robot.disconnect()
        print("Done." + ("" if args.release else " Motors left stiff."))


if __name__ == "__main__":
    main()
