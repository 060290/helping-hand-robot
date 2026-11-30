#!/usr/bin/env python3
"""
Name:        find_cameras.py
Type:        tool
Robot:       XLeRobot
Purpose:     Open each camera index in turn and show a labeled window, so you can tell which number is the
             head, left-wrist and right-wrist camera.
Run:         python tools/find_cameras.py            (scans indexes 0-7)
             python tools/find_cameras.py --both 3 2
Hardware:    USB cameras on the powered hub (no motors)
Output:      cam_<n>.jpg per working camera; a combined preview window
Depends on:  opencv-python, numpy
Status:      works
Last tested: 2026-10-23

Find which camera number is which (head, left wrist, right wrist, laptop).

    python find_cameras.py            # tries numbers 0-7 one at a time
    python find_cameras.py --both 0 2 # opens two at once, like pen_detector does

It saves cam_0.jpg, cam_1.jpg, ... and shows one window with every camera that worked,
each labelled with its number. Press any key to close.
"""
import argparse
import sys

import cv2
import numpy as np


def try_open(i, w=640, h=480, mjpg=False, warmup=90):
    api = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    cap = cv2.VideoCapture(i, api)
    if not cap.isOpened():
        return None, None
    if mjpg:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    frame = None
    for _ in range(warmup):             # some USB cameras need 1-3 s before the first real frame
        ok, f = cap.read()
        if ok and f is not None:
            frame = f                   # keep it even if it is dark (lens covered / gripper closed)
            if f.mean() > 8:
                break
    return cap, frame


def label(f, text):
    f = cv2.resize(f, (320, 240))
    cv2.rectangle(f, (0, 0), (320, 30), (0, 0, 0), -1)
    cv2.putText(f, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=8)
    ap.add_argument("--both", type=int, nargs=2, help="open these two at the same time")
    ap.add_argument("--mjpg", action="store_true", help="ask for compressed video (helps two cameras on one hub)")
    args = ap.parse_args()

    tiles = []
    if args.both:
        caps = []
        for i in args.both:
            cap, f = try_open(i, mjpg=args.mjpg)
            caps.append(cap)
            print(f"camera {i}: " + ("OK" if f is not None else "opened but NO picture" if cap else "can't open"))
            if f is not None:
                cv2.imwrite(f"cam_{i}.jpg", f)
                tiles.append(label(f, f"camera {i} (together)"))
        for c in caps:
            if c:
                c.release()
    else:
        for i in range(args.max):
            cap, f = try_open(i, mjpg=args.mjpg)
            if cap is None:
                print(f"camera {i}: nothing")
                continue
            print(f"camera {i}: " + (f"OK  -> saved cam_{i}.jpg  (brightness {f.mean():.0f})" if f is not None else "opened but NO picture"))
            if f is not None:
                cv2.imwrite(f"cam_{i}.jpg", f)
                tiles.append(label(f, f"camera {i}"))
            cap.release()
    if not tiles:
        print("No pictures from any camera.")
        return
    while len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[k:k + 2]) for k in range(0, len(tiles), 2)]
    cv2.imshow("cameras (any key to close)", np.vstack(rows))
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
