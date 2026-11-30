#!/usr/bin/env python3
"""
Name:        cam_ids.py
Type:        tool
Robot:       XLeRobot
Purpose:     Save each camera under a fixed name (head, left_wrist, right_wrist) keyed to its USB unique ID,
             so scripts find the right camera even when macOS reshuffles the index numbers.
Run:         python tools/cam_ids.py
             python tools/cam_ids.py --save head=3 left_wrist=2 right_wrist=1
             python tools/cam_ids.py --check
Hardware:    USB cameras on the powered hub (macOS; reads AVFoundation unique IDs)
Output:      camera_map.json; a check window
Depends on:  pyobjc-framework-AVFoundation, opencv-python; tools/find_cameras.py for --check
Status:      works
Last tested: 2026-10-27

Give each robot camera a fixed NAME (head, left_wrist, right_wrist) so you never chase numbers again.

macOS numbers cameras 0, 1, 2, 3 in a list that can change when something is plugged in (an iPhone,
a re-plugged USB cable). But every camera also has a "unique ID" that is tied to the USB port it is in.
This saves  name -> unique ID  once, and finds the right number every time you start a script.

One-time setup (needs:  pip install pyobjc-framework-AVFoundation):
    python cam_ids.py                         # list cameras: number, name, unique ID
    python find_cameras.py                    # see which number is the head / left wrist / right wrist
    python cam_ids.py --save head=3 left_wrist=2 right_wrist=1
    python cam_ids.py --check                 # shows each saved camera's picture to confirm

After that, scripts accept the name instead of a number:
    python pen_detector.py --head head --wrist left_wrist
Rule: keep each camera in the SAME USB port. Moving a cable to another port changes its ID -> run --save again.
"""
import argparse
import json
import os
import sys

MAP_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "camera_map.json")


def list_devices():
    """Cameras in the same order OpenCV numbers them on macOS. Returns [(index, name, unique_id)]."""
    if sys.platform != "darwin":
        raise SystemExit("cam_ids.py is for macOS. On Linux use /dev/v4l/by-path/... paths instead.")
    try:
        import AVFoundation as AV
    except ImportError:
        raise SystemExit("Run:  python -m pip install pyobjc-framework-AVFoundation")
    devs = list(AV.AVCaptureDevice.devicesWithMediaType_(AV.AVMediaTypeVideo)) + \
        list(AV.AVCaptureDevice.devicesWithMediaType_(AV.AVMediaTypeMuxed))
    order = os.environ.get("CAM_ORDER", "id")    # OpenCV 4.x sorts by unique ID; CAM_ORDER=raw if not
    if order == "id":
        devs.sort(key=lambda d: str(d.uniqueID()))
    return [(i, str(d.localizedName()), str(d.uniqueID())) for i, d in enumerate(devs)]


def resolve(value):
    """'3' -> 3,  'head' -> whatever number the saved head camera has right now."""
    if value is None:
        return None
    if str(value).lstrip("-").isdigit():
        return int(value)
    if not os.path.exists(MAP_FILE):
        raise SystemExit(f"No {MAP_FILE}. Run:  python cam_ids.py --save head=N left_wrist=N")
    uid = json.load(open(MAP_FILE)).get(value)
    if uid is None:
        raise SystemExit(f"'{value}' is not in camera_map.json. Saved names: {list(json.load(open(MAP_FILE)))}")
    for i, _, u in list_devices():
        if u == uid:
            print(f"camera '{value}' is number {i} right now")
            return i
    raise SystemExit(f"Camera '{value}' is not plugged in (or moved to another USB port; then run --save again).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", nargs="+", metavar="NAME=NUMBER")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    devs = list_devices()
    for i, name, uid in devs:
        print(f"{i}: {name:30s} id {uid}")
    if args.save:
        m = json.load(open(MAP_FILE)) if os.path.exists(MAP_FILE) else {}
        for item in args.save:
            k, v = item.split("=")
            m[k] = devs[int(v)][2]
        json.dump(m, open(MAP_FILE, "w"), indent=2)
        print(f"saved {MAP_FILE}: {m}")
    if args.check:
        import cv2
        from find_cameras import try_open, label
        import numpy as np
        tiles = []
        for k in json.load(open(MAP_FILE)):
            cap, f = try_open(resolve(k))
            if f is not None:
                tiles.append(label(f, k))
            if cap:
                cap.release()
        if tiles:
            cv2.imshow("saved cameras (any key)", np.hstack(tiles))
            cv2.waitKey(0)


if __name__ == "__main__":
    main()
