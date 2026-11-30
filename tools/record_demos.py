#!/usr/bin/env python3
"""
Name:        record_demos.py
Type:        tool
Robot:       XLeRobot
Purpose:     Record keyboard-teleop pickup demonstrations as a LeRobotDataset (head + left-wrist cameras),
             ready to train ACT / SmolVLA later. SPACE starts/stops an episode, y keeps it, u discards.
Run:         PYTHONPATH=. python tools/record_demos.py --port1 /dev/tty.usbmodem5B141137621 --port2 /dev/tty.usbmodem5B3E0900061 --id <robot id>
Hardware:    Bus 1 left arm (1-6) + head (7-8); head + left-wrist cameras; wheels never driven
Output:      LeRobotDataset under --root (default demos_pick_pencil/); optional --push to the HF hub
Depends on:  lerobot (datasets), robot/xle_common.py, tools/cam_ids.py (repo root on PYTHONPATH)
Status:      in progress (not confirmed recording a dataset on the robot yet)
Last tested: 2026-10-29

Record keyboard-teleop demonstrations of the pencil pick-up as a LeRobotDataset,
ready for training ACT / SmolVLA later.

    ./run record_demos.py --port1 /dev/tty.usbmodemXXXX --port2 /dev/tty.usbmodemYYYY

Cameras are resolved by their saved names (camera_map.json), so head/left_wrist are always
labelled correctly in the dataset no matter what numbers macOS gives them today.

Drive the arm exactly like the other scripts (click the "record" window first):
    w / s  reach out / in        a / d  up / down        q / e  turn (shoulder pan)
    z / x  pitch                 r / f  wrist roll       t / g  gripper open / close
    - / =  finer / coarser steps c      arm back to start
    j / l  and  i / k            head   ([ ] head step)
Recording keys:
    SPACE  start episode / stop it (nothing is saved yet!)
    y      after stopping: KEEP the episode (this is what saves it)
    u      throw the episode away - while recording OR at the keep/discard question
    ESC    quit (an unsaved episode is discarded, kept ones stay)

Afterwards, list or delete saved episodes yourself with:  ./run manage_demos.py

One EPISODE = one complete pick: start with the arm at start pose and the pencil placed,
press SPACE, drive until the pencil is lifted, press SPACE again. Vary the pencil's spot
between episodes. 30-50 good episodes is a solid first dataset; fewer sloppy ones beat
none, but delete obvious messes with u rather than saving them.

The dataset lives in --root (default demos_pick_pencil/) and can be appended to by
re-running with the same --root. --push uploads it to the Hugging Face hub at the end.
"""
import argparse
import os
import time

import cv2
import numpy as np

from cam_ids import resolve as cam_resolve
from xle_common import JOINTS, STOP_WHEELS, HeadHold, LeftArm, TermKeys, connect_robot, hold_arms_action


def main():
    ap = argparse.ArgumentParser(description="Record XLeRobot pencil pick-up demos with keyboard teleop.")
    ap.add_argument("--port1", required=True, help="bus with left arm + head")
    ap.add_argument("--port2", required=True, help="bus with right arm + wheels")
    ap.add_argument("--id", default=None, help="name of your saved motor calibration")
    ap.add_argument("--repo-id", default="ellie/xlerobot-pick-pencil", help="dataset name (hub-style user/name)")
    ap.add_argument("--root", default="demos_pick_pencil", help="local folder for the dataset")
    ap.add_argument("--task", default="Pick up the pencil and lift it.", help="task text stored with every frame")
    ap.add_argument("--fps", type=int, default=15, help="control + recording rate")
    ap.add_argument("--right-wrist", action="store_true", help="also record the right wrist camera")
    ap.add_argument("--pose", default="head_pose.json", help="head pose to hold (ignored if missing)")
    ap.add_argument("--push", action="store_true", help="push the dataset to the Hugging Face hub when quitting")
    ap.add_argument("--release", action="store_true", help="let the motors go limp when quitting")
    args = ap.parse_args()

    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.utils.feature_utils import build_dataset_frame, hw_to_dataset_features

    cam_names = ["head", "left_wrist"] + (["right_wrist"] if args.right_wrist else [])
    cameras = {n: OpenCVCameraConfig(index_or_path=cam_resolve(n), fps=30, width=640, height=480)
               for n in cam_names}
    robot = connect_robot(args.port1, args.port2, args.id, keep_torque=not args.release, cameras=cameras)
    term = TermKeys()

    features = {**hw_to_dataset_features(robot.action_features, "action"),
                **hw_to_dataset_features(robot.observation_features, "observation")}
    if os.path.exists(args.root):
        dataset = LeRobotDataset.resume(args.repo_id, root=args.root,
                                        image_writer_threads=4 * len(cam_names))
        print(f"[rec] continuing dataset in {args.root}: {dataset.num_episodes} episodes so far")
    else:
        dataset = LeRobotDataset.create(args.repo_id, args.fps, features, root=args.root,
                                        robot_type=robot.name, image_writer_threads=4 * len(cam_names))
        print(f"[rec] new dataset in {args.root}")

    head_pose = None
    if os.path.exists(args.pose):
        import json
        head_pose = json.load(open(args.pose))

    recording, pending, ep_frames, dt = False, False, 0, 1.0 / args.fps
    try:
        obs = robot.get_observation()
        head = HeadHold(obs, head_pose)
        arm = LeftArm(obs)
        arm.go_start()
        print("[rec] SPACE starts/stops an episode, then y keeps it / u discards it. ESC quits.")

        next_t = time.perf_counter()
        while True:
            obs = robot.get_observation()
            action = {**hold_arms_action(obs), **arm.action(obs), **head.action(obs), **STOP_WHEELS}
            robot.send_action(action)

            if recording:
                frame = {**build_dataset_frame(dataset.features, obs, "observation"),
                         **build_dataset_frame(dataset.features, action, "action"),
                         "task": args.task}
                dataset.add_frame(frame)
                ep_frames += 1

            # ---------------- window ----------------
            tiles = []
            for n in cam_names[:2]:
                img = obs.get(n)
                if img is not None:
                    tiles.append(cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), (480, 360)))
            if tiles:
                img = np.hstack(tiles)
                col = (0, 0, 255) if recording else (0, 200, 255) if pending else (0, 200, 0)
                status = (f"REC episode {dataset.num_episodes + 1}  frame {ep_frames}" if recording else
                          f"episode done ({ep_frames / args.fps:.0f}s) - y KEEP / u discard" if pending else
                          f"idle - {dataset.num_episodes} episodes saved - SPACE to record")
                cv2.rectangle(img, (0, 0), (img.shape[1], 28), (0, 0, 0), -1)
                cv2.putText(img, status, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
                cv2.putText(img, arm.text(), (8, img.shape[0] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
                cv2.imshow("record", img)

            key = cv2.waitKey(1) & 0xFF
            ch = chr(key) if key not in (0, 255) else term.get()
            if ch is not None:
                if ch == chr(27):
                    break
                elif ch == " ":
                    if recording:
                        recording, pending = False, True
                        print(f"[rec] episode stopped ({ep_frames / args.fps:.0f}s): y to KEEP it, u to discard.")
                    elif not pending:   # SPACE does nothing at the keep/discard question
                        recording, ep_frames = True, 0
                        print(f"[rec] RECORDING episode {dataset.num_episodes + 1} - SPACE to stop, u to discard.")
                elif ch == "y" and pending:
                    pending = False
                    print(f"[rec] saving episode {dataset.num_episodes + 1} ({ep_frames} frames)...")
                    dataset.save_episode()
                    print(f"[rec] saved. {dataset.num_episodes} episodes total.")
                elif ch == "u" and (recording or pending):
                    recording = pending = False
                    dataset.clear_episode_buffer()
                    print("[rec] episode discarded.")
                elif arm.handle_key(ch) or head.handle_key(ch):
                    pass

            next_t += dt
            pause = next_t - time.perf_counter()
            if pause > 0:
                time.sleep(pause)
            else:
                next_t = time.perf_counter()   # fell behind, don't try to catch up
    finally:
        term.restore()
        if recording or pending:
            dataset.clear_episode_buffer()
            print("[rec] unsaved episode discarded.")
        cv2.destroyAllWindows()
        robot.disconnect()
        # flush the buffered episode metadata; without this the dataset can't be read back
        dataset.finalize()
        print(f"[rec] done: {dataset.num_episodes} episodes in {args.root}")
        if args.push and dataset.num_episodes:
            print("[rec] pushing to the Hugging Face hub...")
            dataset.push_to_hub()


if __name__ == "__main__":
    main()
