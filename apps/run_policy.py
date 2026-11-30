#!/usr/bin/env python3
"""
Name:        run_policy.py
Type:        run
Robot:       XLeRobot
Purpose:     Run a trained ACT pick-up-the-pencil policy on the robot: loads the policy, parks the left arm
             at the demo start pose, holds the head at head_pose.json, then lets the policy drive the LEFT arm
             (wheels always 0, right arm held). ESC stops instantly.
Run:         PYTHONPATH=. python apps/run_policy.py --port1 /dev/tty.usbmodem5B141137621 --port2 /dev/tty.usbmodem5B3E0900061 --id <robot id>
Hardware:    Bus 1 left arm (1-6) + head (7-8); head + wrist cameras; wheels never driven
Output:      Live camera window; drives the arm; writes nothing
Depends on:  lerobot (policies), torch, robot/xle_common.py, tools/cam_ids.py; a trained policy + the demos dataset
Status:      in progress (not confirmed running a trained policy on the robot yet)
Last tested: 2026-10-29

Run the trained pick-up-the-pencil policy on the robot.

    ./run run_policy.py --port1 /dev/tty.usbmodemXXXX --port2 /dev/tty.usbmodemYYYY

Loads the ACT policy from the Hugging Face hub (--policy), opens the robot with the SAME
cameras the demos were recorded with (names resolved via camera_map.json), parks the left
arm at the demo start pose, holds the head at the saved pose, then lets the policy drive
the LEFT ARM at --fps. Everything else is pinned for safety: wheels always 0, right arm
held where it is, head held at head_pose.json (that's the view the policy trained on).

ESC in the camera window or in the terminal stops it instantly; motors stay stiff.
Keep a hand near the power switch on the first run.

--all-joints lets the policy drive the head too (not the wheels - never the wheels).
"""
import argparse
import json
import os
import time

import cv2
import numpy as np

from cam_ids import resolve as cam_resolve
from xle_common import JOINTS, STOP_WHEELS, HeadHold, LeftArm, TermKeys, connect_robot, hold_arms_action


def main():
    ap = argparse.ArgumentParser(description="Drive the XLeRobot left arm with a trained policy.")
    ap.add_argument("--port1", required=True, help="bus with left arm + head")
    ap.add_argument("--port2", required=True, help="bus with right arm + wheels")
    ap.add_argument("--id", default=None, help="name of your saved motor calibration")
    ap.add_argument("--policy", default="hellobello34/act-pick-pencil", help="hub repo or local checkpoint path")
    ap.add_argument("--dataset-root", default="demos_pick_pencil", help="the demos (for feature names/shapes)")
    ap.add_argument("--repo-id", default="hellobello34/xlerobot-pick-pencil")
    ap.add_argument("--task", default="Pick up the pencil and lift it.")
    ap.add_argument("--fps", type=int, default=15, help="control rate - keep it at the recording rate")
    ap.add_argument("--device", default=None, help="mps / cpu (default: mps if available)")
    ap.add_argument("--all-joints", action="store_true", help="policy drives head too, not just the left arm")
    ap.add_argument("--ensemble", type=float, default=None, metavar="COEFF",
                    help="ACT temporal ensembling (try 0.01): re-predict every step and blend - smoother, less twitchy")
    ap.add_argument("--pose", default="head_pose.json")
    ap.add_argument("--release", action="store_true", help="let the motors go limp when quitting")
    args = ap.parse_args()

    import torch
    from lerobot.common.control_utils import predict_action
    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from lerobot.policies import make_policy, make_pre_post_processors
    from lerobot.utils.feature_utils import build_dataset_frame

    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[policy] loading {args.policy} on {device}...")
    ds_meta = LeRobotDatasetMetadata(args.repo_id, root=args.dataset_root)
    policy_cfg = PreTrainedConfig.from_pretrained(args.policy)
    policy_cfg.pretrained_path = args.policy
    policy_cfg.device = device
    if args.ensemble:
        policy_cfg.temporal_ensemble_coeff = args.ensemble
        policy_cfg.n_action_steps = 1
    policy = make_policy(policy_cfg, ds_meta=ds_meta)
    policy.eval()
    pre, post = make_pre_post_processors(policy_cfg, pretrained_path=args.policy,
                                         preprocessor_overrides={"device_processor": {"device": device}})
    action_names = ds_meta.features["action"]["names"]
    cam_names = [k.split(".")[-1] for k in ds_meta.features if k.startswith("observation.images.")]
    print(f"[policy] ready. cameras: {cam_names}, {len(action_names)} action dims")

    cameras = {n: OpenCVCameraConfig(index_or_path=cam_resolve(n), fps=30, width=640, height=480)
               for n in cam_names}
    robot = connect_robot(args.port1, args.port2, args.id, keep_torque=not args.release, cameras=cameras)
    term = TermKeys()

    head_pose = json.load(open(args.pose)) if os.path.exists(args.pose) else None
    dt = 1.0 / args.fps
    try:
        obs = robot.get_observation()
        head = HeadHold(obs, head_pose)
        arm = LeftArm(obs)
        arm.go_start()
        policy.reset()

        print("[policy] moving the left arm to the demo start pose...")
        for _ in range(int(2.5 * args.fps)):          # ~2.5 s of smooth settling, like the demos began
            obs = robot.get_observation()
            robot.send_action({**hold_arms_action(obs), **arm.action(obs), **head.action(obs), **STOP_WHEELS})
            time.sleep(dt)

        print("[policy] policy is driving. ESC stops it.")
        next_t = time.perf_counter()
        while True:
            obs = robot.get_observation()
            obs_frame = build_dataset_frame(ds_meta.features, obs, "observation")
            pred = predict_action(obs_frame, policy, torch.device(device), pre, post,
                                  use_amp=False, task=args.task, robot_type=robot.name)
            vec = pred.detach().cpu().numpy().reshape(-1)      # (1, 16) -> 16 values
            pred = {n: float(v) for n, v in zip(action_names, vec)}

            action = {**hold_arms_action(obs), **head.action(obs)}      # pinned defaults
            action.update({k: v for k, v in pred.items() if k.startswith("left_arm_")})
            if args.all_joints:
                action.update({k: v for k, v in pred.items() if k.startswith("head_motor_")})
            action.update(STOP_WHEELS)                                   # wheels NEVER move
            robot.send_action(action)

            # ---------------- window ----------------
            tiles = [cv2.resize(cv2.cvtColor(obs[n], cv2.COLOR_RGB2BGR), (480, 360))
                     for n in cam_names[:2] if obs.get(n) is not None]
            if tiles:
                img = np.hstack(tiles)
                cv2.rectangle(img, (0, 0), (img.shape[1], 28), (0, 0, 0), -1)
                grip = pred.get("left_arm_gripper.pos", 0.0)
                cv2.putText(img, f"POLICY DRIVING - ESC stops | grip {grip:.0f}",
                            (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                cv2.imshow("policy", img)

            key = cv2.waitKey(1) & 0xFF
            if key == 27 or term.get() == chr(27):
                print("[policy] ESC - stopping where it is.")
                break

            next_t += dt
            pause = next_t - time.perf_counter()
            if pause > 0:
                time.sleep(pause)
            else:
                next_t = time.perf_counter()
    finally:
        term.restore()
        cv2.destroyAllWindows()
        robot.disconnect()
        print("Done." + ("" if args.release else " Motors left stiff."))


if __name__ == "__main__":
    main()
