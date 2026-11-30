#!/usr/bin/env python3
"""
Name:        xle_common.py
Type:        library
Robot:       XLeRobot
Purpose:     Shared helpers the head scripts import: connect to the two-wheel XLeRobot (loading the saved
             motor calibration, never starting a new one), hold the head at a saved pose, jog the left arm
             with the teleop keys and kinematics, and keep the wheels stopped.
Run:         not run directly; imported by tools/head_lock.py and tools/head_calibration.py
Hardware:    Both buses via the XLerobot2Wheels robot (left arm + head on bus 1; wheels never commanded)
Output:      none (library)
Depends on:  lerobot (xlerobot_2wheels module), the SO101 kinematics copied in-file from robot/SO101Robot.py
Status:      in progress (used by the head scripts; the full connect path is not yet confirmed on hardware)
Last tested: not tested on hardware

Shared helpers for the XLeRobot pen pick-up scripts (head_lock.py, head_calibration.py, later stages).

- connect_robot(): opens the XLeRobot 2-wheel robot the same way the official keyboard teleop does
- HeadHold:        keeps head_motor_1 / head_motor_2 at one saved pose (the "stationary" reference camera)
- LeftArm:         small keyboard jog for the LEFT arm, same keys + same IK as the official teleop
                   (w/s = reach out/in, a/d = up/down, q/e = turn, z/x = pitch, r/f = wrist roll, t/g = gripper)

The wheels are never driven by these scripts (every action asks for 0 speed).

The two-link inverse kinematics below is copied from XLeRobot's software/src/model/SO101Robot.py
(Apache-2.0, Vector-Wangel/XLeRobot) so this file doesn't depend on that package's other imports.
"""
import json
import math
import os

# ---------------------------------------------------------------- robot import
_IMPORT_ERROR = None
try:                                   # XLeRobot plugin install (what the official teleop imports)
    from lerobot_robot_xlerobot_2wheels import XLerobot2Wheels, XLerobot2WheelsConfig
except ImportError as e1:
    try:                               # module copied into the installed LeRobot package
        from lerobot.robots.xlerobot_2wheels import XLerobot2Wheels, XLerobot2WheelsConfig
    except ImportError as e2:
        XLerobot2Wheels = XLerobot2WheelsConfig = None
        _IMPORT_ERROR = f"{e1} | {e2}"


def connect_robot(port1, port2, robot_id="my_xlerobot_2wheels_lab", keep_torque=True):
    """Connect like examples/4_xlerobot_2wheels_teleop_keyboard.py.
    port1 = bus with the LEFT arm + head motors, port2 = right arm + wheels.
    keep_torque=True -> motors stay stiff after the script ends, so the head keeps its pose."""
    if XLerobot2Wheels is None:
        raise SystemExit(
            "Can't import lerobot_robot_xlerobot_2wheels. Activate the env you use for the XLeRobot teleop\n"
            "(conda activate lerobot) and install the plugin:  pip install -e XLeRobot/software/plugins/"
            f"lerobot_robot_xlerobot_2wheels\nOriginal error: {_IMPORT_ERROR}")
    cfg = XLerobot2WheelsConfig(id=robot_id, port1=port1, port2=port2,
                                disable_torque_on_disconnect=not keep_torque)
    robot = XLerobot2Wheels(cfg)
    # Never start a NEW motor calibration from these scripts: only use the one you already saved.
    fpath = robot.calibration_fpath
    if not fpath.is_file():
        others = sorted(p.stem for p in fpath.parent.glob("*.json")) if fpath.parent.exists() else []
        raise SystemExit(
            f"No saved motor calibration called '{robot_id}' (looked for {fpath}).\n"
            + (f"Saved calibrations in that folder: {others}\nRe-run with  --id {others[0]}" if others else
               "No saved calibrations in that folder. Look in ~/.cache/huggingface/lerobot/calibration/robots/"))
    print(f"Using your saved motor calibration: {fpath}\n>>> When asked, just press ENTER (do NOT type c). <<<")
    robot.connect()
    return robot


STOP_WHEELS = {"x.vel": 0.0, "theta.vel": 0.0}


# ---------------------------------------------------------------- kinematics (from SO101Robot.py)
class SO101Kinematics:
    def __init__(self, l1=0.1159, l2=0.1350):
        self.l1, self.l2 = l1, l2

    def inverse_kinematics(self, x, y):
        l1, l2 = self.l1, self.l2
        theta1_offset = math.atan2(0.028, 0.11257)
        theta2_offset = math.atan2(0.0052, 0.1349) + theta1_offset
        r = math.sqrt(x ** 2 + y ** 2)
        r_max, r_min = l1 + l2, abs(l1 - l2)
        if r > r_max:
            x, y, r = x * r_max / r, y * r_max / r, r_max
        if 0 < r < r_min:
            x, y, r = x * r_min / r, y * r_min / r, r_min
        cos_t2 = max(-1.0, min(1.0, -(r ** 2 - l1 ** 2 - l2 ** 2) / (2 * l1 * l2)))
        theta2 = math.pi - math.acos(cos_t2)
        theta1 = math.atan2(y, x) + math.atan2(l2 * math.sin(theta2), l1 + l2 * math.cos(theta2))
        j2 = max(-0.1, min(3.45, theta1 + theta1_offset))
        j3 = max(-0.2, min(math.pi, theta2 + theta2_offset))
        return 90 - math.degrees(j2), math.degrees(j3) - 90
    # (The repo's forward_kinematics is not the exact inverse of this IK, so these scripts track the
    #  arm's x/y themselves, exactly like the official teleop does.)


# ---------------------------------------------------------------- head
HEAD_MOTORS = ("head_motor_1", "head_motor_2")


class HeadHold:
    """Holds the head at a target pose. Jog with j/l (motor 1) and i/k (motor 2)."""

    def __init__(self, obs, pose=None, kp=0.81, step=2.0):
        self.kp, self.step = kp, step
        self.target = {m: float(obs.get(f"{m}.pos", 0.0)) for m in HEAD_MOTORS}
        if pose:
            self.target.update({m: float(pose[m]) for m in HEAD_MOTORS if m in pose})

    def handle_key(self, ch):
        moves = {"j": ("head_motor_1", +1), "l": ("head_motor_1", -1),
                 "i": ("head_motor_2", +1), "k": ("head_motor_2", -1)}
        if ch in moves:
            m, sgn = moves[ch]
            self.target[m] += sgn * self.step
            return True
        if ch == "[":
            self.step = max(0.5, self.step / 2)
            print(f"[head] step {self.step}")
            return True
        if ch == "]":
            self.step = min(10.0, self.step * 2)
            print(f"[head] step {self.step}")
            return True
        return False

    def action(self, obs):
        out = {}
        for m in HEAD_MOTORS:
            cur = float(obs[f"{m}.pos"])
            out[f"{m}.pos"] = cur + self.kp * (self.target[m] - cur)
        return out

    def error(self, obs):
        return max(abs(self.target[m] - float(obs[f"{m}.pos"])) for m in HEAD_MOTORS)

    def save(self, path):
        with open(path, "w") as f:
            json.dump({m: round(self.target[m], 3) for m in HEAD_MOTORS}, f, indent=2)
        print(f"[head] saved pose {self.target} -> {path}")


def load_head_pose(path):
    if not os.path.exists(path):
        raise SystemExit(f"No {path} yet. Run head_lock.py first and press 's' to save the head pose.")
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------- left arm jog
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
START_X, START_Y = 0.1629, 0.1131   # the teleop's zero pose, in metres (x = reach out, y = height)


class LeftArm:
    """Same control as the official teleop's SimpleTeleopArm, driven by single key presses."""

    def __init__(self, obs, kp=0.81, degree_step=3.0, xy_step=0.0081):
        self.kin = SO101Kinematics()
        self.kp, self.degree_step, self.xy_step = kp, degree_step, xy_step
        self.target = {j: float(obs[f"left_arm_{j}.pos"]) for j in JOINTS}
        self.x, self.y, self.pitch = START_X, START_Y, 0.0

    # --- moves
    def go_start(self):
        """Teleop's zero pose (arm folded forward). Call once at startup, like the teleop does."""
        self.target = {j: 0.0 for j in JOINTS}
        self.x, self.y, self.pitch = START_X, START_Y, 0.0

    def set_xy(self, x, y):
        self.x, self.y = x, y
        j2, j3 = self.kin.inverse_kinematics(x, y)
        self.target["shoulder_lift"], self.target["elbow_flex"] = j2, j3
        self._couple()

    def _couple(self):
        # wrist_flex keeps the gripper at a constant pitch while the arm moves (teleop rule)
        self.target["wrist_flex"] = -self.target["shoulder_lift"] - self.target["elbow_flex"] + self.pitch

    def handle_key(self, ch):
        ds, xs = self.degree_step, self.xy_step
        joint_keys = {"q": ("shoulder_pan", +ds), "e": ("shoulder_pan", -ds),
                      "r": ("wrist_roll", +ds), "f": ("wrist_roll", -ds),
                      "t": ("gripper", +ds), "g": ("gripper", -ds)}
        xy_keys = {"w": (+xs, 0), "s": (-xs, 0), "a": (0, +xs), "d": (0, -xs)}
        if ch in joint_keys:
            j, d = joint_keys[ch]
            self.target[j] += d
        elif ch in xy_keys:
            dx, dy = xy_keys[ch]
            self.set_xy(self.x + dx, self.y + dy)
        elif ch in ("z", "x"):
            self.pitch += ds if ch == "z" else -ds
            self._couple()
        elif ch == "c":
            self.go_start()
        elif ch == "-":
            self.xy_step, self.degree_step = max(0.002, self.xy_step / 2), max(0.75, self.degree_step / 2)
            print(f"[arm] fine steps: xy {self.xy_step*1000:.1f} mm, joints {self.degree_step}")
        elif ch == "=":
            self.xy_step, self.degree_step = min(0.0162, self.xy_step * 2), min(6.0, self.degree_step * 2)
            print(f"[arm] coarse steps: xy {self.xy_step*1000:.1f} mm, joints {self.degree_step}")
        else:
            return False
        return True

    def action(self, obs):
        out = {}
        for j in JOINTS:
            cur = float(obs[f"left_arm_{j}.pos"])
            out[f"left_arm_{j}.pos"] = cur + self.kp * (self.target[j] - cur)
        return out

    def state(self):
        return {"x": round(self.x, 4), "y": round(self.y, 4), "pitch": round(self.pitch, 2),
                **{j: round(self.target[j], 2) for j in JOINTS}}

    def text(self):
        return (f"arm reach {self.x*100:.1f}cm  height {self.y*100:.1f}cm  pan {self.target['shoulder_pan']:+.0f}"
                f"  pitch {self.pitch:+.0f}  roll {self.target['wrist_roll']:+.0f}  grip {self.target['gripper']:.0f}")


def hold_arms_action(obs):
    """Hold both arms exactly where they are (used once at startup by scripts that don't jog the arm)."""
    return {k: float(v) for k, v in obs.items()
            if (k.startswith("left_arm_") or k.startswith("right_arm_")) and k.endswith(".pos")}
