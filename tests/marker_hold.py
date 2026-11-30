#!/usr/bin/env python3
"""
Name:        marker_hold.py
Type:        test
Robot:       XLeRobot
Purpose:     Grips a marker with one arm and resists pulls; logs grip slip, load and
             arm movement, and detects when the marker is pulled out.
Run:         python tests/marker_hold.py --port /dev/tty.usbmodemXXXX [--gain 1.0] [--squeeze 120]
Hardware:    One arm bus: arm motors 1-5, gripper 6 (port 1 = left arm, port 2 = right arm)
Output:      marker_hold_log.csv, summary printed at the end
Depends on:  scservo_sdk (feetech-servo-sdk)
Status:      works (grip too weak with bare 3D-printed jaws; needs grip pads)
Last tested: 2026-11-08

marker_hold.py - XLeRobot arm grips a marker and resists pulls.

How it resists:
  * Gripper: aims a little past the point where the jaws touched the marker,
    so it keeps squeezing. If a pull starts forcing the jaws open, it squeezes
    harder (up to a cap). If the jaws suddenly close past the marker, the
    marker was pulled out, and the gripper stops squeezing.
  * Arm joints: hold the pose you set. When pulled, each joint pushes back
    extra in proportion to how far it was moved (--gain), on top of the
    servo's own position hold.

Uses raw servo positions (0-4095), so no LeRobot calibration file is needed.
Changes no EEPROM settings: the gripper torque cap and overload protection
from the LeRobot setup stay in place.

Run (close the teleop script first; only one program can use a port):
  conda activate lerobot
  ls /dev/tty.usbmodem*
  python tests/marker_hold.py --port /dev/tty.usbmodemXXXX

Stop: Ctrl+C (gripper opens to release the marker, arm keeps holding).
Log:  marker_hold_log.csv (one row per loop)
"""

import argparse
import csv
import sys
import time

import scservo_sdk as scs

# ---------------- STS3215 registers ----------------
ADDR_MAX_TORQUE = 16      # EEPROM (only read here)
ADDR_MODE = 33            # 0 = position mode
ADDR_TORQUE_ENABLE = 40
ADDR_GOAL_POS = 42
ADDR_TORQUE_LIMIT = 48    # RAM
ADDR_PRESENT_POS = 56     # position(2), speed(2), load(2)
ADDR_TEMP = 63

BAUD = 1_000_000
ARM_IDS = [1, 2, 3, 4, 5]
GRIPPER_ID = 6
NAMES = {1: "shoulder_pan", 2: "shoulder_lift", 3: "elbow_flex",
         4: "wrist_flex", 5: "wrist_roll", 6: "gripper"}

# ---------------- Tuning ----------------
SQUEEZE = 120         # ticks past contact the gripper aims for (~10.5 deg)
SQUEEZE_MAX = 300     # never aim more than this past contact
SLIP_GAIN = 2.0       # extra squeeze per tick the jaws are forced open
SLIP_WARN = 15        # ticks of jaw opening that counts as "slipping"
LOST_TICKS = 60       # jaws closing this far past the marker = marker gone
BOOST_MAX = 150       # cap on extra push-back per arm joint, ticks
PULL_ERR = 15         # arm joint moved this many ticks = being pulled
PULL_LOAD = 300       # or load above 30% = being pulled
TEMP_LIMIT = 60       # deg C: release and stop above this
LOOP_HZ = 50

TICK_DEG = 360 / 4096
ERR_BITS = {0x01: "voltage", 0x02: "angle sensor", 0x04: "overheat",
            0x08: "overcurrent", 0x20: "overload protection"}


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


class Bus:
    def __init__(self, port_name):
        self.port = scs.PortHandler(port_name)
        if not self.port.openPort():
            sys.exit(f"Could not open {port_name}. Is the teleop script still running?")
        if not self.port.setBaudRate(BAUD):
            sys.exit("Could not set baud rate")
        self.pkt = scs.PacketHandler(0)
        self.errors = {}

    def _ok(self, mid, comm, err):
        if comm != scs.COMM_SUCCESS:
            return False
        if err:
            self.errors[mid] = err
        return True

    def ping(self, mid):
        _, comm, _ = self.pkt.ping(self.port, mid)
        return comm == scs.COMM_SUCCESS

    def read1(self, mid, addr):
        v, comm, err = self.pkt.read1ByteTxRx(self.port, mid, addr)
        return v if self._ok(mid, comm, err) else None

    def read2(self, mid, addr):
        v, comm, err = self.pkt.read2ByteTxRx(self.port, mid, addr)
        return v if self._ok(mid, comm, err) else None

    def write1(self, mid, addr, v):
        comm, err = self.pkt.write1ByteTxRx(self.port, mid, addr, int(v))
        return self._ok(mid, comm, err)

    def write2(self, mid, addr, v):
        comm, err = self.pkt.write2ByteTxRx(self.port, mid, addr, int(v))
        return self._ok(mid, comm, err)

    def state(self, mid):
        """Returns (position ticks, load in 0.1% of max torque) or None."""
        data, comm, err = self.pkt.readTxRx(self.port, mid, ADDR_PRESENT_POS, 6)
        if not self._ok(mid, comm, err) or len(data) < 6:
            return None
        pos = data[0] | (data[1] << 8)
        raw = data[4] | (data[5] << 8)
        load = raw & 0x3FF
        return pos, (-load if raw & 0x400 else load)

    def lock(self, mid, goal):
        """Hold a motor at goal with its full allowed torque."""
        self.write2(mid, ADDR_GOAL_POS, clamp(goal, 0, 4095))
        cap = self.read2(mid, ADDR_MAX_TORQUE)
        if cap:
            self.write2(mid, ADDR_TORQUE_LIMIT, cap)
        self.write1(mid, ADDR_TORQUE_ENABLE, 1)

    def report_errors(self):
        for mid, err in self.errors.items():
            names = [n for bit, n in ERR_BITS.items() if err & bit] or [hex(err)]
            print(f"\n  ! {NAMES.get(mid, mid)} reports: {', '.join(names)}")
        self.errors.clear()


def read_pos(bus, mid):
    for _ in range(5):
        s = bus.state(mid)
        if s:
            return s[0]
        time.sleep(0.02)
    sys.exit(f"Could not read {NAMES[mid]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True, help="e.g. /dev/tty.usbmodem58FA0...")
    ap.add_argument("--gain", type=float, default=1.0,
                    help="extra push-back on arm joints (0 = plain hold)")
    ap.add_argument("--squeeze", type=int, default=SQUEEZE,
                    help="ticks past contact the gripper aims for")
    args = ap.parse_args()

    bus = Bus(args.port)
    ids = ARM_IDS + [GRIPPER_ID]
    missing = [m for m in ids if not bus.ping(m)]
    if missing:
        sys.exit(f"No answer from motor IDs {missing} on {args.port}")
    side = ("left arm (port 1)" if bus.ping(7)
            else "right arm (port 2)" if bus.ping(9) else "arm")
    print(f"Found motors 1-6: {side}")

    for m in ids:
        if bus.read1(m, ADDR_MODE) != 0:
            sys.exit(f"{NAMES[m]} is not in position mode; run the XLeRobot setup first")
    cap = bus.read2(GRIPPER_ID, ADDR_MAX_TORQUE)
    if cap is not None:
        print(f"Gripper torque cap: {cap / 10:.0f}% (motor protection from the LeRobot setup)")

    # ---- Setup ----
    input("\n1) SUPPORT THE ARM with your hand, then press Enter to make it limp... ")
    for m in ids:
        bus.write1(m, ADDR_TORQUE_ENABLE, 0)

    input("2) Pose the arm, open the gripper wide, keep supporting the arm, press Enter... ")
    hold = {m: read_pos(bus, m) for m in ARM_IDS}
    open_pos = read_pos(bus, GRIPPER_ID)
    for m in ARM_IDS:
        bus.lock(m, hold[m])
    print("   Arm locked in place.")

    input("3) Put the marker between the jaws, close them onto it by hand, press Enter... ")
    contact = read_pos(bus, GRIPPER_ID)
    if abs(contact - open_pos) < 50:
        sys.exit("Gripper barely moved between open and closed. Rerun and open it wider in step 2.")
    direction = 1 if contact > open_pos else -1
    bus.lock(GRIPPER_ID, contact + direction * args.squeeze)
    time.sleep(1.0)
    settled = read_pos(bus, GRIPPER_ID)
    print(f"   Gripping. Jaws settled {direction * (settled - contact):+d} ticks past first contact.")
    print("\nPull on the marker (start gentle). Ctrl+C to stop.\n")

    # ---- Hold loop ----
    f = open("marker_hold_log.csv", "w", newline="")
    log = csv.writer(f)
    log.writerow(["time_s", "grip_pos", "grip_goal", "grip_slip_ticks", "grip_load_pct",
                  "max_arm_err_ticks", "max_arm_load_pct", "pull", "marker_lost"])

    t0 = time.time()
    last_print = last_temp = 0.0
    lost, lost_at = False, None
    pulls, was_pulled = 0, False
    peak = {"slip": 0, "arm_err": 0, "arm_load": 0, "grip_load": 0}
    gpos, gload, slip, goal = settled, 0, 0, contact + direction * args.squeeze

    try:
        while True:
            loop_start = time.time()
            t = loop_start - t0

            # Arm joints: hold pose, push back harder the further they're moved
            max_err = max_load = 0
            for m in ARM_IDS:
                s = bus.state(m)
                if not s:
                    continue
                pos, load = s
                err = hold[m] - pos
                boost = clamp(args.gain * err, -BOOST_MAX, BOOST_MAX)
                bus.write2(m, ADDR_GOAL_POS, clamp(hold[m] + boost, 0, 4095))
                max_err = max(max_err, abs(err))
                max_load = max(max_load, abs(load))

            # Gripper: keep squeezing, squeeze harder if forced open
            s = bus.state(GRIPPER_ID)
            if s:
                gpos, gload = s
                slip = direction * (settled - gpos)   # + = jaws forced open
                if not lost and -slip > LOST_TICKS:
                    lost, lost_at = True, t
                    goal = gpos
                    bus.write2(GRIPPER_ID, ADDR_GOAL_POS, goal)   # stop squeezing air
                    print(f"\n  MARKER LOST at {t:.1f} s (jaws closed past it)")
                if not lost:
                    extra = clamp(SLIP_GAIN * max(0, slip), 0, SQUEEZE_MAX - args.squeeze)
                    goal = clamp(contact + direction * (args.squeeze + extra), 0, 4095)
                    bus.write2(GRIPPER_ID, ADDR_GOAL_POS, goal)

            pulled = max_err > PULL_ERR or max_load > PULL_LOAD or slip > SLIP_WARN
            if pulled and not was_pulled:
                pulls += 1
            was_pulled = pulled

            peak["slip"] = max(peak["slip"], slip)
            peak["arm_err"] = max(peak["arm_err"], max_err)
            peak["arm_load"] = max(peak["arm_load"], max_load)
            peak["grip_load"] = max(peak["grip_load"], abs(gload))

            log.writerow([f"{t:.3f}", gpos, goal, slip, f"{gload / 10:.1f}",
                          max_err, f"{max_load / 10:.1f}", int(pulled), int(lost)])

            if t - last_temp > 1.0:
                last_temp = t
                for m in ids:
                    temp = bus.read1(m, ADDR_TEMP)
                    if temp is not None and temp >= TEMP_LIMIT:
                        print(f"\n  {NAMES[m]} at {temp} C - stopping to protect it")
                        raise KeyboardInterrupt
                bus.report_errors()

            if t - last_print > 0.25:
                last_print = t
                status = "MARKER LOST" if lost else ("PULL" if pulled else "holding")
                print(f"\r  jaw slip {slip:+4d}  grip load {gload / 10:+5.1f}%  "
                      f"arm moved {max_err:3d} ticks  arm load {max_load / 10:5.1f}%  "
                      f"{status:12s}", end="", flush=True)

            time.sleep(max(0.0, 1 / LOOP_HZ - (time.time() - loop_start)))

    except KeyboardInterrupt:
        pass
    finally:
        f.close()
        bus.write2(GRIPPER_ID, ADDR_GOAL_POS, open_pos)   # release the marker
        dur = time.time() - t0
        print("\n\n--- Summary ---")
        print(f"Duration:           {dur:.1f} s")
        print(f"Pulls detected:     {pulls}")
        print(f"Max jaw slip:       {peak['slip']} ticks ({peak['slip'] * TICK_DEG:.1f} deg)")
        print(f"Max gripper load:   {peak['grip_load'] / 10:.1f}%")
        print(f"Max arm movement:   {peak['arm_err']} ticks ({peak['arm_err'] * TICK_DEG:.1f} deg)")
        print(f"Max arm load:       {peak['arm_load'] / 10:.1f}%")
        print(f"Marker held:        {'NO, lost at %.1f s' % lost_at if lost else 'yes'}")
        print("Log saved to marker_hold_log.csv")

    try:
        input("\nGripper opened. SUPPORT THE ARM, then press Enter to turn torque off "
              "(Ctrl+C to leave it holding)... ")
        for m in ids:
            bus.write1(m, ADDR_TORQUE_ENABLE, 0)
        print("Torque off.")
    except KeyboardInterrupt:
        print("\nLeft torque on; the arm keeps holding.")
    bus.port.closePort()


if __name__ == "__main__":
    main()
