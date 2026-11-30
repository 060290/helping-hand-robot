#!/usr/bin/env python3
"""
Name:        drive_straight_test.py
Type:        test
Robot:       XLeRobot
Purpose:     Drives both wheels at the same commanded speed and compares how far each
             actually turned (encoders), to check whether the base drives straight.
Run:         python tests/drive_straight_test.py [--port ...] [--correct] [--speed 1000] [--time 3]
Hardware:    Wheel bus (port 2): wheel 9 = right, wheel 10 = left
Output:      drive_straight_log.csv, results printed at the end
Depends on:  scservo_sdk (feetech-servo-sdk)
Status:      works (last run: wheels 0.54% apart, within the 1% "straight" limit)
Last tested: 2026-11-08

drive_straight_test.py - does the two-wheel XLeRobot base drive straight?

Drives both wheels at the same commanded speed for a few seconds, reads each
wheel's encoder the whole time, and reports how far each wheel actually
turned. If one wheel turns more than the other, the robot curves toward the
slower side.

Wheels (port 2): ID 9 = right, ID 10 = left. Forward = left negative,
right positive. The arm and head motors are not touched.

Run (close the teleop script first; only one program can use a port):
  conda activate lerobot
  python tests/drive_straight_test.py
  (port defaults to /dev/tty.usbmodem5B3E0900061; use --port to override)

Options:
  --speed 1000        wheel speed in encoder steps/s (4096 steps = 1 turn)
  --time 3            seconds to drive
  --reverse           drive backward instead
  --correct           keep both wheels matched using the encoders
  --wheel-diameter M  and --track M (wheel-to-wheel distance, meters)
                      to also get distance and heading drift

Stop any time: Ctrl+C (wheels stop immediately).
Log: drive_straight_log.csv
"""

import argparse
import csv
import math
import sys
import time

import scservo_sdk as scs

# ---------------- STS3215 registers ----------------
ADDR_MAX_TORQUE = 16
ADDR_MODE = 33            # 1 = velocity (wheel) mode
ADDR_TORQUE_ENABLE = 40
ADDR_GOAL_SPEED = 46
ADDR_TORQUE_LIMIT = 48
ADDR_LOCK = 55
ADDR_PRESENT_POS = 56     # position(2), speed(2), load(2)

BAUD = 1_000_000
RIGHT_ID, LEFT_ID = 9, 10
LEFT_SIGN, RIGHT_SIGN = -1, 1     # forward = left negative, right positive
TICKS_PER_REV = 4096
LOOP_HZ = 50
STRAIGHT_PCT = 1.0                # within this % difference counts as straight
KP = 2.0                          # --correct: speed change per tick of mismatch
MAX_ADJ = 0.2                     # --correct: never change a wheel by more than 20%


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def sign_mag(v):
    """STS speed uses bit 15 as the sign bit."""
    v = int(round(v))
    return (abs(v) & 0x7FFF) | (0x8000 if v < 0 else 0)


class Bus:
    def __init__(self, port_name):
        self.port = scs.PortHandler(port_name)
        if not self.port.openPort():
            sys.exit(f"Could not open {port_name}. Is the teleop script still running?")
        if not self.port.setBaudRate(BAUD):
            sys.exit("Could not set baud rate")
        self.pkt = scs.PacketHandler(0)

    def ping(self, mid):
        _, comm, _ = self.pkt.ping(self.port, mid)
        return comm == scs.COMM_SUCCESS

    def read1(self, mid, addr):
        v, comm, _ = self.pkt.read1ByteTxRx(self.port, mid, addr)
        return v if comm == scs.COMM_SUCCESS else None

    def read2(self, mid, addr):
        v, comm, _ = self.pkt.read2ByteTxRx(self.port, mid, addr)
        return v if comm == scs.COMM_SUCCESS else None

    def write1(self, mid, addr, v):
        self.pkt.write1ByteTxRx(self.port, mid, addr, int(v))

    def write2(self, mid, addr, v):
        self.pkt.write2ByteTxRx(self.port, mid, addr, int(v))

    def state(self, mid):
        """Returns (position 0-4095, speed in steps/s) or None."""
        data, comm, _ = self.pkt.readTxRx(self.port, mid, ADDR_PRESENT_POS, 6)
        if comm != scs.COMM_SUCCESS or len(data) < 6:
            return None
        pos = data[0] | (data[1] << 8)
        raw = data[2] | (data[3] << 8)
        speed = -(raw & 0x7FFF) if raw & 0x8000 else raw
        return pos, speed

    def set_speed(self, mid, steps_per_s):
        self.write2(mid, ADDR_GOAL_SPEED, sign_mag(steps_per_s))


class Odometer:
    """Counts total encoder ticks, handling the 4095 -> 0 wraparound."""
    def __init__(self, pos):
        self.last, self.total = pos, 0

    def update(self, pos):
        self.total += (pos - self.last + 2048) % 4096 - 2048
        self.last = pos


def read_pos(bus, mid):
    for _ in range(5):
        s = bus.state(mid)
        if s:
            return s[0]
        time.sleep(0.02)
    sys.exit(f"Could not read wheel ID {mid}")


def stop(bus):
    for mid in (LEFT_ID, RIGHT_ID):
        bus.set_speed(mid, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/tty.usbmodem5B3E0900061")
    ap.add_argument("--speed", type=float, default=1000)
    ap.add_argument("--time", type=float, default=3.0)
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--correct", action="store_true")
    ap.add_argument("--wheel-diameter", type=float, help="meters")
    ap.add_argument("--track", type=float, help="distance between the two wheels, meters")
    args = ap.parse_args()

    bus = Bus(args.port)
    if not (bus.ping(LEFT_ID) and bus.ping(RIGHT_ID)):
        sys.exit("Wheels (IDs 9 and 10) not found on this port. They're on port 2; try the other port.")
    print("Found wheels: ID 9 (right), ID 10 (left)")

    # Wheels must be in velocity mode (teleop sets this too)
    for mid in (LEFT_ID, RIGHT_ID):
        if bus.read1(mid, ADDR_MODE) != 1:
            print(f"  Wheel {mid} not in wheel mode; switching it")
            bus.write1(mid, ADDR_TORQUE_ENABLE, 0)
            bus.write1(mid, ADDR_LOCK, 0)
            bus.write1(mid, ADDR_MODE, 1)
            bus.write1(mid, ADDR_LOCK, 1)
        cap = bus.read2(mid, ADDR_MAX_TORQUE)
        if cap:
            bus.write2(mid, ADDR_TORQUE_LIMIT, cap)
        bus.set_speed(mid, 0)
        bus.write1(mid, ADDR_TORQUE_ENABLE, 1)

    direction = -1 if args.reverse else 1
    mode = "with encoder correction" if args.correct else "open loop (no correction)"
    print(f"\nTest: {'backward' if args.reverse else 'forward'}, {args.speed:.0f} steps/s, "
          f"{args.time:.1f} s, {mode}")
    input("Clear about 2 m in front of the robot (or prop it up so the wheels spin freely), "
          "then press Enter... ")
    for n in (3, 2, 1):
        print(f"  {n}...")
        time.sleep(1)

    left = Odometer(read_pos(bus, LEFT_ID))
    right = Odometer(read_pos(bus, RIGHT_ID))
    f = open("drive_straight_log.csv", "w", newline="")
    log = csv.writer(f)
    log.writerow(["time_s", "left_cmd", "right_cmd", "left_ticks_fwd", "right_ticks_fwd",
                  "left_speed", "right_speed", "mismatch_ticks"])

    left_cmd = right_cmd = args.speed
    left_speeds, right_speeds = [], []
    t0 = time.time()
    stalled_warned = False
    try:
        while True:
            loop_start = time.time()
            t = loop_start - t0
            if t >= args.time:
                break

            sl, sr = bus.state(LEFT_ID), bus.state(RIGHT_ID)
            if sl:
                left.update(sl[0])
                left_speeds.append(abs(sl[1]))
            if sr:
                right.update(sr[0])
                right_speeds.append(abs(sr[1]))

            lf = LEFT_SIGN * left.total * direction     # forward ticks, left wheel
            rf = RIGHT_SIGN * right.total * direction   # forward ticks, right wheel
            mismatch = lf - rf                          # + = left ahead

            if args.correct:
                adj = clamp(KP * mismatch, -MAX_ADJ * args.speed, MAX_ADJ * args.speed)
                left_cmd, right_cmd = args.speed - adj, args.speed + adj

            bus.set_speed(LEFT_ID, LEFT_SIGN * direction * left_cmd)
            bus.set_speed(RIGHT_ID, RIGHT_SIGN * direction * right_cmd)

            log.writerow([f"{t:.3f}", f"{left_cmd:.0f}", f"{right_cmd:.0f}", lf, rf,
                          sl[1] if sl else "", sr[1] if sr else "", mismatch])

            if t > 1.0 and not stalled_warned:
                for name, ticks in (("Left", lf), ("Right", rf)):
                    if abs(ticks) < 100:
                        print(f"  ! {name} wheel is barely turning; check its cable and power")
                        stalled_warned = True

            time.sleep(max(0.0, 1 / LOOP_HZ - (time.time() - loop_start)))
    except KeyboardInterrupt:
        print("\n  Stopped early.")
    finally:
        stop(bus)
        f.close()

    time.sleep(0.5)   # let the wheels coast to a stop, then count the coast too
    for odo, mid in ((left, LEFT_ID), (right, RIGHT_ID)):
        s = bus.state(mid)
        if s:
            odo.update(s[0])
    for mid in (LEFT_ID, RIGHT_ID):
        bus.write1(mid, ADDR_TORQUE_ENABLE, 0)
    bus.port.closePort()

    lf = LEFT_SIGN * left.total * direction
    rf = RIGHT_SIGN * right.total * direction

    print("\n--- Results ---")
    print(f"Left wheel:   {lf / TICKS_PER_REV:6.3f} turns  "
          f"(avg {sum(left_speeds) / max(1, len(left_speeds)):.0f} steps/s)")
    print(f"Right wheel:  {rf / TICKS_PER_REV:6.3f} turns  "
          f"(avg {sum(right_speeds) / max(1, len(right_speeds)):.0f} steps/s)")

    if lf <= 0 or rf <= 0:
        print("A wheel went backward or didn't turn: check the wheel direction signs at the top "
              "of the script.")
        return

    diff_pct = (lf - rf) / ((lf + rf) / 2) * 100
    print(f"Difference:   left turned {diff_pct:+.2f}% compared to right")
    if abs(diff_pct) <= STRAIGHT_PCT:
        print(f"Verdict:      STRAIGHT (wheels within {STRAIGHT_PCT:.0f}%)")
    else:
        side = "RIGHT" if diff_pct > 0 else "LEFT"
        print(f"Verdict:      curves {side} (the {'left' if diff_pct > 0 else 'right'} wheel "
              f"turned more)")
        if not args.correct:
            if diff_pct > 0:
                print(f"Trim to fix:  multiply LEFT wheel speed by {rf / lf:.3f}")
            else:
                print(f"Trim to fix:  multiply RIGHT wheel speed by {lf / rf:.3f}")
            print("              (or rerun with --correct to see encoder correction)")

    if args.wheel_diameter:
        circ = math.pi * args.wheel_diameter
        dl, dr = lf / TICKS_PER_REV * circ, rf / TICKS_PER_REV * circ
        dist = (dl + dr) / 2
        print(f"Distance:     {dist:.3f} m (by wheel encoders)")
        if args.track:
            heading = (dr - dl) / args.track          # radians, + = turned left
            sideways = dist * math.sin(heading / 2)
            print(f"Heading drift: {math.degrees(heading):+.1f} deg "
                  f"({'left' if heading > 0 else 'right'}), "
                  f"about {abs(sideways) * 100:.1f} cm sideways over the run")

    print("Log saved to drive_straight_log.csv")


if __name__ == "__main__":
    main()
