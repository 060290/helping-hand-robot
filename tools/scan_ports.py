#!/usr/bin/env python3
"""
Name:        scan_ports.py
Type:        tool
Robot:       XLeRobot
Purpose:     Lists which servo IDs answer on each servo board, so you can tell which
             port is the left-arm/head bus and which is the right-arm/wheel bus.
Run:         python tools/scan_ports.py            (scans every servo board it finds)
             python tools/scan_ports.py /dev/tty.usbmodemXXXX /dev/tty.usbmodemYYYY
Hardware:    Both servo buses (read-only: only pings, never moves a motor)
Output:      One line per port, e.g.  /dev/ttyACM0 -> [1, 2, 3, 4, 5, 6, 7, 8]
Depends on:  scservo_sdk (feetech-servo-sdk)
Status:      works
Last tested: 2026-11-08

Expected result:
  Bus 1: [1, 2, 3, 4, 5, 6, 7, 8]    left arm (1-6) + head (7-8)
  Bus 2: [1, 2, 3, 4, 5, 6, 9, 10]   right arm (1-6) + wheels (9 = right, 10 = left)

Close the teleop script (or anything else using the ports) before running.
"""

import glob
import sys

import scservo_sdk as scs

BAUD = 1_000_000
MAX_ID = 20


def scan(port_name):
    port = scs.PortHandler(port_name)
    if not port.openPort():
        return None
    try:
        port.setBaudRate(BAUD)
        pkt = scs.PacketHandler(0)
        return [i for i in range(1, MAX_ID + 1) if pkt.ping(port, i)[1] == scs.COMM_SUCCESS]
    finally:
        port.closePort()


def main():
    ports = sys.argv[1:] or sorted(
        glob.glob("/dev/tty.usbmodem*") + glob.glob("/dev/ttyACM*") + glob.glob("/dev/xlerobot_*"))
    if not ports:
        sys.exit("No servo boards found. Check the USB cables and that the boards have power.")
    for p in ports:
        ids = scan(p)
        if ids is None:
            print(f"{p} -> could not open (another program may be using it)")
        elif not ids:
            print(f"{p} -> no motors answered (is the servo board powered?)")
        else:
            label = ""
            if {7, 8} <= set(ids):
                label = "  (left arm + head: bus 1)"
            elif {9, 10} <= set(ids):
                label = "  (right arm + wheels: bus 2)"
            print(f"{p} -> {ids}{label}")


if __name__ == "__main__":
    main()
