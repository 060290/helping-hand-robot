#!/usr/bin/env python3
"""
Name:        find_bus.py
Type:        archive
Robot:       XLeRobot
Purpose:     Superseded by tools/scan_ports.py. Pings servo IDs 1-10 on every /dev/tty.usbmodem* port to
             tell which port is the left-arm/head bus and which is the right-arm/wheel bus.
Run:         python archive/find_bus.py
Hardware:    Both servo buses (read-only pings; never moves a motor)
Output:      One line per port with the IDs that answered
Depends on:  scservo_sdk (feetech-servo-sdk)
Status:      works, but kept only as history; use tools/scan_ports.py instead
Last tested: 2026-10-27

Which USB port is which XLeRobot motor bus?  Pings servo IDs 1-10 on every /dev/tty.usbmodem* port.

    python find_bus.py

port1 = the one with IDs 1-6 + 7, 8   (left arm + head)
port2 = the one with IDs 1-6 + 9, 10  (right arm + wheels)
Only reads; nothing moves. Robot must be powered on.
"""
import glob
import sys

try:
    import scservo_sdk as scs        # Feetech SDK that LeRobot uses (pip install feetech-servo-sdk)
except ImportError:
    sys.exit("Run:  python -m pip install feetech-servo-sdk")

ports = sys.argv[1:] or sorted(glob.glob("/dev/tty.usbmodem*") + glob.glob("/dev/ttyACM*"))
for port in ports:
    ph = scs.PortHandler(port)
    try:
        if not ph.openPort():
            print(f"{port}: can't open (another script using it?)")
            continue
    except Exception as e:
        print(f"{port}: can't open ({e})")
        continue
    ph.setBaudRate(1_000_000)
    pk = scs.PacketHandler(0)
    found = []
    for i in range(1, 11):
        _, res, _ = pk.ping(ph, i)
        if res == scs.COMM_SUCCESS:
            found.append(i)
    ph.closePort()
    if 7 in found or 8 in found:
        role = "-> port1  (left arm + HEAD)"
    elif 9 in found or 10 in found:
        role = "-> port2  (right arm + WHEELS)"
    elif found:
        role = "-> motors, but no head or wheel IDs"
    else:
        role = "-> no XLeRobot motors (not a motor board, or robot power is off)"
    print(f"{port}: IDs {found} {role}")
