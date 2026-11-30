#!/usr/bin/env python3
"""
Name:        term_test.py
Type:        test
Robot:       XLeRobot
Purpose:     15-second check that single-key terminal input (xle_common.TermKeys) works, so the scripts can be
             driven from the terminal when macOS won't give the OpenCV window focus. No robot or camera needed.
Run:         PYTHONPATH=. python tests/term_test.py
Hardware:    none
Output:      prints each key you press; q or ESC quits
Depends on:  robot/xle_common.py (repo root on PYTHONPATH)
Status:      works
Last tested: 2026-10-29

15-second test of the terminal keys, no robot or camera needed:  ./run term_test.py
Type letters in the terminal; each one should print as  got: 'x'  immediately.
q or ESC quits early.
"""
import time

from xle_common import TermKeys

term = TermKeys()
print("Type keys for 15 seconds - each should print here. q or ESC quits.")
t0 = time.time()
try:
    while time.time() - t0 < 15:
        ch = term.get()
        if ch:
            print(f"got: {ch!r}")
            if ch in ("q", chr(27)):
                break
        time.sleep(0.02)
finally:
    term.restore()
print("done")
