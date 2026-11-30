#!/usr/bin/env python3
"""
Name:        table_map.py
Type:        library
Robot:       XLeRobot
Purpose:     Turns a head-camera pixel into a left-arm target (reach, pan, height) using the spots recorded
             by head_calibration.py; fits the mapping and draws the in-reach zone.
Run:         not run directly; imported by tools/head_calibration.py, tools/head_lock.py, vision/pen_detector.py
Hardware:    none (pure geometry on a saved calibration)
Output:      none (library); reads/writes head_calib.json via the callers
Depends on:  numpy, opencv-python
Status:      works (pixel->arm math unit-tested in chat; not yet exercised on the robot)
Last tested: 2026-10-23 (synthetic data only)

Head-camera pixel  ->  left-arm target, learned from the spots you record with head_calibration.py.

For each spot we know: where the pen was in the head image (u, v) and where the arm had to be to sit
right above it (reach x, height y, shoulder_pan, pitch). We fit a smooth surface (2nd-order polynomial;
straight-line fit if you only have 3-5 spots) for each of reach / pan / height, so any new pen pixel gives
an arm target. The fit is only trusted INSIDE the area your spots cover (the green outline).

Valid only while the head is at the pose saved in the calibration (head_lock.py / head_pose.json).
"""
import json
import math

import cv2
import numpy as np


def _feats(u, v, w, h, kind):
    a, b = u / w - 0.5, v / h - 0.5
    if kind == "quad":
        return np.array([1.0, a, b, a * a, a * b, b * b])
    return np.array([1.0, a, b])


def fit(points, w, h):
    """points: list of dicts with u, v, x, pan, y, pitch. Returns (calib dict, report str)."""
    n = len(points)
    if n < 3:
        raise ValueError("need at least 3 spots (6+ recommended, 9 is best)")
    kind = "quad" if n >= 7 else "lin"   # quad has 6 unknowns: need a spare spot to check it
    A = np.stack([_feats(p["u"], p["v"], w, h, kind) for p in points])
    calib = {"image_size": [w, h], "kind": kind, "n_points": n, "coef": {}}
    lines = [f"{n} spots, {'curved (2nd-order)' if kind == 'quad' else 'straight-line'} fit"]
    for key, unit, scale in (("x", "mm", 1000), ("pan", "", 1), ("y", "mm", 1000)):
        t = np.array([p[key] for p in points])
        c, *_ = np.linalg.lstsq(A, t, rcond=None)
        calib["coef"][key] = c.tolist()
        fit_err = np.abs(A @ c - t)
        # leave-one-out: how wrong is each spot when it is NOT used for the fit (honest error)
        loo = []
        if n > A.shape[1]:
            for i in range(n):
                m = np.arange(n) != i
                ci, *_ = np.linalg.lstsq(A[m], t[m], rcond=None)
                loo.append(abs(A[i] @ ci - t[i]))
        name = {"x": "reach", "pan": "pan", "y": "height"}[key]
        s = f"  {name:6s}: avg fit error {fit_err.mean()*scale:.1f}{unit}"
        if loo:
            s += f", check error (leave-one-out) avg {np.mean(loo)*scale:.1f}{unit}  worst {np.max(loo)*scale:.1f}{unit}"
        lines.append(s)
    calib["pitch"] = float(np.mean([p["pitch"] for p in points]))
    calib["hull"] = cv2.convexHull(np.array([[p["u"], p["v"]] for p in points], np.float32)).reshape(-1, 2).tolist()
    calib["range"] = {k: [float(min(p[k] for p in points)), float(max(p[k] for p in points))]
                      for k in ("x", "pan", "y")}
    calib["points"] = points
    return calib, "\n".join(lines)


class TableMap:
    def __init__(self, calib):
        self.c = calib
        self.w, self.h = calib["image_size"]
        self.hull = np.array(calib["hull"], np.float32)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(json.load(f))

    def predict(self, u, v, w=None, h=None):
        """Arm target for a pen at head pixel (u, v). w/h = size of the frame (u, v) came from."""
        if w and h and (w, h) != (self.w, self.h):
            u, v = u * self.w / w, v * self.h / h
        f = _feats(u, v, self.w, self.h, self.c["kind"])
        out = {k: float(f @ np.array(self.c["coef"][k])) for k in ("x", "pan", "y")}
        out["pitch"] = self.c["pitch"]
        out["inside"] = len(self.hull) >= 3 and cv2.pointPolygonTest(self.hull, (float(u), float(v)), True) >= -15
        return out

    def draw(self, img, dets):
        """Green outline = area covered by your calibration spots; text = arm target for each pen."""
        h, w = img.shape[:2]
        sx, sy = w / self.w, h / self.h
        if len(self.hull) >= 3:
            poly = (self.hull * [sx, sy]).astype(np.int32)
            over = img.copy()
            cv2.fillPoly(over, [poly], (0, 160, 0))
            cv2.addWeighted(over, 0.15, img, 0.85, 0, img)
            cv2.polylines(img, [poly], True, (0, 200, 0), 2)
        for p in self.c.get("points", []):
            cv2.circle(img, (int(p["u"] * sx), int(p["v"] * sy)), 3, (0, 200, 0), -1)
        for k, d in enumerate(dets):
            t = self.predict(*d.center_px, w, h)
            col = (0, 220, 0) if t["inside"] else (0, 0, 255)
            msg = (f"arm: reach {t['x']*100:.1f}cm pan {t['pan']:+.0f} "
                   + ("IN REACH" if t["inside"] else "OUTSIDE calibrated area"))
            u, v = map(int, d.center_px)
            cv2.putText(img, msg, (max(0, u - 120), min(h - 8, v + 22)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
        return img
