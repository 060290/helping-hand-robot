#!/usr/bin/env python3
"""
Name:        pen_dectector.py
Type:        archive
Robot:       XLeRobot
Purpose:     OLD, misspelled copy of the pen detector: single "pen" text prompt only, no YOLOE backends,
             no camera-name lookup, older camera opener. Superseded by vision/pen_detector.py. Kept as
             history; do not use.
Run:         (do not use; see vision/pen_detector.py)
Hardware:    Head and left-wrist USB cameras
Output:      Live windows; prints detections
Depends on:  ultralytics (YOLOE), opencv-python, numpy
Status:      archive (replaced by vision/pen_detector.py)
Last tested: superseded

Stage 1 for XLeRobot pen pick-up: find the pen with YOLOE (open-vocabulary, text prompt "pen")
in the HEAD camera and the LEFT WRIST camera at the same time.

For every camera it reports the best pen:
  - where it is:   offset_x / offset_y from the image centre, -1..+1 (right / down are positive)
  - which way it points: angle of the pen's long axis in degrees, 0 = horizontal, 90 = vertical
  - how big it is: fraction of the image it covers (bigger = closer)
The PenDetector class is what the later stages (drive to the pen, grasp) will import.

Run (camera indices shuffle when you re-plug USB, so pass the ones you see today):
    python pen_detector.py --head 0 --wrist 1
    python pen_detector.py --wrist 1                 # wrist only
    python pen_detector.py --image some_photo.jpg    # test on a photo, no robot needed
Keys:  q = quit   s = save a snapshot of each window   p = print the latest detections

First run downloads the YOLOE weights and a text encoder (~250 MB), so be online.
"""
import argparse
import math
import time
from dataclasses import dataclass, asdict

import cv2
import numpy as np


# ---------------------------------------------------------------- detection result
@dataclass
class PenDetection:
    camera: str
    label: str
    confidence: float
    center_px: tuple        # (u, v) pixel centre of the pen
    offset_x: float         # -1 (left edge) .. +1 (right edge)
    offset_y: float         # -1 (top edge) .. +1 (bottom edge)
    angle_deg: float        # long axis on screen: 0 = horizontal, 90 = vertical, increasing clockwise
    length_px: float        # long side of the pen's outline
    width_px: float         # short side
    area_frac: float        # mask area / image area (bigger = closer)
    box: tuple              # (x1, y1, x2, y2)
    from_mask: bool         # True if angle/size came from the segmentation mask


# ---------------------------------------------------------------- detector
class PenDetector:
    def __init__(self, model_name="yoloe-11s-seg.pt", prompts=("pen",), conf=0.25, device=None, imgsz=640):
        from ultralytics import YOLOE
        self.prompts = list(prompts)
        self.conf = conf
        self.imgsz = imgsz
        self.device = device or self._pick_device()
        self.model = YOLOE(model_name)
        try:                                   # YOLOE-11 / v8 style
            self.model.set_classes(self.prompts, self.model.get_text_pe(self.prompts))
        except TypeError:                      # newer Ultralytics accepts names only
            self.model.set_classes(self.prompts)
        print(f"YOLOE ready: {model_name}, prompts={self.prompts}, device={self.device}")

    @staticmethod
    def _pick_device():
        try:
            import torch
            if torch.backends.mps.is_available():
                return "mps"
            if torch.cuda.is_available():
                return 0
        except Exception:
            pass
        return "cpu"

    def detect(self, frame, camera="cam"):
        """Return a list of PenDetection, best (highest confidence) first."""
        h, w = frame.shape[:2]
        res = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        out = []
        if res.boxes is None or len(res.boxes) == 0:
            return out
        masks = res.masks.data.cpu().numpy() if res.masks is not None else None
        for i, box in enumerate(res.boxes):
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            conf = float(box.conf[0])
            label = res.names[int(box.cls[0])]
            det = None
            if masks is not None and i < len(masks):
                det = self._from_mask(masks[i], w, h, camera, label, conf, (x1, y1, x2, y2))
            if det is None:
                det = self._from_box(w, h, camera, label, conf, (x1, y1, x2, y2))
            out.append(det)
        out.sort(key=lambda d: d.confidence, reverse=True)
        keep = []                              # drop near-duplicate boxes of the same object
        for d in out:
            if all(self._iou(d.box, k.box) < 0.7 for k in keep):
                keep.append(d)
        return keep

    @staticmethod
    def _iou(a, b):
        ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        inter = ix * iy
        union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / union if union > 0 else 0.0

    @staticmethod
    def _angle_of(rect):
        (_, _), (rw, rh), ang = rect           # OpenCV angle belongs to the "width" side
        if rw < rh:
            ang += 90.0
        return ang % 180.0, max(rw, rh), min(rw, rh)

    def _from_mask(self, mask, w, h, camera, label, conf, box):
        m = (mask > 0.5).astype(np.uint8)
        if m.shape != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        c = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(c) < 20:
            return None
        rect = cv2.minAreaRect(c)
        ang, L, W = self._angle_of(rect)
        mom = cv2.moments(c)
        u, v = (mom["m10"] / mom["m00"], mom["m01"] / mom["m00"]) if mom["m00"] else rect[0]
        return PenDetection(camera, label, conf, (round(u, 1), round(v, 1)),
                            round((u - w / 2) / (w / 2), 3), round((v - h / 2) / (h / 2), 3),
                            round(ang, 1), round(L, 1), round(W, 1),
                            round(float(m.sum()) / (w * h), 4), tuple(round(b, 1) for b in box), True)

    @staticmethod
    def _from_box(w, h, camera, label, conf, box):
        x1, y1, x2, y2 = box
        u, v = (x1 + x2) / 2, (y1 + y2) / 2
        bw, bh = x2 - x1, y2 - y1
        ang = 0.0 if bw >= bh else 90.0        # a box can't tell diagonal from straight
        return PenDetection(camera, label, conf, (round(u, 1), round(v, 1)),
                            round((u - w / 2) / (w / 2), 3), round((v - h / 2) / (h / 2), 3),
                            ang, round(max(bw, bh), 1), round(min(bw, bh), 1),
                            round(bw * bh / (w * h), 4), tuple(round(b, 1) for b in box), False)


# ---------------------------------------------------------------- drawing
def draw(frame, dets, title):
    img = frame.copy()
    h, w = img.shape[:2]
    cv2.drawMarker(img, (w // 2, h // 2), (200, 200, 200), cv2.MARKER_CROSS, 24, 1)
    for k, d in enumerate(dets):
        col = (0, 200, 0) if k == 0 else (0, 160, 255)
        x1, y1, x2, y2 = map(int, d.box)
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
        u, v = map(int, d.center_px)
        dx = math.cos(math.radians(d.angle_deg)) * d.length_px / 2
        dy = math.sin(math.radians(d.angle_deg)) * d.length_px / 2
        cv2.line(img, (int(u - dx), int(v - dy)), (int(u + dx), int(v + dy)), (255, 0, 255), 2)
        cv2.circle(img, (u, v), 4, (255, 0, 255), -1)
        label = f"{d.label} {d.confidence:.2f}  {d.angle_deg:.0f} deg" + ("" if d.from_mask else " (box)")
        cv2.putText(img, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    status = f"{title}: " + (f"offset x {dets[0].offset_x:+.2f}  y {dets[0].offset_y:+.2f}  size {dets[0].area_frac*100:.1f}%"
                             if dets else "no pen")
    cv2.rectangle(img, (0, 0), (w, 24), (0, 0, 0), -1)
    cv2.putText(img, status, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return img


def open_cam(idx, width=640, height=480):
    cap = cv2.VideoCapture(idx)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {idx}. Try another index (cameras shuffle on re-plug).")
    return cap


def main():
    ap = argparse.ArgumentParser(description="YOLOE pen detector for XLeRobot (head + left wrist).")
    ap.add_argument("--head", type=int, help="head camera index (yours was 0)")
    ap.add_argument("--wrist", type=int, help="LEFT wrist camera index (yours was 1)")
    ap.add_argument("--image", help="run on a photo instead of cameras")
    ap.add_argument("--model", default="yoloe-11s-seg.pt", help="yoloe-11s/m/l-seg.pt (bigger = slower, more accurate)")
    ap.add_argument("--prompt", default="pen", help='comma list, e.g. "pen,marker,pencil"')
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    det = PenDetector(args.model, [p.strip() for p in args.prompt.split(",") if p.strip()], args.conf)

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            raise SystemExit(f"Can't read {args.image}")
        dets = det.detect(frame, "image")
        for d in dets:
            print(asdict(d))
        out = args.image.rsplit(".", 1)[0] + "_pens.jpg"
        cv2.imwrite(out, draw(frame, dets, "image"))
        print(f"{len(dets)} pen(s). Saved {out}")
        return

    cams = {}
    if args.head is not None:
        cams["head"] = open_cam(args.head)
    if args.wrist is not None:
        cams["left_wrist"] = open_cam(args.wrist)
    if not cams:
        raise SystemExit("Give --head and/or --wrist camera indices, or --image.")

    latest, t0, n = {}, time.time(), 0
    try:
        while True:
            for name, cap in cams.items():
                ok, frame = cap.read()
                if not ok:
                    continue
                dets = det.detect(frame, name)
                latest[name] = dets[0] if dets else None
                cv2.imshow(name, draw(frame, dets, name))
            n += 1
            if time.time() - t0 >= 2.0:
                fps = n / (time.time() - t0)
                summary = "  |  ".join(
                    f"{k}: " + (f"x {v.offset_x:+.2f} y {v.offset_y:+.2f} ang {v.angle_deg:.0f} size {v.area_frac*100:.1f}%"
                                if v else "no pen") for k, v in latest.items())
                print(f"[{fps:4.1f} loops/s] {summary}")
                t0, n = time.time(), 0
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("p"):
                for k, v in latest.items():
                    print(k, asdict(v) if v else None)
            if key == ord("s"):
                stamp = time.strftime("%H%M%S")
                for name, cap in cams.items():
                    ok, frame = cap.read()
                    if ok:
                        cv2.imwrite(f"{name}_{stamp}.jpg", frame)
                print(f"Saved snapshots *_{stamp}.jpg")
    finally:
        for cap in cams.values():
            cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
