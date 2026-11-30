#!/usr/bin/env python3
"""
Name:        pen_detector.py
Type:        library
Robot:       XLeRobot
Purpose:     Finds pens/pencils/markers with YOLOE (open-vocabulary) in the head and left-wrist cameras;
             reports each detection's center, offset, angle and box, and (with --calib) its arm target.
             Backends: yoloe (default), yoloe-pf, oiv7, gdino. This is the correct, current detector
             (the misspelled archive/pen_dectector.py is the old single-prompt version).
Run:         python vision/pen_detector.py --head head --wrist left_wrist [--calib head_calib.json]
             python vision/pen_detector.py --image photo.jpg
Hardware:    Head and left-wrist USB cameras (no motors); camera names via tools/cam_ids.py
Output:      Live windows with overlays; prints detections; snapshots on 's'
Depends on:  ultralytics (YOLOE), opencv-python, numpy; optional table_map for --calib; cam_ids for names
Status:      works (YOLOE chosen as best; current Mac version)
Last tested: 2026-10-29

Stage 1 for XLeRobot pen pick-up: find the pen with YOLOE (open-vocabulary, text prompt "pen")
in the HEAD camera and the LEFT WRIST camera at the same time.

For every camera it reports the best pen:
  - where it is:   offset_x / offset_y from the image centre, -1..+1 (right / down are positive)
  - which way it points: angle of the pen's long axis in degrees, 0 = horizontal, 90 = vertical
  - how big it is: fraction of the image it covers (bigger = closer)
The PenDetector class is what the later stages (drive to the pen, grasp) will import.

Run (camera indices shuffle when you re-plug USB, so pass the ones you see today):
    python pen_detector.py --head 0 --wrist 2
    python pen_detector.py --backend oiv7 --head 0 --wrist 2      # YOLOv8 Open Images model, real "Pen" class
    python pen_detector.py --backend yoloe-pf --head 0 --wrist 2  # knows pen, pencil, crayon, fountain pen, chalk...
    python pen_detector.py --backend gdino --wrist 2              # Grounding DINO: pen/pencil/marker/highlighter (slow)
    python pen_detector.py --wrist 2                 # wrist only
    python pen_detector.py --image some_photo.jpg    # test on a photo, no robot needed
    python pen_detector.py --head 0 --wrist 2 --calib head_calib.json
        # after head_calibration.py: the head window also shows each pen's left-arm target
        # (reach / pan) and the green "in reach" area. Only right while the head is at the saved
        # pose, so run head_lock.py first (it leaves the head holding that pose).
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
    DEFAULT_MODELS = {"yoloe": "yoloe-11s-seg.pt", "oiv7": "yolov8m-oiv7.pt",
                      "yoloe-pf": "yoloe-11l-seg-pf.pt", "gdino": "IDEA-Research/grounding-dino-tiny"}
    # every name these models use for a writing tool
    WRITING_TOOLS = ["pen", "pencil", "marker", "highlighter", "crayon", "fountain pen", "ballpoint pen",
                     "felt-tip pen", "chalk", "writing brush", "stylus"]

    def __init__(self, model_name=None, prompts=("pen",), conf=0.25, device=None, imgsz=640, backend="yoloe"):
        self.backend = backend
        self.prompts = list(prompts)
        self.conf = conf
        self.imgsz = imgsz
        self.device = device or self._pick_device()
        model_name = model_name or self.DEFAULT_MODELS[backend]
        self.classes = None
        if backend == "yoloe":
            from ultralytics import YOLOE
            self.model = YOLOE(model_name)
            try:                               # YOLOE-11 / v8 style
                self.model.set_classes(self.prompts, self.model.get_text_pe(self.prompts))
            except TypeError:                  # newer Ultralytics accepts names only
                self.model.set_classes(self.prompts)
        elif backend == "oiv7":
            # Regular YOLOv8 trained on Open Images V7 (601 classes, "Pen" is one of them).
            from ultralytics import YOLO
            self.model = YOLO(model_name)
            wanted = {p.lower() for p in self.prompts}
            self.classes = [i for i, n in self.model.names.items() if n.lower() in wanted]
            if not self.classes:
                raise SystemExit(f"None of {self.prompts} are Open Images classes. Try --prompt Pen")
        elif backend == "yoloe-pf":
            # YOLOE "prompt-free": already knows ~4,600 object names. We keep only the writing tools.
            from ultralytics import YOLOE
            self.model = YOLOE(model_name)
            wanted = {p.lower() for p in self.prompts}
            self.classes = [i for i, n in self.model.names.items() if n.lower() in wanted]
            print("  writing-tool names this model knows:", [self.model.names[i] for i in self.classes])
            if not self.classes:
                raise SystemExit("None of the prompts are in the prompt-free vocabulary.")
        elif backend == "gdino":
            # Grounding DINO (Hugging Face transformers): strongest text-prompt detector, but slow.
            import os
            os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
            from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
            self.processor = AutoProcessor.from_pretrained(model_name)
            self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_name).to(
                "cuda:0" if self.device == 0 else self.device)
            self.text = ". ".join(p.lower() for p in self.prompts) + "."
        else:
            raise SystemExit(f"Unknown backend {backend}")
        print(f"{backend} ready: {model_name}, looking for {self.prompts}, device={self.device}")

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

    def _detect_gdino(self, frame, camera, conf=None):
        import torch
        from PIL import Image
        conf = self.conf if conf is None else conf
        h, w = frame.shape[:2]
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        dev = self.model.device
        inputs = self.processor(images=img, text=self.text, return_tensors="pt").to(dev)
        with torch.no_grad():
            outputs = self.model(**inputs)
        try:
            r = self.processor.post_process_grounded_object_detection(
                outputs, inputs.input_ids, threshold=conf, text_threshold=0.25, target_sizes=[(h, w)])[0]
        except TypeError:                      # older transformers
            r = self.processor.post_process_grounded_object_detection(
                outputs, inputs.input_ids, box_threshold=conf, text_threshold=0.25, target_sizes=[(h, w)])[0]
        labels = r.get("text_labels", r.get("labels"))
        out = []
        for box, score, lab in zip(r["boxes"].tolist(), r["scores"].tolist(), labels):
            box = tuple(float(v) for v in box)
            d = self._from_box(w, h, camera, str(lab) or "writing tool", float(score), box)
            ang = self._angle_from_roi(frame, box)
            if ang is not None:
                d.angle_deg = ang
            out.append(d)
        return out

    def detect(self, frame, camera="cam", conf=None):
        """Return a list of PenDetection, best (highest confidence) first.
        conf overrides the detector's threshold for this call (e.g. a looser wrist camera)."""
        conf = self.conf if conf is None else conf
        h, w = frame.shape[:2]
        if self.backend == "gdino":
            out = self._detect_gdino(frame, camera, conf)
            out.sort(key=lambda d: d.confidence, reverse=True)
            return [d for i, d in enumerate(out) if all(self._iou(d.box, k.box) < 0.7 for k in out[:i])]
        res = self.model.predict(frame, conf=conf, imgsz=self.imgsz, device=self.device,
                                 classes=self.classes, verbose=False)[0]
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
                ang = self._angle_from_roi(frame, (x1, y1, x2, y2))   # no mask: estimate the angle from edges
                if ang is not None:
                    det.angle_deg = ang
            out.append(det)
        out.sort(key=lambda d: d.confidence, reverse=True)
        keep = []                              # drop near-duplicate boxes of the same object
        for d in out:
            if all(self._iou(d.box, k.box) < 0.7 for k in keep):
                keep.append(d)
        return keep

    @staticmethod
    def _angle_from_roi(frame, box):
        """Rough pen angle inside a box: main direction of the edge pixels (PCA). None if unclear."""
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        roi = frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
        if roi.size == 0 or min(roi.shape[:2]) < 8:
            return None
        edges = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (5, 5), 0), 50, 150)
        ys, xs = np.nonzero(edges)
        if len(xs) < 30:
            return None
        pts = np.stack([xs - xs.mean(), ys - ys.mean()])
        evals, evecs = np.linalg.eigh(np.cov(pts))
        if evals[1] < 2.0 * max(evals[0], 1e-6):  # edges not clearly along one direction
            return None
        vx, vy = evecs[:, 1]
        return round(math.degrees(math.atan2(vy, vx)), 1) % 180.0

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
        label = f"{d.label} {d.confidence:.2f}  {d.angle_deg:.0f} deg" + ("" if d.from_mask else " (est)")
        cv2.putText(img, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    status = f"{title}: " + (f"offset x {dets[0].offset_x:+.2f}  y {dets[0].offset_y:+.2f}  size {dets[0].area_frac*100:.1f}%"
                             if dets else "no pen")
    cv2.rectangle(img, (0, 0), (w, 24), (0, 0, 0), -1)
    cv2.putText(img, status, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return img


def cam_index(v):
    """number -> number; saved name (head, left_wrist) -> its current number via cam_ids.py"""
    if str(v).lstrip("-").isdigit():
        return int(v)
    from cam_ids import resolve
    return resolve(v)


def open_cam(idx, width=640, height=480):
    import sys
    api = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    cap = cv2.VideoCapture(idx, api)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {idx}. Run find_cameras.py to see which numbers work.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    for _ in range(90):
        ok, f = cap.read()
        if ok and f is not None:
            break
    else:
        print(f"WARNING: camera {idx} opened but sends no picture. If it works alone in find_cameras.py, "
              "plug it into a different USB port (not the same hub as the other camera).")
    return cap


def main():
    ap = argparse.ArgumentParser(description="YOLOE pen detector for XLeRobot (head + left wrist).")
    ap.add_argument("--head", help="head camera: a number, or a saved name like head (see cam_ids.py)")
    ap.add_argument("--wrist", help="LEFT wrist camera: a number, or a saved name like left_wrist")
    ap.add_argument("--image", help="run on a photo instead of cameras")
    ap.add_argument("--backend", choices=["yoloe", "yoloe-pf", "oiv7", "gdino"], default="yoloe",
                    help="yoloe = text prompts + outlines; yoloe-pf = knows ~4,600 objects incl. pen/pencil/crayon; "
                         "oiv7 = YOLOv8 Open Images ('Pen'); gdino = Grounding DINO (best text prompts, slow)")
    ap.add_argument("--model", default=None, help="yoloe: yoloe-11s/m/l-seg.pt   oiv7: yolov8n/s/m/l/x-oiv7.pt")
    ap.add_argument("--prompt", default=None,
                    help='comma list. Default: all writing tools (pen, pencil, marker, highlighter, crayon, ...); oiv7 only has "Pen"')
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--calib", default=None, help="head_calib.json from head_calibration.py")
    args = ap.parse_args()
    tmap = None
    if args.calib:
        from table_map import TableMap
        tmap = TableMap.load(args.calib)
        print(f"Loaded {args.calib}: head pose {tmap.c.get('head_pose')}, {tmap.c['n_points']} spots")

    if args.prompt:
        prompts = [p.strip() for p in args.prompt.split(",") if p.strip()]
    else:
        prompts = ["pen"] if args.backend == "oiv7" else PenDetector.WRITING_TOOLS
    det = PenDetector(args.model, prompts, args.conf, backend=args.backend)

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
        cams["head"] = open_cam(cam_index(args.head))
    if args.wrist is not None:
        cams["left_wrist"] = open_cam(cam_index(args.wrist))
    if not cams:
        raise SystemExit("Give --head and/or --wrist camera indices, or --image.")

    latest, t0, n, bad = {}, time.time(), 0, {}
    try:
        while True:
            for name, cap in cams.items():
                ok, frame = cap.read()
                if not ok or frame is None:
                    bad[name] = bad.get(name, 0) + 1
                    if bad[name] == 30:
                        print(f"WARNING: no picture from {name} camera. Check the number with find_cameras.py")
                    continue
                dets = det.detect(frame, name)
                latest[name] = dets[0] if dets else None
                img = draw(frame, dets, name)
                if tmap is not None and name == "head":
                    tmap.draw(img, dets)
                cv2.imshow(name, img)
            n += 1
            if time.time() - t0 >= 2.0:
                fps = n / (time.time() - t0)
                summary = "  |  ".join(
                    f"{k}: " + (f"x {v.offset_x:+.2f} y {v.offset_y:+.2f} ang {v.angle_deg:.0f} size {v.area_frac*100:.1f}%"
                                if v else "no pen") for k, v in latest.items())
                if tmap is not None and latest.get("head"):
                    t = tmap.predict(*latest["head"].center_px)
                    summary += (f"  |  arm target: reach {t['x']*100:.1f}cm pan {t['pan']:+.1f} height "
                                f"{t['y']*100:.1f}cm " + ("IN REACH" if t["inside"] else "outside calibrated area"))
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
