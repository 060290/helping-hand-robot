# vision/

Training and evaluation code for the YOLO models, plus each dataset's `data.yaml` (it lists the classes).

- `weights/` and `datasets/` are kept out of git (see .gitignore). File paths and classes are listed below.

## Detection code here

- `pen_detector.py` — finds writing utensils with **YOLOE** (open-vocabulary, so it takes text prompts and needs no custom training). Runs on the head and left-wrist cameras and, when a `head_calib.json` exists, reports each detection's arm target. YOLOE was chosen after trying plain YOLOv8/YOLO11 OIV7 (only a generic "Pen" class) — the open-vocabulary prompt catches pencils and markers too.

## Models and classes (not in git)

YOLOE is downloaded by Ultralytics on first use; there is no custom-trained weights file yet.

| Model | File path (local / Ultralytics cache) | Classes it detects | Used by |
|---|---|---|---|
| YOLOE small (prompted) | `yoloe-11s-seg.pt` (Ultralytics auto-download) | open-vocabulary via text prompt; default prompts are the writing-tool words below | `pen_detector.py` default |
| YOLOE large prompt-free | `yoloe-11l-seg-pf.pt` (Ultralytics auto-download) | ~4585 built-in classes incl. pen, pencil, crayon, fountain pen, chalk, stylus (no "marker") | `pen_detector.py --backend yoloe-pf` |
| YOLOv8m OIV7 | `yolov8m-oiv7.pt` (Ultralytics auto-download) | Open Images v7; only "Pen" is relevant | `pen_detector.py --backend oiv7` |

**Writing-tool prompts** used by default: pen, pencil, marker, highlighter, crayon, fountain pen, ballpoint pen, felt-tip pen, chalk, writing brush, stylus.

No training dataset or `data.yaml` exists yet. When a custom dataset is added, put its `data.yaml` here and keep the images under a git-ignored `datasets/` folder.

## Note

`pen_detector.py` is imported by `tools/head_lock.py` and `tools/head_calibration.py`, so those tools need the repo root on `PYTHONPATH` (see the software-environment note in AGENTS.md).
