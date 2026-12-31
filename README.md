# Vehicle Detection using YOLOv3

A computer-vision project based on Muralidhar Kolimali's B.Tech final-year capstone at Raghu Institute of Technology. It explores multi-class vehicle detection and time-series counts from video using YOLOv3 and OpenCV.

This repository includes a reproducible portfolio implementation of the original project concept. The original historical README is retained in the Git history; the original trained model and original experiment outputs were not available in the checkout. The runnable example below is **synthetic**, not a benchmark of the original model.

## Quick start (no model, no dependencies)

Requirements: Python 3.9+.

```bash
git clone https://github.com/MuraliDhar-731/VEHICLE-DETECTION-USING-YOLO-V3.git
cd VEHICLE-DETECTION-USING-YOLO-V3
python detect.py --demo
python -m unittest -v test_detect.py
```

The demo supplies hand-authored detection candidates for three imaginary frames. It illustrates confidence filtering, class-wise non-maximum suppression (NMS), removal of non-vehicle categories, and frame-level counting. It does **not** execute YOLOv3, identify vehicles from pixels, or measure detector accuracy. The expected output is:

| Synthetic frame | Car | Truck | Bus | Motorbike | Total |
|---|---:|---:|---:|---:|---:|
| 0 | 1 | 1 | 0 | 0 | 2 |
| 1 | 1 | 0 | 1 | 1 | 3 |
| 2 | 2 | 1 | 0 | 0 | 3 |

Reports are generated in `output/counts.csv` and `output/summary.json`. The summary explicitly identifies the mode as `synthetic_fixture`.

## Real inference on a local video (optional)

This path uses the original YOLOv3 model architecture and publicly released pretrained COCO weights, not privately trained capstone weights. It requires OpenCV and a separate model download (about 248 MB). Run from the repository root:

1. Create and activate a virtual environment, then install dependencies:

   ```bash
   python -m venv .venv
   # macOS/Linux
   source .venv/bin/activate
   # Windows PowerShell: .venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

2. Download these **original** Darknet assets into the `models/` directory and retain their filenames:
   - [yolov3.cfg](https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg)
   - [yolov3.weights](https://pjreddie.com/media/files/yolov3.weights) — expected size 248,007,048 bytes.
   - [coco.names](https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names) — 80 categories.

   The script checks these files exist, the config contains the expected network header, the full weights file has the expected byte count, and the labels contain the necessary classes. A size check is not a cryptographic integrity check. No checkpoints or private video files are included in the repository.

3. Use your own **authorized, local** sample video. A staged or synthetic clip is recommended. No cameras or network streams are supported by this portfolio version.

   ```bash
   python detect.py --source path/to/local-video.mp4 --output output-real --stride 3
   ```

   Configuration: `--confidence 0.5`, `--nms 0.45`, `--size 416`. Change `--stride` to balance CPU processing time against temporal resolution. Supply alternative model file paths with `--cfg`, `--weights`, and `--names`.

The real model uses OpenCV's Darknet DNN reader, RGB normalization, a 416×416 input, class scores from the Region layer, bounding box decoding and class-wise NMS. It reports counts for the four supported COCO vehicle categories only. It does not save the input video or annotate/export personal imagery. Output mode is `yolov3_video`. No live performance or accuracy claim is made; the optional weights-based video pipeline requires an independent real-input smoke test after downloading the model.

## Pipeline

```text
Local video file -> Frame reader -> YOLOv3 (OpenCV DNN) -> Boxes and class scores
                           OR
Hand-authored synthetic detection candidates (--demo)
                           |
                    Confidence filter
                           |
                     Class-wise NMS
                           |
                    Vehicle-type counts
                           |
                 CSV + JSON summary report
```

Each frame is analyzed separately. The totals are **vehicle-frame observations**, not unique vehicles or vehicle trajectories; the same vehicle can be counted in multiple frames. Tracking IDs, speed estimation and license-plate recognition are out of scope.

## Project structure

```text
detect.py                     Detection and reporting CLI
synthetic_detections.json  Deterministic fixture (not real model predictions)
test_detect.py          Unit tests and demo CLI integration test
requirements.txt              Optional OpenCV dependency
.gitignore                    Excludes models, private videos and generated reports
```

## Credits

Original project concept: Muralidhar Kolimali, B.Tech ECE, Raghu Institute of Technology. Portfolio implementation developed with AI assistance.

Model architecture and pretrained weights: [YOLOv3: An Incremental Improvement](https://arxiv.org/abs/1804.02767), Joseph Redmon and Ali Farhadi. Upstream [Darknet](https://github.com/pjreddie/darknet) assets are downloaded separately and retain their respective licenses.
