import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from detect import Detection, decode_yolo, filter_detections, iou


class TestDetection(unittest.TestCase):
    def test_classwise_nms(self):
        a = Detection("car", .9, (0, 0, 20, 20))
        b = Detection("car", .8, (1, 1, 20, 20))
        c = Detection("truck", .8, (1, 1, 20, 20))
        self.assertGreater(iou(a, b), .9)
        self.assertEqual(filter_detections([a, b, c], .5, .45), [a, c])

    def test_filter(self):
        raw = [
            Detection("motorcycle", .8, (0, 0, 10, 10)),
            Detection("person", .9, (0, 0, 10, 10)),
            Detection("car", .4, (0, 0, 10, 10)),
            Detection("truck", .9, (0, 0, 0, 10)),
        ]
        self.assertEqual(filter_detections(raw, .5, .45), [Detection("motorbike", .8, (0, 0, 10, 10))])

    def test_decode_clips_and_preserves_region_score(self):
        raw = [[.1, .5, .4, .5, .8, .1, .7]]
        d = decode_yolo(raw, ["person", "car"], 100, 80)[0]
        self.assertEqual(d.label, "car")
        self.assertEqual(d.confidence, .7)
        self.assertEqual(d.box[0], 0)
        self.assertAlmostEqual(d.box[2], 30)
        self.assertEqual((d.box[1], d.box[3]), (20, 60))

    def test_demo_entrypoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, "detect.py", "--demo", "--output", tmp], check=True, capture_output=True)
            with (Path(tmp) / "counts.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([int(r["total"]) for r in rows], [2, 3, 3])
            result = json.loads((Path(tmp) / "summary.json").read_text())
            self.assertEqual(result["mode"], "synthetic_fixture")
            self.assertEqual(result["vehicle_frame_observations"], {"car": 4, "truck": 2, "bus": 1, "motorbike": 1})
            self.assertEqual(result["total_vehicle_frame_observations"], 8)


if __name__ == "__main__":
    unittest.main()
