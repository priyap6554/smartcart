"""Tests for pipeline logic. They do NOT claim real hYOLO model accuracy."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

from detect_video import run_video
from evaluate import evaluate
from grocery_detector import Detection, class_aware_nms, decode_output, iou, letterbox
from tracking import SimpleTracker


def sample_det(x1=10, category_id=34):
    return Detection((x1, 10, x1 + 30, 40), .92, 5, category_id, f"Product ID {category_id}")


def test_letterbox_round_trip():
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    padded, (r, left, top) = letterbox(image, 1024)
    assert padded.shape == (1024, 1024, 3)
    assert (r, left, top) == (3.2, 0, 128)
    assert (padded[0, 0] == [114, 114, 114]).all()


def test_decode_coordinates_classes_confidence_and_nms():
    raw = np.zeros((1, 4, 327), dtype=np.float16)
    # 320x240 original, resized 1024x768, padding top=128
    raw[0, 0, :4] = [64, 192, 320, 448]  # original [20,20,100,100]
    raw[0, 0, 4 + 5] = .9
    raw[0, 1, :4] = [65, 193, 319, 447]  # same object, slightly jittered
    raw[0, 1, 4 + 5] = .8
    raw[0, 2, :4] = [64, 192, 320, 448]  # different class: don't suppress
    raw[0, 2, 4 + 12] = .85
    raw[0, 3, :4] = [0, 0, 40, 40]
    raw[0, 3, 4 + 5] = .05
    dets = decode_output(raw, (3.2, 0, 128), (240, 320), {5: 34, 12: 218},
                         threshold=.25, nms_iou=.45)
    assert len(dets) == 2
    assert {d.category_id for d in dets} == {34, 218}
    assert next(d.xyxy for d in dets if d.category_id == 34) == (20, 20, 100, 100)
    assert next(d.label for d in dets if d.category_id == 34) == "Product ID 34"


def test_iou_and_tracks_do_not_count_every_frame_as_new_item():
    assert iou((10, 10, 20, 20), (10, 10, 20, 20)) == 1
    assert iou((10, 10, 20, 20), (30, 30, 40, 40)) == 0
    tracker = SimpleTracker(min_hits=2)
    first = tracker.update([sample_det()])[0]
    second = tracker.update([sample_det(x1=13)])[0]
    assert first.track_id == second.track_id
    assert not first.confirmed and second.confirmed
    third = tracker.update([sample_det(x1=14)])[0]
    assert third.track_id == first.track_id
    assert tracker.next_id == 2


def test_different_classes_do_not_merge():
    tracker = SimpleTracker(min_hits=1)
    results = tracker.update([sample_det(category_id=34), sample_det(category_id=218)])
    assert results[0].track_id != results[1].track_id


def test_end_to_end_mp4_and_csv_with_fake_detector(tmp_path: Path):
    """Tests OpenCV pipeline with a fake predictor; no real grocery model used."""
    source = tmp_path / "input.mp4"
    w, h = 320, 240
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
    assert writer.isOpened()
    for frame_no in range(8):
        frame = np.full((h, w, 3), 235, dtype=np.uint8)
        cv2.rectangle(frame, (40 + frame_no * 2, 80), (110 + frame_no * 2, 160), (35, 85, 190), -1)
        writer.write(frame)
    writer.release()

    class FakeDetector:
        index = 0
        def predict(self, frame):
            self.index += 1
            x = 40 + (self.index - 1) * 2
            return [Detection((x, 80, x + 70, 160), .91, 5, 34, "Product ID 34")]

    output = tmp_path / "out.mp4"
    logs = tmp_path / "out.csv"
    summary = run_video(str(source), FakeDetector(), output, logs)
    assert output.exists() and output.stat().st_size > 500
    assert summary["frames"] == 8 and summary["inference_frames"] == 8
    assert summary["detection_rows"] == 8
    with logs.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert [int(r["confirmed"]) for r in rows] == [0] + [1] * 7
    assert len({r["track_id"] for r in rows}) == 1
    cap = cv2.VideoCapture(str(output))
    assert cap.isOpened()
    decoded = 0
    while cap.read()[0]:
        decoded += 1
    cap.release()
    assert decoded == 8

    gt_path = tmp_path / "gt.json"
    gt = []
    for i in range(1, 9):
        x = 40 + (i - 1) * 2
        gt.append({"frame": i, "boxes": [{"category_id": 34, "xyxy": [x, 80, x + 70, 160]}]})
    gt_path.write_text(json.dumps(gt), encoding="utf-8")
    result = evaluate(logs, gt_path)
    assert (result["true_positives"], result["false_positives"], result["false_negatives"]) == (8, 0, 0)


def test_evaluate_empty_frames_capture_false_positives(tmp_path: Path):
    gt = tmp_path / "gt.json"
    gt.write_text(json.dumps([{"frame": 1, "boxes": []}]), encoding="utf-8")
    pred = tmp_path / "pred.csv"
    with pred.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["frame", "confirmed", "category_id", "x1", "y1", "x2", "y2", "confidence"])
        writer.writeheader()
        writer.writerow({"frame": 1, "confirmed": 1, "category_id": 34, "x1": 0, "y1": 0, "x2": 10, "y2": 10, "confidence": 0.8})
    assert evaluate(pred, gt)["false_positives"] == 1
