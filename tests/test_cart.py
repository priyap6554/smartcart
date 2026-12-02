"""Behavioral tests for the new prototype checkout pipeline.

No real Pi, USB camera, grocery ONNX weights, or checkout accuracy is implied.
"""
from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path

import cv2
import numpy as np
import pytest

from camera import open_capture
from cart_events import CartLedger, LineCrossingCounter, Product, ProductCatalog
from grocery_detector import Detection
from live_cart import run_live_cart
from tracking import SimpleTracker


def det(y: int, track_id: int = 1, cid: int = 34) -> Detection:
    return Detection((80, y - 20, 130, y + 20), .95, 5, cid, f"Product ID {cid}",
                     track_id=track_id, confirmed=True)


def test_stable_line_crossing_add_once_and_remove_once():
    ledger = CartLedger(ProductCatalog({34: Product(34, "Juice", "J1", 349)}))
    counter = LineCrossingCounter(axis="y", position=.5, deadband=.04, dwell=2)
    events = []
    # Frame size 200x200. 70 lies outside (above); 130 lies inside (below).
    for y in [70, 72, 74, 80, 130, 132, 135, 131, 128, 70, 68, 65]:
        events.extend(counter.update([det(y)], (200, 200), ledger))
    assert [e.action for e in events] == ["ADD", "REMOVE"]
    assert [e.quantity_after for e in events] == [1, 0]
    assert ledger.snapshot() == []
    assert ledger.total_known_cents == 0


def test_start_inside_does_not_add_and_jitter_does_not_charge():
    ledger = CartLedger()
    counter = LineCrossingCounter(dwell=2, deadband=.10)
    for y in [130, 130, 130, 101, 98, 99, 130, 130]:
        assert not counter.update([det(y)], (200, 200), ledger)
    assert ledger.snapshot() == []


def test_unknown_categories_do_not_get_fake_prices():
    ledger = CartLedger()
    event = ledger.apply("ADD", 218, track_id=7)
    assert event and event.quantity_after == 1
    assert ledger.unpriced_count == 1
    assert ledger.total_known_cents == 0
    assert ledger.snapshot()[0]["name"] == "Unmapped ID 218"
    assert ledger.apply("REMOVE", 218)
    assert ledger.apply("REMOVE", 218) is None


def test_two_distinct_tracks_of_same_category_count_two():
    ledger = CartLedger()
    counter = LineCrossingCounter(dwell=2)
    for y in [60, 60, 140, 140]:
        counter.update([det(y, 1), det(y, 2)], (200, 200), ledger)
    assert ledger.quantities[34] == 2


def test_tracker_keeps_id_when_item_jumps_without_overlap():
    tracker = SimpleTracker(min_hits=1, min_iou=.2)
    first = tracker.update([Detection((10, 20, 60, 60), .9, 5, 34, "X")])[0]
    # Shift 50px: IoU == 0 but center movement is about 0.78 diagonals.
    second = tracker.update([Detection((60, 20, 110, 60), .9, 5, 34, "X")])[0]
    assert first.track_id == second.track_id


def test_validation_rejects_invalid_catalog(tmp_path):
    f = tmp_path / "products.json"
    f.write_text(json.dumps({"34": {"name": "Juice", "price_cents": -4}}))
    with pytest.raises(ValueError):
        ProductCatalog.from_json(f)


def test_live_cart_mp4_sqlite_csv_snapshot_and_video(tmp_path):
    """Integration test with synthetic video frames and a deterministic model."""
    source = tmp_path / "input.mp4"
    heights = [60, 65, 70, 80, 85, 120, 130, 140, 145, 135, 80, 70, 60, 60]
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"),
                             10.0, (240, 200))
    assert writer.isOpened()
    for y in heights:
        frame = np.full((200, 240, 3), 222, np.uint8)
        cv2.rectangle(frame, (80, max(0, y - 20)), (130, min(199, y + 20)),
                      (28, 92, 186), -1)
        writer.write(frame)
    writer.release()

    class FakeDetector:
        i = 0

        def predict(self, frame):
            y = heights[self.i]
            self.i += 1
            return [Detection((80, y - 20, 130, y + 20), .94, 5, 34, "ID 34")]

    catalog = ProductCatalog({34: Product(34, "Sample juice", "DEMO-34", 349)})
    output_dir = tmp_path / "out"
    result = run_live_cart(
        str(source), FakeDetector(), catalog=catalog, output_dir=output_dir,
        show=False, tracker_hits=2, zone_hits=2,
    )
    assert result["frames"] == len(heights)
    assert result["events"] == 2
    assert result["cart"] == []
    assert result["known_subtotal_cents"] == 0
    assert (output_dir / "cart_preview.mp4").stat().st_size > 500
    assert (output_dir / "cart_snapshot.json").exists()
    with (output_dir / "cart_events.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["event"] for r in rows] == ["ADD", "REMOVE"]
    assert [int(r["quantity_after"]) for r in rows] == [1, 0]
    with sqlite3.connect(output_dir / "cart.sqlite3") as conn:
        assert conn.execute("SELECT COUNT(*) FROM cart_events").fetchone()[0] == 2
        assert conn.execute("SELECT price_cents FROM products WHERE category_id=34").fetchone()[0] == 349
    cap = cv2.VideoCapture(str(output_dir / "cart_preview.mp4"))
    assert cap.isOpened()
    num_frames = 0
    while cap.read()[0]:
        num_frames += 1
    cap.release()
    assert num_frames == len(heights)


def test_manual_mode_headless_not_allowed(tmp_path):
    with pytest.raises(ValueError, match="visible window"):
        run_live_cart(str(tmp_path / "missing.mp4"), object(), count_mode="manual", show=False)


def test_open_capture_reports_missing_file():
    with pytest.raises(FileNotFoundError):
        open_capture("this_video_file_does_not_exist.mp4")


def test_visual_demo_without_model_or_camera(tmp_path: Path, monkeypatch):
    """Use actual OpenCV color segmentation on a generated test movie."""
    from demo_cart import SyntheticColorDetector, make_demo_video
    input_movie = make_demo_video(tmp_path / "synthetic.mp4")
    catalog = ProductCatalog({34: Product(34, "DEMO", "D", 349)})
    result = run_live_cart(str(input_movie), SyntheticColorDetector(),
                           catalog=catalog, show=False, output_dir=tmp_path / "result")
    assert result["events"] == 2
    assert result["cart"] == []
    with (tmp_path / "result/cart_events.csv").open(newline="") as f:
        assert [r["event"] for r in csv.DictReader(f)] == ["ADD", "REMOVE"]
