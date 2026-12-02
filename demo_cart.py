"""Run a VISUAL SIMULATION of the cart counter with no camera/model download.

This script deliberately uses color segmentation for a synthetic rectangle.
It does NOT test hYOLO grocery-product recognition. Use live_cart.py for real
ONNX inference. It exercises the same tracker, crossing logic and live UI.

Usage: python demo_cart.py
       python demo_cart.py --headless
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from cart_events import Product, ProductCatalog
from grocery_detector import Detection
from live_cart import run_live_cart


class SyntheticColorDetector:
    """Detect a known brightly colored rectangle in *synthetic* frames only."""
    def predict(self, frame):
        # A tolerance range is used because MP4 compression shifts color values.
        mask = cv2.inRange(frame, np.array([0, 75, 160]), np.array([75, 165, 255]))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        results = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w * h < 800:
                continue  # Ignore small compression artifacts/background noise.
            results.append(Detection((x, y, x + w, y + h), 1.0, 5, 34, "DEMO ITEM"))
        return results


def make_demo_video(path: Path) -> Path:
    """Produce visible movement across the virtual line in both directions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (480, 360))
    if not writer.isOpened():
        raise RuntimeError("This OpenCV installation cannot write MP4 video")
    centers = [80, 86, 92, 98, 104, 113, 124, 137, 151, 170,
               188, 206, 224, 243, 257, 257, 257, 257,
               242, 226, 209, 190, 173, 155, 137, 118, 106, 96, 88, 80, 80]
    try:
        for i, cy in enumerate(centers):
            frame = np.full((360, 480, 3), (229, 234, 243), dtype=np.uint8)
            # A synthetic orange item on a pale background. Label on the frame
            # indicates that this is a diagnostic demo, not YOLO inference.
            cv2.rectangle(frame, (170, cy - 29), (280, cy + 29), (25, 111, 208), -1)
            cv2.putText(frame, "SIMULATED ITEM", (12, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, .66, (55, 70, 90), 2)
            cv2.putText(frame, f"Frame {i + 1}", (12, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, (55, 70, 90), 1)
            writer.write(frame)
    finally:
        writer.release()
    return path


def main():
    parser = argparse.ArgumentParser(description="Synthetic no-hardware cart demo")
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    input_file = make_demo_video(Path("examples/synthetic_cart_test.mp4"))
    catalog = ProductCatalog({
        34: Product(34, "DEMO item (not verified)", "DEMO-SKU", 349),
    })
    result = run_live_cart(
        str(input_file), SyntheticColorDetector(), catalog=catalog,
        show=not args.headless,
        output_dir=Path("outputs/demo_cart"),
        zone_hits=2, tracker_hits=2,
    )
    if result["events"] != 2:
        print("WARNING: Expected one ADD and one REMOVE. Check the event CSV.")
    else:
        print("Demo OK: one ADD, one REMOVE. This validates logic, NOT grocery recognition.")


if __name__ == "__main__":
    main()
