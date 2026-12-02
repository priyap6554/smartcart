"""Optional manual evaluation: per-frame precision/recall against hand-labeled boxes.

Ground truth is a JSON array like:
[{"frame": 1, "boxes": [{"category_id": 34, "xyxy": [10, 20, 80, 100]}]},
 {"frame": 2, "boxes": []}]
Only listed frames are scored. Empty frames MUST be included to score false positives.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from grocery_detector import iou


def evaluate(predictions_csv: Path, truth_json: Path, iou_threshold: float = 0.5,
             confirmed_only: bool = False) -> dict:
    with truth_json.open(encoding="utf-8") as f:
        annotations = json.load(f)
    if not isinstance(annotations, list):
        raise ValueError("Ground truth must be a JSON list of {frame, boxes} entries")
    truth: dict[int, list[dict]] = {}
    for item in annotations:
        frame = int(item["frame"])
        if frame in truth:
            raise ValueError(f"Repeated ground-truth frame: {frame}")
        truth[frame] = item["boxes"]
    preds = defaultdict(list)
    with predictions_csv.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            frame = int(row["frame"])
            if frame not in truth:  # Only score explicitly annotated frames
                continue
            if confirmed_only and int(row["confirmed"]) == 0:
                continue
            preds[frame].append({
                "category_id": int(row["category_id"]),
                "xyxy": tuple(int(row[k]) for k in ("x1", "y1", "x2", "y2")),
                "score": float(row["confidence"]),
            })

    tp = fp = fn = 0
    for frame, ground in truth.items():
        detected = sorted(preds[frame], key=lambda p: p["score"], reverse=True)
        matched = set()
        for prediction in detected:
            best_index, best_iou = None, iou_threshold
            for idx, annotation in enumerate(ground):
                if idx in matched or prediction["category_id"] != int(annotation["category_id"]):
                    continue
                overlap = iou(prediction["xyxy"], tuple(annotation["xyxy"]))
                if overlap >= best_iou:
                    best_iou, best_index = overlap, idx
            if best_index is None:
                fp += 1
            else:
                matched.add(best_index)
                tp += 1
        fn += len(ground) - len(matched)
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    return {
        "annotated_frames": len(truth), "true_positives": tp, "false_positives": fp,
        "false_negatives": fn, "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(2 * precision * recall / (precision + recall), 4) if precision + recall else 0,
        "warning": "This measures accuracy only on manually annotated frames, not unannotated video.",
    }


def main():
    parser = argparse.ArgumentParser(description="Score detections against manually labeled frames")
    parser.add_argument("--predictions", default="outputs/detections.csv")
    parser.add_argument("--ground-truth", required=True)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--confirmed-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(evaluate(Path(args.predictions), Path(args.ground_truth),
                              args.iou, args.confirmed_only), indent=2))


if __name__ == "__main__":
    main()
