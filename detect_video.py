"""Run the Hugging Face grocery detector on prerecorded video or a live camera.

Usage:
    python detect_video.py --source my_grocery_video.mp4
    python detect_video.py --source 0 --show
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2

from grocery_detector import Detection, GroceryDetector
from camera import open_capture
from tracking import SimpleTracker

LOG_FIELDS = [
    "frame", "time_sec", "track_id", "confirmed", "leaf_id", "category_id",
    "label", "confidence", "x1", "y1", "x2", "y2",
]


def draw_boxes(frame, detections: list[Detection], frame_num: int, elapsed_ms: float | None,
               held: bool, show_tentative: bool):
    result = frame.copy()
    confirmed_count = sum(det.confirmed for det in detections)
    for det in detections:
        if not det.confirmed and not show_tentative:
            continue
        x1, y1, x2, y2 = det.xyxy
        color = (60, 200, 60) if det.confirmed else (0, 165, 255)
        cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
        name = f"#{det.track_id} {det.label} {det.score:.2f}"
        if not det.confirmed:
            name += " tentative"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.48
        (tw, th), _ = cv2.getTextSize(name, font, scale, 1)
        tag_y = max(th + 8, y1)
        cv2.rectangle(result, (x1, tag_y - th - 8), (min(result.shape[1], x1 + tw + 8), tag_y + 2), color, -1)
        cv2.putText(result, name, (x1 + 3, tag_y - 4), font, scale, (0, 0, 0), 1, cv2.LINE_AA)
    status = f"Frame {frame_num} | visible confirmed: {confirmed_count} | visible detections: {len(detections)}"
    if elapsed_ms is not None:
        status += f" | inference {elapsed_ms:.0f} ms"
    if held:
        status += " | held boxes (no inference this frame)"
    cv2.rectangle(result, (0, 0), (result.shape[1], 35), (32, 32, 32), -1)
    cv2.putText(result, status, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (240, 240, 240), 1, cv2.LINE_AA)
    return result


def run_video(
    source: str, detector, output: Path, csv_path: Path, *,
    every: int = 1, min_hits: int = 2, match_iou: float = 0.25, max_missed: int = 5,
    show: bool = False, max_frames: int | None = None, show_tentative: bool = True,
    backend: str = "auto", camera_width: int | None = None, camera_height: int | None = None,
    camera_fps: float | None = None, fourcc: str | None = None,
) -> dict:
    if every < 1:
        raise ValueError("--every must be >= 1")
    # Both MP4 inputs and Raspberry Pi UVC webcams share the same inference
    # pipeline; this adapter selects the Linux V4L2 backend when requested.
    capture, _is_live = open_capture(
        source, backend=backend, width=camera_width, height=camera_height,
        fps=camera_fps, fourcc=fourcc,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    tracker = SimpleTracker(min_hits=min_hits, min_iou=match_iou, max_missed=max_missed)
    reported_fps = float(capture.get(cv2.CAP_PROP_FPS))
    fps = reported_fps if 0.1 < reported_fps < 240 else 20.0
    writer = None
    total_frames = 0
    inference_frames = 0
    rows_written = 0
    elapsed_ms = None
    last_detections = []
    start = time.perf_counter()
    try:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            log = csv.DictWriter(f, fieldnames=LOG_FIELDS)
            log.writeheader()
            while True:
                if max_frames is not None and total_frames >= max_frames:
                    break
                ok, frame = capture.read()
                if not ok:
                    break
                if writer is None:
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                    if not writer.isOpened():
                        raise RuntimeError(f"Could not open MP4 writer at {output}. Try a different output path.")
                total_frames += 1
                is_inference_frame = ((total_frames - 1) % every == 0)
                if is_inference_frame:
                    tick = time.perf_counter()
                    last_detections = tracker.update(detector.predict(frame))
                    elapsed_ms = (time.perf_counter() - tick) * 1000
                    inference_frames += 1
                    for det in last_detections:
                        x1, y1, x2, y2 = det.xyxy
                        log.writerow({
                            "frame": total_frames,
                            "time_sec": round((total_frames - 1) / fps, 3),
                            "track_id": det.track_id,
                            "confirmed": int(det.confirmed),
                            "leaf_id": det.leaf_id,
                            "category_id": det.category_id,
                            "label": det.label,
                            "confidence": round(det.score, 6),
                            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                        })
                        rows_written += 1
                annotated = draw_boxes(frame, last_detections, total_frames, elapsed_ms,
                                       not is_inference_frame, show_tentative)
                writer.write(annotated)
                if show:
                    cv2.imshow("SmartCart Grocery Item Detection (press Q to quit)", annotated)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        break
                if total_frames % 50 == 0:
                    print(f"Processed {total_frames} frames | {inference_frames} inference frames | {rows_written} detections", flush=True)
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()
    if total_frames == 0:
        raise RuntimeError("Input source produced zero frames")
    duration = time.perf_counter() - start
    return {
        "source": source, "video": str(output), "detections_csv": str(csv_path),
        "frames": total_frames, "inference_frames": inference_frames,
        "detection_rows": rows_written, "source_fps": fps,
        "wall_time_sec": round(duration, 2),
        "processing_fps": round(total_frames / duration, 2) if duration else 0,
        "note": "Detection rows are observations, NOT a count of cart additions or purchases.",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="hYOLO V4 + OpenCV video grocery detection")
    parser.add_argument("--source", required=True, help="MP4, camera index 0, or /dev/video0")
    parser.add_argument("--backend", default="auto", choices=("auto", "v4l2", "dshow", "msmf", "avfoundation"))
    parser.add_argument("--camera-width", type=int, default=None)
    parser.add_argument("--camera-height", type=int, default=None)
    parser.add_argument("--camera-fps", type=float, default=None)
    parser.add_argument("--fourcc", default=None, help="Camera FourCC such as MJPG")
    parser.add_argument("--model", default=None, help="Path to downloaded model.onnx; auto-download if omitted")
    parser.add_argument("--mapping", default=None, help="Path to l3_to_coco.json; auto-download if omitted")
    parser.add_argument("--labels", default=None, help="Optional custom COCO category-ID to name JSON")
    parser.add_argument("--output", default="outputs/annotated.mp4", help="Saved annotated MP4")
    parser.add_argument("--csv", default="outputs/detections.csv", help="Per-inference-frame detection log")
    parser.add_argument("--conf", type=float, default=0.25, help="Minimum class confidence (default 0.25)")
    parser.add_argument("--nms-iou", type=float, default=0.45)
    parser.add_argument("--every", type=int, default=1, help="Run inference every N video frames (default 1)")
    parser.add_argument("--min-hits", type=int, default=2, help="Matched sightings to confirm (default 2)")
    parser.add_argument("--match-iou", type=float, default=0.25, help="Track matching minimum IoU")
    parser.add_argument("--max-missed", type=int, default=5, help="Inference steps before track expires")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after N input frames")
    parser.add_argument("--show", action="store_true", help="Display a live preview window (press Q to quit)")
    parser.add_argument("--hide-tentative", action="store_true", help="Only draw tracks confirmed across multiple frames")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not (0.0 <= args.conf <= 1.0 and 0.0 < args.nms_iou <= 1.0):
        raise SystemExit("--conf must be 0..1 and --nms-iou must be (0,1]")
    detector = GroceryDetector(args.model, args.mapping, args.labels,
                               threshold=args.conf, nms_iou=args.nms_iou)
    summary = run_video(
        args.source, detector, Path(args.output), Path(args.csv),
        every=args.every, min_hits=args.min_hits, match_iou=args.match_iou,
        max_missed=args.max_missed, show=args.show, max_frames=args.max_frames,
        show_tentative=not args.hide_tentative,
        backend=args.backend, camera_width=args.camera_width, camera_height=args.camera_height,
        camera_fps=args.camera_fps, fourcc=args.fourcc,
    )
    print("\n" + json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
