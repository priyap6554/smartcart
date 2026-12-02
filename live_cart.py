"""Live SmartCart inventory: USB camera -> ONNX -> tracks -> item crossing -> cart.

Examples:
    # Raspberry Pi 5 + USB UVC camera
    python live_cart.py --source /dev/video0 --backend v4l2 --fourcc MJPG \
        --camera-width 640 --camera-height 480 --show

    # Laptop's webcam
    python live_cart.py --source 0 --show

    # Video simulation with no physical camera
    python live_cart.py --source examples/my_groceries.mp4 --show

Press Q to quit. Use --count-mode manual to test with A=add, R=remove,
N=next currently detected object; line-crossing is disabled in manual mode.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from camera import open_capture
from cart_events import CartEvent, CartLedger, LineCrossingCounter, ProductCatalog
from checkout_db import CartDatabase
from grocery_detector import Detection, GroceryDetector
from tracking import SimpleTracker

DETECTION_FIELDS = [
    "frame", "time_sec", "track_id", "confirmed", "category_id", "leaf_id",
    "confidence", "x1", "y1", "x2", "y2",
]
EVENT_FIELDS = [
    "frame", "time_sec", "track_id", "event", "source", "category_id", "product_name",
    "quantity_after", "unit_price_cents", "known_total_cents", "unpriced_count",
]


def draw_text(image, text: str, x: int, y: int, *, size: float = 0.5,
              color=(240, 240, 240), thickness: int = 1) -> None:
    """Render single lines; clip long catalog names before calling this."""
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                size, color, thickness, cv2.LINE_AA)


def draw_dashboard(frame: np.ndarray, detections: list[Detection], ledger: CartLedger,
                   crossing: LineCrossingCounter, *, count_mode: str,
                   frame_number: int, selected_track: int | None,
                   status: str, inference_ms: float | None, held: bool) -> np.ndarray:
    """Compose a new wide frame: camera on left, running cart on the right.

    Keeping the dashboard outside the camera image prevents annotations from
    obscuring the product being detected or the virtual crossing line.
    """
    height, width = frame.shape[:2]
    display_h = max(height, 480)
    display_w = width + 390
    display = np.full((display_h, display_w, 3), (31, 38, 50), dtype=np.uint8)
    display[:height, :width] = frame

    # Calibrated line + deadband. An item has to travel *across* the line;
    # simply being visible in the camera does not change the shopping list.
    if count_mode == "line":
        if crossing.axis == "y":
            y = round(height * crossing.position)
            margin = round(height * crossing.deadband / 2)
            cv2.line(display, (0, y), (width - 1, y), (255, 220, 40), 2)
            if margin:
                cv2.line(display, (0, y - margin), (width - 1, y - margin), (110, 110, 110), 1)
                cv2.line(display, (0, y + margin), (width - 1, y + margin), (110, 110, 110), 1)
        else:
            x = round(width * crossing.position)
            margin = round(width * crossing.deadband / 2)
            cv2.line(display, (x, 0), (x, height - 1), (255, 220, 40), 2)
            if margin:
                cv2.line(display, (x - margin, 0), (x - margin, height - 1), (110, 110, 110), 1)
                cv2.line(display, (x + margin, 0), (x + margin, height - 1), (110, 110, 110), 1)

    # Green means the tracker has recognized the object in enough inference
    # frames; orange is a tentative detection that cannot trigger a purchase.
    for det in detections:
        x1, y1, x2, y2 = det.xyxy
        chosen = det.track_id == selected_track
        color = (100, 235, 100) if det.confirmed else (0, 175, 255)
        if chosen and count_mode == "manual":
            color = (255, 255, 0)
        cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
        product = ledger.catalog.get(det.category_id)
        label = f"#{det.track_id} {product.name[:20]} {det.score:.2f}"
        draw_text(display, label, max(0, x1), max(16, y1 - 7),
                  size=0.44, color=color, thickness=2)

    panel_x = width + 14
    draw_text(display, "SMART CART", panel_x, 34, size=0.78, color=(160, 226, 255), thickness=2)
    draw_text(display, f"Mode: {count_mode}", panel_x, 65, size=0.51)
    draw_text(display, f"Frame: {frame_number}", panel_x, 86, size=0.45)
    timing = f"Inference: {inference_ms:.0f} ms" if inference_ms is not None else "Inference: -"
    draw_text(display, timing + (" (held)" if held else ""), panel_x, 106, size=0.42)
    cv2.line(display, (panel_x, 121), (display_w - 14, 121), (100, 115, 125), 1)
    draw_text(display, "CURRENT ITEMS", panel_x, 147, size=0.63, color=(240, 255, 255), thickness=2)

    # Show every distinct product with quantity. If many products are inside,
    # use a scrollable front-end later; this compact preview fits a prototype.
    y = 173
    visible = ledger.snapshot()
    max_rows = max(0, (display_h - 300) // 31)
    for product in visible[:max_rows]:
        qty = product["quantity"]
        name = product["name"][:29]
        price = (f"${product['subtotal_cents'] / 100:.2f}"
                 if product["subtotal_cents"] is not None else "price ?")
        draw_text(display, f"{qty}x {name}", panel_x, y, size=0.47)
        draw_text(display, price, panel_x, y + 17, size=0.41, color=(174, 214, 189))
        y += 35
    if len(visible) > max_rows:
        draw_text(display, f"+ {len(visible) - max_rows} more products...", panel_x, y, size=0.43)

    # An unmapped product still affects quantity. We explicitly separate
    # known-price subtotal from unknown prices to avoid a misleading $0 total.
    footer_y = display_h - 128
    cv2.line(display, (panel_x, footer_y), (display_w - 14, footer_y), (100, 115, 125), 1)
    draw_text(display, f"Known subtotal: ${ledger.total_known_cents / 100:.2f}",
              panel_x, footer_y + 27, size=0.59, color=(118, 244, 150), thickness=2)
    draw_text(display, f"Unpriced items: {ledger.unpriced_count}", panel_x,
              footer_y + 49, size=0.45, color=(145, 194, 255))
    draw_text(display, status[:54], panel_x, footer_y + 73, size=0.42, color=(120, 230, 255))
    help_text = "N select | A add | R remove | Q quit" if count_mode == "manual" else "Q quit | crossing counts automatically"
    draw_text(display, help_text, panel_x, footer_y + 97, size=0.4)
    return display


def save_snapshot(path: Path, ledger: CartLedger, session_id: str) -> None:
    """Write a recoverable JSON snapshot after each event and at shutdown."""
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {
        "session_id": session_id,
        "items": ledger.snapshot(),
        "known_subtotal_cents": ledger.total_known_cents,
        "unpriced_item_count": ledger.unpriced_count,
        "note": "Prototype visual crossing estimate, not a verified purchase receipt.",
    }
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(body, indent=2), encoding="utf-8")
    temp.replace(path)  # Atomic replace avoids half-written snapshots on shutdown.


def run_live_cart(
    source: str,
    detector,
    *,
    catalog: ProductCatalog | None = None,
    count_mode: str = "line",
    axis: str = "y",
    line_position: float = 0.5,
    entry_direction: str = "positive",
    deadband: float = 0.06,
    zone_hits: int = 2,
    every: int = 1,
    tracker_hits: int = 2,
    match_iou: float = 0.20,
    max_missed: int = 5,
    backend: str = "auto",
    camera_width: int | None = None,
    camera_height: int | None = None,
    camera_fps: float | None = None,
    fourcc: str | None = None,
    show: bool = True,
    save_video: bool = True,
    output_dir: Path = Path("outputs/live_cart"),
    max_frames: int | None = None,
) -> dict:
    """Process live camera/video frames, maintain and display a cart inventory.

    The detector is injected so tests can use a deterministic fake rather than
    downloading a 213 MB model. On the Pi, pass GroceryDetector instead.
    """
    if count_mode not in ("line", "manual"):
        raise ValueError("count_mode must be line or manual")
    if count_mode == "manual" and not show:
        raise ValueError("Manual mode needs a visible window (remove --headless)")
    if every < 1:
        raise ValueError("every must be >= 1")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    catalog = catalog or ProductCatalog()
    ledger = CartLedger(catalog)
    crossing = LineCrossingCounter(
        axis=axis, position=line_position, entry_direction=entry_direction,
        deadband=deadband, dwell=zone_hits,
    )
    tracker = SimpleTracker(min_hits=tracker_hits, min_iou=match_iou, max_missed=max_missed)
    capture, is_camera = open_capture(
        source, backend=backend, width=camera_width, height=camera_height,
        fps=camera_fps, fourcc=fourcc,
    )
    database = CartDatabase(output_dir / "cart.sqlite3", catalog)
    session_id = database.session_id
    csv_detection = output_dir / "detections.csv"
    csv_events = output_dir / "cart_events.csv"
    snapshot = output_dir / "cart_snapshot.json"
    movie_path = output_dir / "cart_preview.mp4"
    writer = None
    total_frames = 0
    inferred = 0
    event_count = 0
    last_detections: list[Detection] = []
    selected_idx = 0
    status = "Waiting for a crossing..." if count_mode == "line" else "Choose a detection, then A/R"
    inference_ms: float | None = None
    clock_start = time.perf_counter()
    # Many USB cameras incorrectly report FPS=0 or 1000; the writer therefore
    # falls back to 20 FPS. This is a playback approximation, not actual latency.
    declared_fps = capture.get(cv2.CAP_PROP_FPS)
    playback_fps = float(declared_fps) if 1 <= declared_fps <= 120 else 20.0
    print(f"Session {session_id} | mode={count_mode} | source={source}", flush=True)

    try:
        with csv_detection.open("w", newline="", encoding="utf-8") as detections_file, \
             csv_events.open("w", newline="", encoding="utf-8") as events_file:
            det_log = csv.DictWriter(detections_file, fieldnames=DETECTION_FIELDS)
            event_log = csv.DictWriter(events_file, fieldnames=EVENT_FIELDS)
            det_log.writeheader()
            event_log.writeheader()
            save_snapshot(snapshot, ledger, session_id)

            while max_frames is None or total_frames < max_frames:
                ok, frame = capture.read()
                if not ok:
                    # For both files (normal EOF) and disconnected cameras,
                    # stop rather than spinning indefinitely at 100% CPU.
                    break
                total_frames += 1
                seconds = (time.perf_counter() - clock_start) if is_camera else (total_frames - 1) / playback_fps
                is_inference_frame = (total_frames - 1) % every == 0

                if is_inference_frame:
                    tick = time.perf_counter()
                    last_detections = tracker.update(detector.predict(frame))
                    inference_ms = (time.perf_counter() - tick) * 1000
                    inferred += 1
                    for det in last_detections:
                        x1, y1, x2, y2 = det.xyxy
                        det_log.writerow({
                            "frame": total_frames, "time_sec": round(seconds, 3),
                            "track_id": det.track_id, "confirmed": int(det.confirmed),
                            "category_id": det.category_id, "leaf_id": det.leaf_id,
                            "confidence": round(det.score, 4),
                            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                        })
                    if count_mode == "line":
                        for event in crossing.update(last_detections, frame.shape[:2], ledger):
                            _record_event(event, total_frames, seconds, ledger,
                                          event_log, database, snapshot, session_id)
                            event_count += 1
                            status = f"{event.action}: {catalog.get(event.category_id).name}"

                # A possible physical item may occupy multiple bounding boxes;
                # selection in manual mode only chooses a single confirmed track.
                choices = sorted((d for d in last_detections if d.confirmed),
                                 key=lambda d: d.track_id or 0)
                if choices:
                    selected_idx %= len(choices)
                    selected = choices[selected_idx]
                else:
                    selected = None
                    selected_idx = 0

                annotated = draw_dashboard(
                    frame, last_detections, ledger, crossing,
                    count_mode=count_mode, frame_number=total_frames,
                    selected_track=(selected.track_id if selected else None),
                    status=status, inference_ms=inference_ms, held=not is_inference_frame,
                )
                if save_video:
                    if writer is None:
                        out_h, out_w = annotated.shape[:2]
                        writer = cv2.VideoWriter(
                            str(movie_path), cv2.VideoWriter_fourcc(*"mp4v"),
                            playback_fps, (out_w, out_h),
                        )
                        if not writer.isOpened():
                            raise RuntimeError(f"Cannot create MP4 at {movie_path}")
                    writer.write(annotated)

                if show:
                    cv2.imshow("Smart Cart Live Checkout | Q to quit", annotated)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    if count_mode == "manual":
                        if key == ord("n") and choices:
                            selected_idx = (selected_idx + 1) % len(choices)
                        elif key in (ord("a"), ord("r")):
                            if selected is None:
                                status = "No confirmed object selected"
                            else:
                                action = "ADD" if key == ord("a") else "REMOVE"
                                event = ledger.apply(action, selected.category_id,
                                                     selected.track_id, source="manual")
                                if event:
                                    _record_event(event, total_frames, seconds, ledger,
                                                  event_log, database, snapshot, session_id)
                                    event_count += 1
                                    status = f"MANUAL {event.action}: {catalog.get(event.category_id).name}"
                                else:
                                    status = "Cannot remove: item quantity is already 0"
                if total_frames % 50 == 0:
                    print(f"Frames {total_frames} | model calls {inferred} | events {event_count} | "
                          f"known subtotal ${ledger.total_known_cents / 100:.2f}", flush=True)
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()
        save_snapshot(snapshot, ledger, session_id)
        database.close()

    if total_frames == 0:
        raise RuntimeError("Source opened but returned no video frames")
    result = {
        "session_id": session_id, "source": str(source), "mode": count_mode,
        "frames": total_frames, "inference_frames": inferred,
        "events": event_count, "cart": ledger.snapshot(),
        "known_subtotal_cents": ledger.total_known_cents,
        "unpriced_items": ledger.unpriced_count,
        "camera": is_camera,
        "cart_json": str(snapshot), "events_csv": str(csv_events),
        "detections_csv": str(csv_detection),
        "database": str(output_dir / "cart.sqlite3"),
        "video": str(movie_path) if save_video else None,
        "note": "Crossing is a visual estimate; check for occlusion and missed crossings.",
    }
    print(json.dumps(result, indent=2))
    return result


def _record_event(event: CartEvent, frame: int, seconds: float, ledger: CartLedger,
                  csv_writer, database: CartDatabase, snapshot: Path, session_id: str) -> None:
    """Persist each event immediately in CSV, SQLite and the live JSON snapshot."""
    product = ledger.catalog.get(event.category_id)
    csv_writer.writerow({
        "frame": frame, "time_sec": round(seconds, 3),
        "track_id": event.track_id, "event": event.action,
        "source": event.source, "category_id": event.category_id,
        "product_name": product.name, "quantity_after": event.quantity_after,
        "unit_price_cents": product.price_cents,
        "known_total_cents": ledger.total_known_cents,
        "unpriced_count": ledger.unpriced_count,
    })
    database.write(event, frame, seconds)
    save_snapshot(snapshot, ledger, session_id)
    print(f"{seconds:.1f}s {event.action:<6} {product.name} "
          f"(quantity now {event.quantity_after})", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description="SmartCart live inventory using hYOLO + OpenCV")
    parser.add_argument("--source", default="0", help="USB camera index (0), /dev/video0, or .mp4 path")
    parser.add_argument("--backend", default="auto", choices=("auto", "v4l2", "dshow", "msmf", "avfoundation"))
    parser.add_argument("--camera-width", type=int, default=None, help="Requested USB webcam capture width")
    parser.add_argument("--camera-height", type=int, default=None, help="Requested USB webcam capture height")
    parser.add_argument("--camera-fps", type=float, default=None, help="Requested camera FPS (may be ignored)")
    parser.add_argument("--fourcc", default=None, help="Camera pixel codec, e.g. MJPG")
    parser.add_argument("--model", default=None, help="Optional local model.onnx, otherwise download from Hugging Face")
    parser.add_argument("--mapping", default=None, help="Optional local l3_to_coco.json")
    parser.add_argument("--catalog", default=None, help="Verified JSON category->SKU/name/price mapping")
    parser.add_argument("--count-mode", default="line", choices=("line", "manual"),
                        help="Line-crossing counts automatically, manual uses A/R keys")
    parser.add_argument("--axis", default="y", choices=("x", "y"), help="y: horizontal line, x: vertical line")
    parser.add_argument("--line-position", type=float, default=0.5,
                        help="Line position as fraction of frame width/height")
    parser.add_argument("--entry-direction", default="positive", choices=("positive", "negative"),
                        help="positive means down/right is adding; negative means up/left")
    parser.add_argument("--deadband", type=float, default=0.06, help="Ignore jitter near line; fraction of image")
    parser.add_argument("--zone-hits", type=int, default=2, help="Consecutive inferred frames per stable zone")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--nms-iou", type=float, default=0.45)
    parser.add_argument("--every", type=int, default=1, help="Run model every N frames (slower Pi can use 2)")
    parser.add_argument("--tracker-hits", type=int, default=2)
    parser.add_argument("--match-iou", type=float, default=0.20)
    parser.add_argument("--max-missed", type=int, default=5)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--output-dir", default="outputs/live_cart")
    parser.add_argument("--headless", action="store_true", help="No preview window; useful over Pi SSH")
    parser.add_argument("--no-save-video", action="store_true", help="Avoid MP4 writing (lower CPU usage)")
    return parser.parse_args()


def main():
    args = parse_args()
    if not 0 <= args.conf <= 1:
        raise SystemExit("--conf must be between 0 and 1")
    catalog = ProductCatalog.from_json(args.catalog)
    detector = GroceryDetector(
        model_path=args.model,
        mapping_path=args.mapping,
        threshold=args.conf,
        nms_iou=args.nms_iou,
        labels_path=None,  # Cart/catalog naming must come from verified product metadata.
    )
    run_live_cart(
        args.source, detector, catalog=catalog, count_mode=args.count_mode,
        axis=args.axis, line_position=args.line_position,
        entry_direction=args.entry_direction, deadband=args.deadband,
        zone_hits=args.zone_hits, every=args.every,
        tracker_hits=args.tracker_hits, match_iou=args.match_iou,
        max_missed=args.max_missed, backend=args.backend,
        camera_width=args.camera_width, camera_height=args.camera_height,
        camera_fps=args.camera_fps, fourcc=args.fourcc, show=not args.headless,
        save_video=not args.no_save_video, output_dir=Path(args.output_dir),
        max_frames=args.max_frames,
    )


if __name__ == "__main__":
    main()
