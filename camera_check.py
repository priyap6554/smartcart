"""Test an attached USB webcam independently of the large grocery ONNX model.

Raspberry Pi: python camera_check.py --source /dev/video0 --backend v4l2
Windows:      python camera_check.py --source 0 --backend dshow
Q exits preview; --headless avoids GUI (useful over SSH).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

from camera import open_capture


def main():
    parser = argparse.ArgumentParser(description="Check USB video capture, without running YOLO")
    parser.add_argument("--source", default="0")
    parser.add_argument("--backend", default="auto", choices=("auto", "v4l2", "dshow", "msmf", "avfoundation"))
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=float, default=30)
    parser.add_argument("--fourcc", default="MJPG")
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--snapshot", default="outputs/camera_test.jpg")
    args = parser.parse_args()

    cap, _live = open_capture(
        args.source, backend=args.backend, width=args.width, height=args.height,
        fps=args.fps, fourcc=args.fourcc,
    )
    nframes = 0
    last = None
    start = time.perf_counter()
    try:
        while nframes < args.frames:
            ok, frame = cap.read()
            if not ok:
                break
            nframes += 1
            last = frame
            if not args.headless:
                cv2.imshow("USB camera test - Q to quit", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    finally:
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()

    if nframes == 0:
        raise RuntimeError("Camera opened but returned zero valid frames")
    path = Path(args.snapshot)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), last):
        raise RuntimeError(f"Unable to save last camera frame: {path}")
    elapsed = max(time.perf_counter() - start, 1e-9)
    print(f"Camera OK: {nframes} frames, {nframes / elapsed:.1f} measured preview FPS; "
          f"last frame saved to {path} ({last.shape[1]}x{last.shape[0]}).")


if __name__ == "__main__":
    main()
