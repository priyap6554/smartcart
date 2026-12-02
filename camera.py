"""Open prerecorded video or a UVC USB camera on Windows/Linux/Raspberry Pi.

Raspberry Pi USB cameras usually appear as /dev/videoN via Video4Linux2.
This adapter is for USB webcams; CSI ribbon cameras have a separate Picamera2 API.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2


def open_capture(
    source: str,
    *,
    backend: str = "auto",
    width: int | None = None,
    height: int | None = None,
    fps: float | None = None,
    fourcc: str | None = None,
) -> tuple[cv2.VideoCapture, bool]:
    """Return (capture, is_live_camera), raising a useful error if unavailable.

    Numerical sources ("0"/"1") and /dev/videoN are camera devices.
    Video paths are files. A UVC webcam on Pi uses --backend v4l2 and may
    work with --source 0 or --source /dev/video0.
    """
    source = str(source)
    is_index = source.isdecimal()
    is_video_device = source.startswith("/dev/video")
    is_stream = source.lower().startswith(("rtsp://", "http://", "https://"))
    is_live = is_index or is_video_device or is_stream

    if not is_live and not Path(source).is_file():
        raise FileNotFoundError(f"Video file does not exist: {source}")

    backends = {
        "auto": cv2.CAP_ANY,
        "v4l2": getattr(cv2, "CAP_V4L2", cv2.CAP_ANY),
        "dshow": getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY),
        "msmf": getattr(cv2, "CAP_MSMF", cv2.CAP_ANY),
        "avfoundation": getattr(cv2, "CAP_AVFOUNDATION", cv2.CAP_ANY),
    }
    if backend not in backends:
        raise ValueError(f"Unsupported camera backend: {backend}")
    if backend == "v4l2" and not sys.platform.startswith("linux"):
        raise ValueError("--backend v4l2 is only supported on Linux/Raspberry Pi OS")

    identifier = int(source) if is_index else source
    capture = cv2.VideoCapture(identifier, backends[backend])
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(
            f"Cannot open source {source!r} using {backend}. "
            "On Raspberry Pi, run 'v4l2-ctl --list-devices' and try /dev/video0 or /dev/video1; "
            "check USB permissions and whether another app is using the camera."
        )

    # Only configure cameras, not video files, since video-file properties
    # describe the encoded source and are not meaningful camera controls.
    if is_live:
        if fourcc:
            if len(fourcc) != 4:
                capture.release()
                raise ValueError("--fourcc must be four characters, e.g. MJPG")
            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        if width is not None:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height is not None:
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if fps is not None:
            capture.set(cv2.CAP_PROP_FPS, fps)
        # Some backends ignore buffer size: best-effort request to reduce lag.
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        print(
            "Camera opened: "
            f"{int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
            f"{int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))}, "
            f"requested {fps or 'default'} FPS (driver may vary).",
            flush=True,
        )
    return capture, is_live
