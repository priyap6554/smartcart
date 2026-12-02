"""Inference adapter for zrmarine/hierarchical-grocery-detector (hYOLO V4).

The model is an ONNX model with its own head; it is NOT a standard
Ultralytics YOLO checkpoint and must not be passed to YOLO(...).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

MODEL_REPO = "zrmarine/hierarchical-grocery-detector"


@dataclass
class Detection:
    xyxy: tuple[int, int, int, int]
    score: float
    leaf_id: int
    category_id: int
    label: str
    track_id: int | None = None
    confirmed: bool = False


def letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, tuple[float, int, int]]:
    """Match the model author's run.py: square letterbox, padding=114."""
    height, width = image.shape[:2]
    if height <= 0 or width <= 0:
        raise ValueError("Input frame is empty")
    ratio = min(size / width, size / height)
    target_w = int(round(width * ratio))
    target_h = int(round(height * ratio))
    resized = cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    left = (size - target_w) // 2
    top = (size - target_h) // 2
    padded = cv2.copyMakeBorder(
        resized, top, size - target_h - top, left, size - target_w - left,
        cv2.BORDER_CONSTANT, value=(114, 114, 114),
    )
    return padded, (ratio, left, top)


def iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    """Intersection-over-union for xyxy boxes."""
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def class_aware_nms(detections: list[Detection], overlap: float, max_detections: int) -> list[Detection]:
    """Greedy per-class NMS; do not suppress adjacent products of different classes."""
    results: list[Detection] = []
    grouped: dict[int, list[Detection]] = {}
    for det in detections:
        grouped.setdefault(det.leaf_id, []).append(det)
    for group in grouped.values():
        group.sort(key=lambda d: d.score, reverse=True)
        kept: list[Detection] = []
        for candidate in group:
            if all(iou(candidate.xyxy, old.xyxy) < overlap for old in kept):
                kept.append(candidate)
        results.extend(kept)
    results.sort(key=lambda d: d.score, reverse=True)
    return results[:max_detections]


def decode_output(
    output: np.ndarray,
    meta: tuple[float, int, int],
    image_shape: tuple[int, int],
    mapping: dict[int, int],
    labels: dict[int, str] | None = None,
    threshold: float = 0.25,
    nms_iou: float = 0.45,
    max_detections: int = 100,
    pre_nms_topk: int = 1500,
    min_side: float = 12.0,
) -> list[Detection]:
    """Decode the *specific* hYOLO ONNX output: [x1,y1,x2,y2,323 class scores]."""
    labels = labels or {}
    pred = np.asarray(output)
    if pred.ndim == 3:
        if pred.shape[0] != 1:
            raise ValueError(f"Expected batch size 1, received {pred.shape}")
        pred = pred[0]
    if pred.ndim != 2 or pred.shape[1] != 327:
        raise ValueError(
            f"Expected hYOLO output (N, 327) = 4 boxes + 323 scores; got {pred.shape}. "
            "Make sure model.onnx comes from zrmarine/hierarchical-grocery-detector."
        )
    ratio, left, top = meta
    height, width = image_shape
    boxes = pred[:, :4].astype(np.float32)
    class_scores = pred[:, 4:].astype(np.float32)
    class_ids = class_scores.argmax(axis=1).astype(np.int32)
    scores = np.take_along_axis(class_scores, class_ids[:, None], axis=1).ravel()
    valid = np.isfinite(scores) & (scores >= threshold)
    valid &= np.all(np.isfinite(boxes), axis=1)
    valid &= ((boxes[:, 2] - boxes[:, 0]) >= min_side)
    valid &= ((boxes[:, 3] - boxes[:, 1]) >= min_side)
    indices = np.flatnonzero(valid)
    if len(indices) > pre_nms_topk:
        best = np.argpartition(scores[indices], -pre_nms_topk)[-pre_nms_topk:]
        indices = indices[best]
    if not len(indices):
        return []
    boxes = boxes[indices].copy()
    scores = scores[indices]
    class_ids = class_ids[indices]
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - left) / ratio
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - top) / ratio
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, width)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, height)

    dets = []
    for box, score, leaf_id in zip(boxes, scores, class_ids):
        x1, y1, x2, y2 = (int(round(float(v))) for v in box)
        if x2 <= x1 or y2 <= y1:
            continue
        leaf_id = int(leaf_id)
        category = mapping.get(leaf_id, 356)  # author's unknown-category fallback
        dets.append(Detection(
            xyxy=(x1, y1, x2, y2),
            score=float(score),
            leaf_id=leaf_id,
            category_id=category,
            label=labels.get(category, f"Product ID {category}"),
        ))
    return class_aware_nms(dets, nms_iou, max_detections)


def resolve_files(model_path: str | None, mapping_path: str | None) -> tuple[Path, Path]:
    """Allow local ONNX files; otherwise download official model + ID mapping."""
    model = Path(model_path).expanduser().resolve() if model_path else None
    mapping = Path(mapping_path).expanduser().resolve() if mapping_path else None
    if model and not model.is_file():
        raise FileNotFoundError(f"Model not found: {model}")
    if mapping and not mapping.is_file():
        raise FileNotFoundError(f"Mapping not found: {mapping}")
    if model and not mapping:
        local = model.parent / "l3_to_coco.json"
        if local.is_file():
            mapping = local
    if not model or not mapping:
        try:
            from huggingface_hub import hf_hub_download
            print("Downloading/checking official Hugging Face model files (model.onnx is ~213 MB)...")
            if not model:
                model = Path(hf_hub_download(repo_id=MODEL_REPO, filename="model.onnx"))
            if not mapping:
                mapping = Path(hf_hub_download(repo_id=MODEL_REPO, filename="l3_to_coco.json"))
        except Exception as exc:
            raise RuntimeError(
                "Could not fetch the model from Hugging Face. Connect to the internet "
                "or download model.onnx and l3_to_coco.json manually and provide "
                "--model and --mapping. Original error: " + str(exc)
            ) from exc
    return model, mapping


class GroceryDetector:
    def __init__(
        self,
        model_path: str | None = None,
        mapping_path: str | None = None,
        labels_path: str | None = None,
        threshold: float = 0.25,
        nms_iou: float = 0.45,
        max_detections: int = 100,
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError("Install dependencies first: pip install -r requirements.txt") from exc

        model, mapping_file = resolve_files(model_path, mapping_path)
        with mapping_file.open("r", encoding="utf-8") as f:
            self.mapping = {int(k): int(v) for k, v in json.load(f).items()}
        self.labels: dict[int, str] = {}
        if labels_path:
            with Path(labels_path).open("r", encoding="utf-8") as f:
                self.labels = {int(k): str(v) for k, v in json.load(f).items()}

        providers = ort.get_available_providers()
        selected = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in providers]
        if not selected:
            raise RuntimeError(f"No supported ONNX runtime provider available: {providers}")
        self.session = ort.InferenceSession(str(model), providers=selected)
        inputs = self.session.get_inputs()
        if len(inputs) != 1:
            raise RuntimeError(f"Expected one ONNX input; found {len(inputs)}")
        self.input_name = inputs[0].name
        self.dtype = np.float16 if inputs[0].type == "tensor(float16)" else np.float32
        shape = inputs[0].shape
        self.size = int(shape[2]) if isinstance(shape[2], int) else 1024
        if isinstance(shape[3], int) and shape[3] != self.size:
            raise RuntimeError(f"Expected square model input, got {shape}")
        self.threshold = threshold
        self.nms_iou = nms_iou
        self.max_detections = max_detections
        print(f"Loaded {model.name} ({self.size}px, {self.dtype.__name__}); provider={self.session.get_providers()[0]}")

    def predict(self, frame: np.ndarray) -> list[Detection]:
        padded, meta = letterbox(frame, self.size)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = (rgb.transpose(2, 0, 1).astype(np.float32) / 255.0)[None].astype(self.dtype)
        output = self.session.run(None, {self.input_name: blob})[0]
        return decode_output(
            output, meta, frame.shape[:2], self.mapping, self.labels,
            self.threshold, self.nms_iou, self.max_detections,
        )
