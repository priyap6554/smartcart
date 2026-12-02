"""Simple class-aware tracking across inference frames.

Uses IoU when boxes overlap and a conservative center-distance fallback when
a moving item jumps far enough between frames to lose bounding-box overlap.
This is NOT full re-identification; crossing items can still swap IDs.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot

from grocery_detector import Detection, iou


@dataclass
class Track:
    id: int
    category_id: int
    xyxy: tuple[int, int, int, int]
    hits: int = 1
    missed: int = 0


class SimpleTracker:
    """Associates nearby same-category boxes across inference frames.

    This is NOT a re-identification model. Occlusions, crossing items, or label
    changes can create new track IDs. Track IDs are not checkout item counts.
    """

    def __init__(self, min_hits: int = 2, min_iou: float = 0.25, max_missed: int = 5,
                 max_center_jump: float = 0.9):
        if min_hits < 1 or not 0 <= min_iou <= 1 or max_missed < 0 or max_center_jump <= 0:
            raise ValueError("Invalid tracker configuration")
        self.min_hits = min_hits
        self.min_iou = min_iou
        self.max_missed = max_missed
        # Relative to the object diagonal: higher permits faster motion but
        # increases the risk of mixing nearby identical-looking items.
        self.max_center_jump = max_center_jump
        self.tracks: dict[int, Track] = {}
        self.next_id = 1

    def update(self, detections: list[Detection]) -> list[Detection]:
        candidates = []
        for det_i, det in enumerate(detections):
            for track_id, track in self.tracks.items():
                if det.category_id != track.category_id:
                    continue
                overlap = iou(det.xyxy, track.xyxy)
                # A fast-moving item can shift more than its width between
                # model calls, giving IoU=0 even when it is the same object.
                ax = (det.xyxy[0] + det.xyxy[2]) / 2
                ay = (det.xyxy[1] + det.xyxy[3]) / 2
                bx = (track.xyxy[0] + track.xyxy[2]) / 2
                by = (track.xyxy[1] + track.xyxy[3]) / 2
                diagonal = max(
                    hypot(det.xyxy[2] - det.xyxy[0], det.xyxy[3] - det.xyxy[1]),
                    hypot(track.xyxy[2] - track.xyxy[0], track.xyxy[3] - track.xyxy[1]),
                    1.0,
                )
                normalized_distance = hypot(ax - bx, ay - by) / diagonal
                if overlap >= self.min_iou or normalized_distance <= self.max_center_jump:
                    # Prioritize high-overlap matches; the fallback receives
                    # a smaller score to limit identity switches.
                    match_score = overlap + max(0.0, 0.15 * (1 - normalized_distance / self.max_center_jump))
                    candidates.append((match_score, track_id, det_i))
        candidates.sort(reverse=True)
        used_tracks, used_dets = set(), set()
        for _overlap, track_id, det_i in candidates:
            if track_id in used_tracks or det_i in used_dets:
                continue
            used_tracks.add(track_id)
            used_dets.add(det_i)
            track = self.tracks[track_id]
            track.xyxy = detections[det_i].xyxy
            track.hits += 1
            track.missed = 0
            detections[det_i].track_id = track_id
            detections[det_i].confirmed = track.hits >= self.min_hits

        for track_id, track in list(self.tracks.items()):
            if track_id not in used_tracks:
                track.missed += 1
                if track.missed > self.max_missed:
                    del self.tracks[track_id]

        for det_i, det in enumerate(detections):
            if det_i in used_dets:
                continue
            track_id = self.next_id
            self.next_id += 1
            self.tracks[track_id] = Track(track_id, det.category_id, det.xyxy)
            det.track_id = track_id
            det.confirmed = self.min_hits == 1
        return detections
