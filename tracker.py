"""
tracker.py
----------
Centroid-based multi-object tracker upgraded for the CSC 126 Final Project.

Backward-compatible with the classical MOG2 midterm pipeline (2-tuple
detections) while supporting YOLOv8 detections with vehicle class names and
confidence scores (4-tuple detections).
"""

from collections import deque
import math


class Track:
    """One tracked vehicle with class metadata and speed history."""

    def __init__(
        self,
        track_id,
        centroid,
        bbox,
        frame_idx,
        class_name="vehicle",
        confidence=1.0,
        history_len=30,
    ):
        self.id = track_id
        self.centroid = centroid          # (x, y) in image pixels
        self.bbox = bbox                  # (x, y, w, h)
        self.class_name = class_name      # e.g., car, motorcycle, bus, truck
        self.confidence = float(confidence)
        self.missing = 0                  # consecutive frames without a match
        self.age = 1                      # number of frames this track has lived
        # history of (timestamp_s, world_x, world_y) used for speed estimation
        self.world_history = deque(maxlen=history_len)
        self.speeds_kmh = deque(maxlen=10)  # recent speed values for smoothing
        self.speed_kmh = None             # latest smoothed speed
        self.max_speed_kmh = 0.0
        self.counted = False              # already added to the vehicle count?
        self.violation_logged = False     # already written to violations CSV?
        self.first_frame = frame_idx


class CentroidTracker:
    """Nearest-centroid multi-object tracker."""

    def __init__(self, max_distance=80, max_missing=10):
        """
        max_distance : max pixel distance between a track and a detection
                       for them to be considered the same vehicle.
        max_missing  : frames a track may go unmatched before it is deleted.
        """
        self.max_distance = max_distance
        self.max_missing = max_missing
        self.tracks = {}
        self._next_id = 1

    @staticmethod
    def _dist(a, b):
        return math.hypot(a[0] - b[0], a[1] - b[1])

    @staticmethod
    def _unpack_detection(det):
        """Support both (centroid, bbox) and (centroid, bbox, class_name, conf)."""
        if len(det) == 2:
            centroid, bbox = det
            return centroid, bbox, "vehicle", 1.0
        if len(det) == 4:
            centroid, bbox, class_name, confidence = det
            return centroid, bbox, str(class_name), float(confidence)
        raise ValueError(f"Expected 2 or 4 elements per detection, got {len(det)}")

    def update(self, detections, frame_idx):
        """
        detections : list of (centroid, bbox) or (centroid, bbox, class_name, confidence)
        Returns the dict of active tracks {id: Track}.
        """
        unpacked = [self._unpack_detection(d) for d in detections]

        # Greedy nearest-neighbour matching (sorted by distance)
        pairs = []
        for tid, tr in self.tracks.items():
            for di, (c, _, _, _) in enumerate(unpacked):
                d = self._dist(tr.centroid, c)
                if d <= self.max_distance:
                    pairs.append((d, tid, di))
        pairs.sort()

        used_tracks, used_dets = set(), set()
        for _, tid, di in pairs:
            if tid in used_tracks or di in used_dets:
                continue
            c, bbox, cls_name, conf = unpacked[di]
            tr = self.tracks[tid]
            tr.centroid = c
            tr.bbox = bbox
            tr.class_name = cls_name
            tr.confidence = conf
            tr.missing = 0
            tr.age += 1
            used_tracks.add(tid)
            used_dets.add(di)

        # Unmatched tracks -> mark missing, delete if too old
        for tid in list(self.tracks.keys()):
            if tid not in used_tracks:
                self.tracks[tid].missing += 1
                if self.tracks[tid].missing > self.max_missing:
                    del self.tracks[tid]

        # Unmatched detections -> new tracks
        for di, (c, bbox, cls_name, conf) in enumerate(unpacked):
            if di not in used_dets:
                self.tracks[self._next_id] = Track(
                    self._next_id,
                    c,
                    bbox,
                    frame_idx,
                    class_name=cls_name,
                    confidence=conf,
                )
                self._next_id += 1

        return self.tracks
