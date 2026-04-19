"""Object tracker using centroid tracking algorithm (simple SORT implementation)."""

import numpy as np
from collections import defaultdict


class CentroidTracker:
    """
    Simple centroid-based tracker (inspired by SORT algorithm).
    Tracks objects based on centroid distance between frames.
    """

    def __init__(self, max_distance=50, max_age=30, min_hits=3):
        """
        Initialize tracker.

        Args:
            max_distance: Maximum pixel distance for matching centroids
            max_age: Maximum frames to keep tracking a lost object
            min_hits: Minimum detections before considering object valid
        """
        self.max_distance = max_distance
        self.max_age = max_age
        self.min_hits = min_hits
        self.next_id = 1
        self.tracks = {}  # {track_id: track_info}
        self.frame_count = 0

    def update(self, detections):
        """
        Update tracker with new detections.

        Args:
            detections: List of detections with format [[x1, y1, x2, y2, conf, class_id], ...]

        Returns:
            List of tracked objects with format [[x1, y1, x2, y2, track_id, class_id, conf], ...]
        """
        self.frame_count += 1
        current_centroids = []
        detection_data = []

        # Calculate centroids from detections
        for detection in detections:
            x1, y1, x2, y2, conf, class_id = detection
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            current_centroids.append([cx, cy])
            detection_data.append({
                'bbox': [x1, y1, x2, y2],
                'conf': conf,
                'class_id': class_id,
                'centroid': np.array([cx, cy])
            })

        current_centroids = np.array(current_centroids) if current_centroids else np.empty((0, 2))

        # Match detections to existing tracks
        matched_tracks = self._match_detections_to_tracks(current_centroids, detection_data)

        # Update existing tracks
        for track_id, matched_detection in matched_tracks.items():
            if matched_detection is not None:
                self.tracks[track_id]['centroid'] = matched_detection['centroid']
                self.tracks[track_id]['bbox'] = matched_detection['bbox']
                self.tracks[track_id]['conf'] = matched_detection['conf']
                self.tracks[track_id]['class_id'] = matched_detection['class_id']
                self.tracks[track_id]['age'] = 0
                self.tracks[track_id]['hits'] += 1
            else:
                self.tracks[track_id]['age'] += 1

        # Create new tracks for unmatched detections
        matched_detection_indices = set()
        for detection_idx, track_id in enumerate(matched_tracks.values()):
            if track_id is not None:
                matched_detection_indices.add(detection_idx)

        for idx, detection in enumerate(detection_data):
            if idx not in matched_detection_indices:
                self.tracks[self.next_id] = {
                    'centroid': detection['centroid'],
                    'bbox': detection['bbox'],
                    'conf': detection['conf'],
                    'class_id': detection['class_id'],
                    'age': 0,
                    'hits': 1
                }
                self.next_id += 1

        # Remove old tracks
        self.tracks = {
            track_id: track_info
            for track_id, track_info in self.tracks.items()
            if track_info['age'] <= self.max_age
        }

        # Return valid tracks (with enough hits)
        output_tracks = []
        for track_id, track_info in self.tracks.items():
            if track_info['hits'] >= self.min_hits or track_info['age'] == 0:
                x1, y1, x2, y2 = track_info['bbox']
                output_tracks.append([
                    x1, y1, x2, y2,
                    track_id,
                    track_info['class_id'],
                    track_info['conf']
                ])

        return output_tracks

    def _match_detections_to_tracks(self, current_centroids, detection_data):
        """Match current detections to existing tracks."""
        matched_tracks = {}

        if len(self.tracks) == 0:
            return matched_tracks

        existing_track_ids = list(self.tracks.keys())
        existing_centroids = np.array([
            self.tracks[tid]['centroid'] for tid in existing_track_ids
        ])

        # Calculate distances using numpy
        if len(current_centroids) > 0 and len(existing_centroids) > 0:
            # Calculate pairwise distances
            distances = np.zeros((len(existing_centroids), len(current_centroids)))
            for i, existing in enumerate(existing_centroids):
                for j, current in enumerate(current_centroids):
                    distances[i, j] = np.linalg.norm(existing - current)

            # Hungarian algorithm-like matching (greedy approach)
            used_detections = set()
            for track_idx, track_id in enumerate(existing_track_ids):
                min_dist_idx = np.argmin(distances[track_idx])
                min_dist = distances[track_idx, min_dist_idx]

                if min_dist < self.max_distance and min_dist_idx not in used_detections:
                    matched_tracks[track_id] = detection_data[min_dist_idx]
                    used_detections.add(min_dist_idx)
                else:
                    matched_tracks[track_id] = None
        else:
            for track_id in existing_track_ids:
                matched_tracks[track_id] = None

        return matched_tracks

    def reset(self):
        """Reset tracker state."""
        self.tracks = {}
        self.frame_count = 0
