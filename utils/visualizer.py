"""Visualization utilities for detection and tracking results."""

import cv2
import numpy as np


class TrackingVisualizer:
    """Visualization for detection and tracking results."""

    def __init__(self, line_thickness=2, font_size=0.6, color_bgr=(0, 255, 0)):
        """
        Initialize visualizer.

        Args:
            line_thickness: Thickness of bounding boxes
            font_size: Font size for text
            color_bgr: Color for bounding boxes in BGR format
        """
        self.line_thickness = line_thickness
        self.font_size = font_size
        self.color_bgr = color_bgr
        self.colors = self._generate_colors(100)

    def draw_tracks(self, frame, tracked_objects, detector, display_conf=True, display_id=True, display_label=True):
        """
        Draw tracked objects on frame.

        Args:
            frame: Input frame
            tracked_objects: List of tracked objects [[x1, y1, x2, y2, track_id, class_id, conf], ...]
            detector: YOLO detector for getting class names
            display_conf: Whether to display confidence
            display_id: Whether to display track ID
            display_label: Whether to display class label

        Returns:
            Annotated frame
        """
        frame_copy = frame.copy()

        for track_obj in tracked_objects:
            x1, y1, x2, y2, track_id, class_id, conf = track_obj

            # Get color for this track ID
            color = self.colors[track_id % len(self.colors)]

            # Draw bounding box
            cv2.rectangle(frame_copy, (int(x1), int(y1)), (int(x2), int(y2)), color, self.line_thickness)

            # Build label text
            label_parts = []
            if display_label:
                label_parts.append(detector.get_class_name(class_id))
            if display_conf:
                label_parts.append(f"{conf:.2f}")
            if display_id:
                label_parts.append(f"ID:{track_id}")

            label = " | ".join(label_parts)

            # Draw label background
            label_size, baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, self.font_size, 1)
            cv2.rectangle(
                frame_copy,
                (int(x1), int(y1) - label_size[1] - baseline),
                (int(x1) + label_size[0], int(y1)),
                color,
                -1
            )

            # Draw label text
            cv2.putText(
                frame_copy,
                label,
                (int(x1), int(y1) - baseline),
                cv2.FONT_HERSHEY_SIMPLEX,
                self.font_size,
                (255, 255, 255),
                1
            )

            # Draw center point
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            cv2.circle(frame_copy, (int(cx), int(cy)), 4, color, -1)

        return frame_copy

    def add_fps_counter(self, frame, fps, position=(10, 30)):
        """
        Add FPS counter to frame.

        Args:
            frame: Input frame
            fps: Current FPS
            position: Text position (x, y)

        Returns:
            Frame with FPS counter
        """
        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )
        return frame

    def add_frame_info(self, frame, frame_count, position=(10, 60)):
        """
        Add frame count information.

        Args:
            frame: Input frame
            frame_count: Current frame number
            position: Text position (x, y)

        Returns:
            Frame with frame info
        """
        cv2.putText(
            frame,
            f"Frame: {frame_count}",
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )
        return frame

    @staticmethod
    def _generate_colors(num_colors):
        """Generate distinct colors for tracking IDs."""
        colors = []
        for i in range(num_colors):
            hue = (i * 180 // num_colors) % 180
            sat = 200 + (i % 2) * 55
            val = 200 + (i % 2) * 55
            hsv_color = np.uint8([[[hue, sat, val]]])
            bgr_color = cv2.cvtColor(hsv_color, cv2.COLOR_HSV2BGR)
            colors.append(tuple(map(int, bgr_color[0][0])))
        return colors
