"""YOLO object detector wrapper."""

import cv2
import numpy as np
import torch
from ultralytics import YOLO

# Patch torch.load to disable weights_only for YOLO model loading
_original_torch_load = torch.load

def _patched_torch_load(f, *args, **kwargs):
    """Patched torch.load that disables weights_only by default for YOLO models."""
    # Set weights_only to False if not explicitly provided
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _original_torch_load(f, *args, **kwargs)

torch.load = _patched_torch_load


class YOLODetector:
    """Wrapper for YOLOv8 object detection."""

    def __init__(self, model_name="yolov8m", confidence_threshold=0.5, device=0):
        """
        Initialize YOLO detector.

        Args:
            model_name: YOLOv8 model size (yolov8n, yolov8s, yolov8m, yolov8l, yolov8x)
            confidence_threshold: Detection confidence threshold
            device: GPU device ID (0 for first GPU, 'cpu' for CPU)
        """
        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.device = device
        
        self.model = YOLO(f"{model_name}.pt")
        self.class_names = self.model.names

    def detect(self, frame):
        """
        Detect objects in a frame.

        Args:
            frame: Input frame (numpy array)

        Returns:
            List of detections with format [[x1, y1, x2, y2, confidence, class_id], ...]
        """
        results = self.model(frame, conf=self.confidence_threshold, device=self.device, verbose=False)
        detections = []

        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                confidence = float(box.conf[0])
                class_id = int(box.cls[0])

                detections.append([x1, y1, x2, y2, confidence, class_id])

        return detections

    def get_class_name(self, class_id):
        """Get class name from class ID."""
        return self.class_names.get(class_id, "Unknown")

    def get_all_class_names(self):
        """Get all class names."""
        return self.class_names
