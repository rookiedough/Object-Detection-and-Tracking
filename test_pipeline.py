#!/usr/bin/env python
"""
Task 4: Object Detection & Tracking Pipeline Test
Tests all components of the real-time detection system
"""

import numpy as np
import cv2
from utils.detector import YOLODetector
from utils.tracker import CentroidTracker
from utils.visualizer import TrackingVisualizer

print("\n" + "="*60)
print("TASK 4: OBJECT DETECTION & TRACKING PIPELINE TEST")
print("="*60 + "\n")

try:
    print("Step 1: Initializing YOLODetector...")
    detector = YOLODetector(model_name='yolov8m', confidence_threshold=0.5, device='cpu')
    print("✓ YOLODetector initialized successfully")
    print(f"  - Model: yolov8m")
    print(f"  - Confidence: 0.5")
    print(f"  - Device: CPU")
except Exception as e:
    print(f"✗ Failed to initialize YOLODetector: {e}")
    exit(1)

try:
    print("\nStep 2: Initializing CentroidTracker...")
    tracker = CentroidTracker(max_distance=50, max_age=30, min_hits=3)
    print("✓ CentroidTracker initialized successfully")
    print(f"  - Max Distance: 50 pixels")
    print(f"  - Max Age: 30 frames")
    print(f"  - Min Hits: 3")
except Exception as e:
    print(f"✗ Failed to initialize CentroidTracker: {e}")
    exit(1)

try:
    print("\nStep 3: Initializing TrackingVisualizer...")
    visualizer = TrackingVisualizer(line_thickness=2, font_size=0.6, color_bgr=(0, 255, 0))
    print("✓ TrackingVisualizer initialized successfully")
    print(f"  - Line Thickness: 2")
    print(f"  - Font Size: 0.6")
    print(f"  - Color: Green (0, 255, 0)")
except Exception as e:
    print(f"✗ Failed to initialize TrackingVisualizer: {e}")
    exit(1)

try:
    print("\nStep 4: Testing detection on synthetic frame...")
    # Create a synthetic frame (480x640 RGB)
    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    detections = detector.detect(frame)
    print(f"✓ Detection test completed")
    print(f"  - Frame size: 480x640")
    print(f"  - Objects detected: {len(detections)}")
    if len(detections) > 0:
        print(f"  - Detection format: [x1, y1, x2, y2, confidence, class_id]")
except Exception as e:
    print(f"✗ Detection failed: {e}")
    exit(1)

try:
    print("\nStep 5: Testing tracker update...")
    tracked_objects = tracker.update(detections)
    print(f"✓ Tracker update completed")
    print(f"  - Objects being tracked: {len(tracked_objects)}")
except Exception as e:
    print(f"✗ Tracker update failed: {e}")
    exit(1)

try:
    print("\nStep 6: Testing visualization...")
    output_frame = visualizer.draw_tracks(frame, tracked_objects, detector)
    print(f"✓ Visualization completed")
    print(f"  - Output frame shape: {output_frame.shape}")
    print(f"  - Frame is valid: {output_frame.size > 0}")
except Exception as e:
    print(f"✗ Visualization failed: {e}")
    exit(1)

print("\n" + "="*60)
print("✓ ALL TASK 4 COMPONENTS WORKING CORRECTLY!")
print("="*60)
print("\nReady for real-time detection on webcam or video file:")
print("  Usage: python main.py [--source SOURCE] [--model MODEL]")
print("  Example: python main.py --source 0 --model yolov8m")
print("\n")
