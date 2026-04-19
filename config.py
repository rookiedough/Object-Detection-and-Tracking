"""Configuration file for object detection and tracking system."""

# Model Configuration
MODEL_NAME = "yolov8m"  # Options: yolov8n, yolov8s, yolov8m, yolov8l, yolov8x
CONFIDENCE_THRESHOLD = 0.5
IOU_THRESHOLD = 0.45

# Input Configuration
VIDEO_SOURCE = 0  # 0 for webcam, or path to video file
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
FPS = 30

# Tracking Configuration
MAX_AGE = 30  # Maximum frames to keep track of a lost object
MIN_HITS = 3  # Minimum detections before tracking object
IOU_THRESHOLD_TRACK = 0.3  # IOU threshold for tracking

# Display Configuration
DISPLAY_LABELS = True
DISPLAY_CONFIDENCE = True
DISPLAY_TRACK_ID = True
LINE_THICKNESS = 2
FONT_SIZE = 0.6
COLOR_BGR = (0, 255, 0)  # Green color for bounding boxes

# Device Configuration
# Use 'cpu' for CPU-only, or '0' for GPU (if available)
DEVICE = "cpu"  # Change to '0' if you have a CUDA-capable GPU

# Output Configuration
SAVE_VIDEO = False
OUTPUT_VIDEO_PATH = "output/tracked_video.mp4"
ENABLE_FPS_COUNTER = True
