"""Real-time object detection and tracking system using YOLO and centroid tracking."""

import cv2
import sys
import time
import argparse
from pathlib import Path

import config
from utils.detector import YOLODetector
from utils.tracker import CentroidTracker
from utils.visualizer import TrackingVisualizer


class ObjectDetectionTracker:
    """Main class for real-time object detection and tracking."""

    def __init__(self, video_source=0, model_name="yolov8m", conf_threshold=0.5):
        """
        Initialize detector and tracker.

        Args:
            video_source: 0 for webcam, or path to video file
            model_name: YOLOv8 model size
            conf_threshold: Detection confidence threshold
        """
        print(f"[INFO] Loading YOLO model: {model_name}...")
        self.detector = YOLODetector(model_name=model_name, confidence_threshold=conf_threshold, device=config.DEVICE)

        print(f"[INFO] Initializing tracker...")
        self.tracker = CentroidTracker(
            max_distance=50,
            max_age=config.MAX_AGE,
            min_hits=config.MIN_HITS
        )

        print(f"[INFO] Initializing visualizer...")
        self.visualizer = TrackingVisualizer(
            line_thickness=config.LINE_THICKNESS,
            font_size=config.FONT_SIZE,
            color_bgr=config.COLOR_BGR
        )

        print(f"[INFO] Opening video source: {video_source}...")
        self.cap = cv2.VideoCapture(video_source)
        if not self.cap.isOpened():
            raise ValueError(f"Failed to open video source: {video_source}")

        # Get video properties
        self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = int(self.cap.get(cv2.CAP_PROP_FPS)) or 30

        print(f"[INFO] Video properties - Width: {self.frame_width}, Height: {self.frame_height}, FPS: {self.fps}")

        # Video writer setup
        self.video_writer = None
        if config.SAVE_VIDEO:
            self._setup_video_writer()

        self.frame_count = 0

    def _setup_video_writer(self):
        """Setup video writer for saving output."""
        Path(config.OUTPUT_VIDEO_PATH).parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.video_writer = cv2.VideoWriter(
            config.OUTPUT_VIDEO_PATH,
            fourcc,
            self.fps,
            (self.frame_width, self.frame_height)
        )
        print(f"[INFO] Video writer initialized. Output: {config.OUTPUT_VIDEO_PATH}")

    def process_frame(self, frame):
        """
        Process single frame for detection and tracking.

        Args:
            frame: Input frame

        Returns:
            Annotated frame with detections and tracks
        """
        # Detect objects
        detections = self.detector.detect(frame)

        # Update tracker with detections
        tracked_objects = self.tracker.update(detections)

        # Visualize results
        annotated_frame = self.visualizer.draw_tracks(
            frame,
            tracked_objects,
            self.detector,
            display_conf=config.DISPLAY_CONFIDENCE,
            display_id=config.DISPLAY_TRACK_ID,
            display_label=config.DISPLAY_LABELS
        )

        return annotated_frame

    def run(self, show_fps=True):
        """
        Run real-time detection and tracking.

        Args:
            show_fps: Whether to display FPS counter
        """
        print("[INFO] Starting detection and tracking... Press 'q' to quit, 's' to save frame")

        frame_times = []
        max_fps_history = 30

        try:
            while True:
                start_time = time.time()
                ret, frame = self.cap.read()

                if not ret:
                    print("[INFO] End of video reached or frame capture failed")
                    break

                self.frame_count += 1

                # Resize frame if needed
                if (self.frame_width, self.frame_height) != (config.FRAME_WIDTH, config.FRAME_HEIGHT):
                    frame = cv2.resize(frame, (config.FRAME_WIDTH, config.FRAME_HEIGHT))

                # Process frame
                annotated_frame = self.process_frame(frame)

                # Calculate FPS
                frame_time = time.time() - start_time
                frame_times.append(frame_time)
                if len(frame_times) > max_fps_history:
                    frame_times.pop(0)
                avg_fps = len(frame_times) / sum(frame_times) if sum(frame_times) > 0 else 0

                # Add info to frame
                if show_fps:
                    annotated_frame = self.visualizer.add_fps_counter(annotated_frame, avg_fps)
                    annotated_frame = self.visualizer.add_frame_info(annotated_frame, self.frame_count)

                # Display frame
                cv2.imshow("Real-Time Object Detection and Tracking", annotated_frame)

                # Save frame to video
                if self.video_writer:
                    self.video_writer.write(annotated_frame)

                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("[INFO] Quit requested")
                    break
                elif key == ord('s'):
                    frame_path = f"frame_{self.frame_count:06d}.jpg"
                    cv2.imwrite(frame_path, annotated_frame)
                    print(f"[INFO] Frame saved: {frame_path}")

        except KeyboardInterrupt:
            print("[INFO] Interrupted by user")
        finally:
            self.cleanup()

    def cleanup(self):
        """Clean up resources."""
        print("[INFO] Cleaning up resources...")
        if self.cap:
            self.cap.release()
        if self.video_writer:
            self.video_writer.release()
        cv2.destroyAllWindows()
        print("[INFO] Cleanup complete")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Real-time Object Detection and Tracking")
    parser.add_argument("--source", type=str, default="0", help="Video source (0 for webcam, or path to file)")
    parser.add_argument("--model", type=str, default="yolov8m", help="YOLO model size (yolov8n, yolov8s, yolov8m, yolov8l, yolov8x)")
    parser.add_argument("--conf", type=float, default=0.5, help="Detection confidence threshold")
    parser.add_argument("--no-fps", action="store_true", help="Disable FPS counter")

    args = parser.parse_args()

    # Convert source to int if it's a digit
    source = int(args.source) if args.source.isdigit() else args.source

    try:
        tracker = ObjectDetectionTracker(
            video_source=source,
            model_name=args.model,
            conf_threshold=args.conf
        )
        tracker.run(show_fps=not args.no_fps)
    except Exception as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
