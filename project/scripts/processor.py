import argparse
import logging
import sys
from pathlib import Path

import cv2
import fire
import numpy as np

from src.license_plate_detector import My_LicensePlate_Model

import random

# Configure logging
log_path = Path("data/app.log")
log_path.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(log_path), # Saves to ./data/app.log on host
        logging.StreamHandler(sys.stdout) # Forces output to Docker console
    ]
)


class MockLicensePlateModel:
    def detect_plates(self, frame):
        # Get frame dimensions
        height, width = frame.shape[:2]

        # Generate random top-left corner
        x1 = random.randint(0, int(width * 0.7))
        y1 = random.randint(0, int(height * 0.7))

        # Generate random width and height for the box (e.g., 100-200px)
        x2 = x1 + random.randint(100, 200)
        y2 = y1 + random.randint(50, 100)

        # Ensure box doesn't go off-screen
        x2, y2 = min(x2, width), min(y2, height)

        return [{"bbox": [x1, y1, x2, y2], "confidence": random.uniform(0.7, 0.99)}]


class DetectionVisualizer:
    """Handles drawing detections on frames."""

    def __init__(self, box_color=(0, 255, 0), text_color=(255, 255, 255)):
        self.box_color = box_color
        self.text_color = text_color
        self.font = cv2.FONT_HERSHEY_SIMPLEX

    def draw_detections(self, frame: np.ndarray, detections: list) -> np.ndarray:
        """
        Draw bounding boxes and confidence scores for detected license plates.

        Args:
            frame: Input video frame
            detections: List of detection dictionaries with 'bbox' and 'confidence' keys

        Returns:
            Frame with drawn detections
        """
        annotated_frame = frame.copy()

        for detection in detections:
            try:
                # Extract bounding box coordinates and confidence
                if "bbox" in detection:
                    x1, y1, x2, y2 = detection["bbox"]
                else:
                    logging.warning(f"Unexpected detection format: {detection}")
                    continue

                confidence = detection["confidence"]

                # Draw bounding box
                cv2.rectangle(
                    annotated_frame,
                    (int(x1), int(y1)),
                    (int(x2), int(y2)),
                    self.box_color,
                    2,
                )

                # Draw label with confidence
                label = f"Plate: {confidence:.2f}"
                label_size, _ = cv2.getTextSize(label, self.font, 0.5, 2)
                label_y = int(y1) - 10 if int(y1) - 10 > 20 else int(y1) + 20

                # Draw label background
                cv2.rectangle(
                    annotated_frame,
                    (int(x1), label_y - label_size[1] - 5),
                    (int(x1) + label_size[0] + 5, label_y + 5),
                    self.box_color,
                    -1,
                )

                # Draw label text
                cv2.putText(
                    annotated_frame,
                    label,
                    (int(x1) + 2, label_y),
                    self.font,
                    0.5,
                    self.text_color,
                    2,
                )

                logging.debug(
                    f"Drew detection: bbox=({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}), conf={confidence:.3f}"
                )

            except (KeyError, ValueError, TypeError) as e:
                logging.error(f"Error drawing detection {detection}: {e}")
                continue

        return annotated_frame


class Processor:
    """Handles video file/stream processing with license plate detection."""

    def __init__(
        self, model: My_LicensePlate_Model, detection_visualizer: DetectionVisualizer
    ):
        """
        Initialize the video processor.

        Args:
            model: Trained license plate detection model
            input_path: Path to input video file
            output_path: Path to save processed video
        """
        self.model = model
        self.detection_visualizer = detection_visualizer

        logging.info(f"VideoProcessor initialized")

    def video(self, input_path="input/traffic.mp4", output_path="output/result.mp4") -> bool:
        """
        Process the input video file and save the result.

        Returns:
            bool: True if processing succeeded, False otherwise
        """
        logging.info("Starting video processing...")

        # Validate input
        input_file = Path(input_path)
        if not input_file.exists():
            logging.error(f"Input video not found: {input_path}")
            return False
        
        # Ensure output dir exists
        output_file = Path(output_path)
        
        output_dir = output_file.parent
        if not output_dir.exists():
            output_dir.mkdir(parents=True, exist_ok=True)
            logging.info(f"Created output directory: {output_dir}")
        

        # Open video capture
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            logging.error(f"Failed to open video file: {input_path}")
            return False

        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        logging.info(
            f"Video properties: {width}x{height}, {fps} FPS, {total_frames} frames"
        )

        # Initialize video writer
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

        if not out.isOpened():
            logging.error(f"Failed to create output video file: {output_path}")
            cap.release()
            return False

        frame_count = 0
        detection_count = 0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    logging.info(
                        f"End of video reached. Processed {frame_count} frames."
                    )
                    break

                frame_count += 1

                # Run detection
                try:
                    detections = self.model.detect_plates(frame)
                    detection_count += len(detections)

                    if detections:
                        logging.debug(
                            f"Frame {frame_count}: {len(detections)} plate(s) detected"
                        )

                    # Draw detections on frame
                    annotated_frame = self.detection_visualizer.draw_detections(
                        frame, detections
                    )

                    # Write frame to output video
                    out.write(annotated_frame)

                except Exception as e:
                    logging.error(f"Error processing frame {frame_count}: {e}")
                    # Write original frame if detection fails
                    out.write(frame)
                    continue

                # Progress update every 100 frames
                if frame_count % 100 == 0:
                    progress = (
                        (frame_count / total_frames) * 100 if total_frames > 0 else 0
                    )
                    logging.info(
                        f"Progress: {progress:.1f}% ({frame_count}/{total_frames} frames)"
                    )

        except KeyboardInterrupt:
            logging.info("Processing interrupted by user")
        except Exception as e:
            logging.error(f"Unexpected error during video processing: {e}")
            return False
        finally:
            cap.release()
            out.release()
            cv2.destroyAllWindows()

        logging.info(f"Video processing completed. Output saved to: {output_path}")
        logging.info(
            f"Total frames: {frame_count}, Total detections: {detection_count}"
        )
        return True

    def stream(self, source=0, skip_N=3):
        """
        Args:
            source: 0 for webcam, or "rtsp://..." for stream
            skip_N: Only run the model every N frames
        """
        cap = cv2.VideoCapture(source)
        frame_count = 0
        detections = []  # Store last detections to keep drawing them on skipped frames

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1

            # Only run the heavy model every N frames
            if frame_count % skip_N == 0:
                detections = self.model.detect_plates(frame)

            # ALWAYS draw the last known detections (keeps the UI smooth)
            annotated_frame = self.detection_visualizer.draw_detections(frame, detections)

            # Show the result
            cv2.imshow("Live Detection (Press Q to Quit)", annotated_frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()


def main():
    # model = My_LicensePlate_Model(model_path=model_path)
    model = MockLicensePlateModel()
    
    detection_visualizer = DetectionVisualizer()
    
    
    fire.Fire(Processor(model, detection_visualizer))

if __name__ == "__main__":
    main()
