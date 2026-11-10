"""Standalone real-time object detection using YOLOv8 with GPU acceleration and disambiguation."""

import sys
import time
from pathlib import Path
import cv2
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.vision.detector import ObjectDetector

MODEL_PATH = PROJECT_ROOT / "models" / "yolov8n.pt"
CAMERA_INDEX = 0

detector = ObjectDetector(
    model_path=MODEL_PATH,
    confidence_threshold=0.35,
    device="auto",
    use_half=True,
    enable_disambiguation=True,
)

cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    print(f"Could not open camera at index {CAMERA_INDEX}.")
    sys.exit(1)

print(f"Camera {CAMERA_INDEX} opened successfully. Press 'q' to quit.\n")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break

        start_time = time.perf_counter()
        result = detector.detect(frame)
        end_time = time.perf_counter()

        annotated_frame = result.annotated_frame
        fps = 1.0 / max(end_time - start_time, 1e-5)

        cv2.putText(
            annotated_frame,
            f"FPS: {fps:.1f} | Det: {result.latency_ms:.1f}ms [{detector.device.upper()}]",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )

        cv2.imshow("YOLOv8 Detection (Optimized)", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    cap.release()
    cv2.destroyAllWindows()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("Exited cleanly.")
