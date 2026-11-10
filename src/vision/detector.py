"""YOLOv8 real-time object detection module optimized with intelligent classification disambiguation."""

from __future__ import annotations

import logging
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    """Structured detection item."""
    box: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float
    class_id: int
    class_name: str
    track_id: Optional[int] = None
    raw_class_name: Optional[str] = None


@dataclass
class DetectionResult:
    """Aggregated detection result for a frame."""
    detections: List[Detection]
    annotated_frame: np.ndarray
    latency_ms: float
    summary: str


# Class color palette for visual clarity
COLOR_PALETTE = {
    "person": (255, 128, 0),       # Orange
    "pen": (0, 220, 100),          # Emerald green
    "pencil": (0, 220, 100),
    "mouse": (255, 200, 0),        # Cyan/Gold
    "remote": (180, 100, 255),     # Violet
    "laptop": (0, 180, 255),       # Sky blue
    "keyboard": (0, 255, 255),     # Yellow
    "cell phone": (255, 100, 150), # Pink
    "book": (180, 255, 100),       # Light green
    "cup": (255, 150, 50),
    "bottle": (255, 150, 50),
}


class ObjectDetector:
    """Wraps Ultralytics YOLOv8 with GPU acceleration, FP16 half-precision, and disambiguation."""

    def __init__(
        self,
        model_path: Path | str,
        confidence_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        img_size: int = 640,
        device: str = "auto",
        use_half: bool = True,
        enable_disambiguation: bool = True,
        min_remote_aspect_ratio: float = 2.1,
        pen_min_aspect_ratio: float = 2.4,
        enable_tracking: bool = False,
    ) -> None:
        self.model_path = Path(model_path).resolve()
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.img_size = img_size
        self.use_half = use_half
        self.enable_disambiguation = enable_disambiguation
        self.min_remote_aspect_ratio = min_remote_aspect_ratio
        self.pen_min_aspect_ratio = pen_min_aspect_ratio
        self.enable_tracking = enable_tracking
        self.device = self._resolve_device(device)

        self._configure_gpu_backends()
        self.model: Optional[YOLO] = None
        self._load_model()

    def _configure_gpu_backends(self) -> None:
        """Enable high-throughput CuDNN and Tensor Core optimizations when on CUDA."""
        if self.device == "cuda" and torch.cuda.is_available():
            try:
                torch.backends.cudnn.benchmark = True
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
                logger.debug("CUDA Tensor Core and CuDNN benchmark optimizations enabled for YOLO.")
            except Exception as e:
                logger.debug(f"Could not set CUDA backend flags: {e}")

    def _resolve_device(self, requested: str) -> str:
        """Resolve target device with fallback."""
        if requested == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if requested == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA requested but not available. Falling back to CPU.")
            return "cpu"
        return requested

    def _load_model(self) -> None:
        """Load YOLO model weights with clear diagnostics and GPU warmup."""
        if not self.model_path.is_file():
            logger.warning(
                f"YOLO weights not found at {self.model_path}. "
                "Attempting to download/load standard YOLOv8 nano model..."
            )
            model_target = "yolov8n.pt"
        else:
            model_target = str(self.model_path)

        try:
            logger.info(f"Loading YOLO model from {model_target} on {self.device} (FP16={self.use_half and self.device == 'cuda'})...")
            self.model = YOLO(model_target)
            if hasattr(self.model, "to"):
                self.model.to(self.device)

            if self.device == "cuda" and torch.cuda.is_available():
                self._warmup_gpu()

            logger.info(f"YOLO model loaded successfully on {self.device}.")
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")
            raise RuntimeError(f"Could not initialize YOLO detector: {e}")

    def _warmup_gpu(self) -> None:
        """Run a lightweight dummy inference to prime CUDA kernels."""
        try:
            dummy = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
            use_fp16 = self.use_half and (self.device == "cuda")
            with torch.inference_mode():
                self.model.predict(
                    dummy,
                    conf=self.confidence_threshold,
                    imgsz=self.img_size,
                    device=self.device,
                    half=use_fp16,
                    verbose=False,
                )
            logger.debug("YOLO GPU warmup completed.")
        except Exception as w_err:
            logger.debug(f"YOLO GPU warmup skipped: {w_err}")

    def disambiguate_item(
        self,
        raw_name: str,
        box: Tuple[int, int, int, int],
        confidence: float,
        context_classes: List[str],
    ) -> Tuple[str, float]:
        """Correct known COCO-80 dataset classification shortcomings.

        1. COCO lacks a 'pen' class: Pens/pencils/styluses are routinely misclassified as 'toothbrush'.
           If aspect ratio >= pen_min_aspect_ratio or in desk context, reclassify as 'pen'.
        2. COCO confuses computer mice with TV remotes:
           Mice are compact & oval (aspect ratio < 2.1). Remotes are long & rectangular (aspect ratio >= 2.1).
           If labeled 'remote' with aspect ratio < 2.1, reclassify as 'mouse'.
        """
        if not self.enable_disambiguation:
            return raw_name, confidence

        cls_lower = raw_name.lower().strip()
        x1, y1, x2, y2 = box
        w = max(1, abs(x2 - x1))
        h = max(1, abs(y2 - y1))
        aspect_ratio = max(w, h) / min(w, h)

        desk_context = any(c in context_classes for c in ["laptop", "keyboard", "mouse", "book", "desk", "monitor", "tv"])

        # Disambiguate Toothbrush -> Pen
        if cls_lower == "toothbrush":
            if aspect_ratio >= self.pen_min_aspect_ratio or desk_context:
                return "pen", confidence

        # Disambiguate Remote -> Mouse
        elif cls_lower == "remote":
            if aspect_ratio < self.min_remote_aspect_ratio:
                return "mouse", confidence
            elif desk_context and aspect_ratio < 2.3:
                return "mouse", confidence

        return raw_name, confidence

    def detect(self, frame: np.ndarray) -> DetectionResult:
        """Run object detection on an input frame with classification refinement."""
        if self.model is None:
            raise RuntimeError("Detector model is not initialized.")

        start_time = time.perf_counter()
        detections: List[Detection] = []
        use_fp16 = self.use_half and (self.device == "cuda")

        try:
            with torch.inference_mode():
                if self.enable_tracking:
                    results = self.model.track(
                        frame,
                        conf=self.confidence_threshold,
                        iou=self.iou_threshold,
                        imgsz=self.img_size,
                        device=self.device,
                        half=use_fp16,
                        persist=True,
                        verbose=False,
                    )
                else:
                    results = self.model.predict(
                        frame,
                        conf=self.confidence_threshold,
                        iou=self.iou_threshold,
                        imgsz=self.img_size,
                        device=self.device,
                        half=use_fp16,
                        verbose=False,
                    )

            end_time = time.perf_counter()
            latency_ms = (end_time - start_time) * 1000.0

            result = results[0]

            if result.boxes is not None and len(result.boxes) > 0:
                boxes = result.boxes.xyxy.cpu().numpy()
                confs = result.boxes.conf.cpu().numpy()
                classes = result.boxes.cls.cpu().numpy().astype(int)
                track_ids = None
                if result.boxes.id is not None:
                    track_ids = result.boxes.id.cpu().numpy().astype(int)

                names = result.names
                raw_names = [names.get(int(cls_id), f"obj_{cls_id}") for cls_id in classes]

                for i in range(len(boxes)):
                    x1, y1, x2, y2 = boxes[i].astype(int)
                    cls_id = int(classes[i])
                    raw_cls_name = raw_names[i]
                    conf = float(confs[i])
                    t_id = int(track_ids[i]) if track_ids is not None else None
                    box_tuple = (int(x1), int(y1), int(x2), int(y2))

                    # Disambiguate classification
                    refined_name, refined_conf = self.disambiguate_item(
                        raw_name=raw_cls_name,
                        box=box_tuple,
                        confidence=conf,
                        context_classes=raw_names,
                    )

                    detections.append(
                        Detection(
                            box=box_tuple,
                            confidence=refined_conf,
                            class_id=cls_id,
                            class_name=refined_name,
                            track_id=t_id,
                            raw_class_name=raw_cls_name,
                        )
                    )

            # Render custom annotated frame showing disambiguated labels
            annotated_frame = self.draw_detections(frame, detections)
            summary = self.build_detection_summary(detections)

            return DetectionResult(
                detections=detections,
                annotated_frame=annotated_frame,
                latency_ms=latency_ms,
                summary=summary,
            )

        except torch.cuda.OutOfMemoryError:
            logger.error("CUDA Out of Memory during detection! Switching to CPU fallback...")
            torch.cuda.empty_cache()
            self.device = "cpu"
            if hasattr(self.model, "to"):
                self.model.to("cpu")
            return self.detect(frame)
        except Exception as e:
            logger.error(f"Detection inference error: {e}")
            end_time = time.perf_counter()
            return DetectionResult(
                detections=[],
                annotated_frame=frame.copy(),
                latency_ms=(end_time - start_time) * 1000.0,
                summary="",
            )

    @staticmethod
    def draw_detections(frame: np.ndarray, detections: List[Detection]) -> np.ndarray:
        """Render clean, readable bounding boxes with corrected class labels."""
        canvas = frame.copy()

        for det in detections:
            x1, y1, x2, y2 = det.box
            cls_name = det.class_name
            conf = det.confidence
            color = COLOR_PALETTE.get(cls_name.lower(), (0, 255, 128))

            # Draw bounding box
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

            # Build label text
            if det.track_id is not None:
                label = f"#{det.track_id} {cls_name} {conf:.2f}"
            else:
                label = f"{cls_name} {conf:.2f}"

            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.55
            thickness = 1
            (lbl_w, lbl_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)

            # Label banner
            lbl_y1 = max(0, y1 - lbl_h - 6)
            lbl_y2 = y1
            lbl_x2 = min(canvas.shape[1], x1 + lbl_w + 6)

            cv2.rectangle(canvas, (x1, lbl_y1), (lbl_x2, lbl_y2), color, -1)
            cv2.putText(
                canvas,
                label,
                (x1 + 3, y1 - 4),
                font,
                font_scale,
                (10, 10, 10),
                thickness,
                cv2.LINE_AA,
            )

        return canvas

    @staticmethod
    def build_detection_summary(detections: List[Detection]) -> str:
        """Create a factual, natural summary of detected objects with proper pluralization."""
        if not detections:
            return ""

        counts = Counter(d.class_name for d in detections)
        items = []
        for name, count in sorted(counts.items(), key=lambda x: -x[1]):
            if count == 1:
                items.append(f"1 {name}")
            else:
                # Custom irregular plurals
                if name.lower() == "mouse":
                    plural = "mice"
                elif name.lower() == "person":
                    plural = "people"
                elif name.endswith("s") or name.endswith("sh") or name.endswith("ch"):
                    plural = name + "es"
                else:
                    plural = name + "s"
                items.append(f"{count} {plural}")

        return ", ".join(items)
