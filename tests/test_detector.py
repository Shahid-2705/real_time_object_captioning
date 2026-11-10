"""Unit tests for object detector interfaces, tracking, and classification disambiguation."""

import unittest
from unittest.mock import MagicMock, patch
import numpy as np

from src.vision.detector import Detection, ObjectDetector
from src.vision.tracker import CentroidTracker


class TestDetectorAndTracker(unittest.TestCase):
    """Test object detector logic, disambiguation, and centroid tracker."""

    def test_build_detection_summary(self):
        detections = [
            Detection(box=(0, 0, 10, 10), confidence=0.9, class_id=0, class_name="person"),
            Detection(box=(10, 10, 20, 20), confidence=0.85, class_id=0, class_name="person"),
            Detection(box=(20, 20, 30, 30), confidence=0.8, class_id=56, class_name="chair"),
        ]
        summary = ObjectDetector.build_detection_summary(detections)
        self.assertEqual(summary, "2 people, 1 chair")

    def test_irregular_plurals(self):
        detections = [
            Detection(box=(0, 0, 10, 10), confidence=0.9, class_id=64, class_name="mouse"),
            Detection(box=(10, 10, 20, 20), confidence=0.85, class_id=64, class_name="mouse"),
            Detection(box=(20, 20, 30, 30), confidence=0.8, class_id=79, class_name="pen"),
            Detection(box=(30, 30, 40, 40), confidence=0.8, class_id=79, class_name="pen"),
        ]
        summary = ObjectDetector.build_detection_summary(detections)
        self.assertEqual(summary, "2 mice, 2 pens")

    @patch("src.vision.detector.YOLO")
    def test_disambiguate_toothbrush_to_pen(self, mock_yolo):
        mock_instance = MagicMock()
        mock_yolo.return_value = mock_instance

        detector = ObjectDetector(model_path="models/yolov8n.pt", device="cpu", enable_disambiguation=True)

        # Elongated box (aspect ratio 120/15 = 8.0)
        box = (10, 10, 25, 130)
        refined_name, conf = detector.disambiguate_item(
            raw_name="toothbrush",
            box=box,
            confidence=0.75,
            context_classes=["person"],
        )
        self.assertEqual(refined_name, "pen")

    @patch("src.vision.detector.YOLO")
    def test_disambiguate_remote_to_mouse(self, mock_yolo):
        mock_instance = MagicMock()
        mock_yolo.return_value = mock_instance

        detector = ObjectDetector(model_path="models/yolov8n.pt", device="cpu", enable_disambiguation=True)

        # Compact mouse-like box (aspect ratio 90/60 = 1.5)
        mouse_box = (10, 10, 70, 100)
        refined_name, conf = detector.disambiguate_item(
            raw_name="remote",
            box=mouse_box,
            confidence=0.65,
            context_classes=["laptop", "keyboard"],
        )
        self.assertEqual(refined_name, "mouse")

        # Long remote box (aspect ratio 140/40 = 3.5)
        remote_box = (10, 10, 50, 150)
        refined_name2, conf2 = detector.disambiguate_item(
            raw_name="remote",
            box=remote_box,
            confidence=0.80,
            context_classes=["tv"],
        )
        self.assertEqual(refined_name2, "remote")

    def test_empty_detection_summary(self):
        summary = ObjectDetector.build_detection_summary([])
        self.assertEqual(summary, "")

    @patch("src.vision.detector.YOLO")
    def test_detector_inference_mocked(self, mock_yolo_class):
        mock_yolo_instance = MagicMock()
        mock_yolo_class.return_value = mock_yolo_instance

        mock_result = MagicMock()
        mock_result.boxes = None
        mock_yolo_instance.predict.return_value = [mock_result]

        detector = ObjectDetector(model_path="models/yolov8n.pt", device="cpu")
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        res = detector.detect(frame)

        self.assertEqual(len(res.detections), 0)
        self.assertGreaterEqual(res.latency_ms, 0.0)
        self.assertEqual(res.summary, "")

    def test_centroid_tracker(self):
        tracker = CentroidTracker(max_disappeared=5, max_distance=50.0)
        rects = [(10, 10, 30, 30)]
        objects = tracker.update(rects)
        self.assertEqual(len(objects), 1)
        self.assertIn(0, objects)
        self.assertTrue(np.array_equal(objects[0], [20, 20]))

        rects2 = [(12, 12, 32, 32)]
        objects2 = tracker.update(rects2)
        self.assertEqual(len(objects2), 1)
        self.assertIn(0, objects2)
        self.assertTrue(np.array_equal(objects2[0], [22, 22]))


if __name__ == "__main__":
    unittest.main()
