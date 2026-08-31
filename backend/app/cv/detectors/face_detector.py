from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
from ultralytics import YOLO
import structlog

logger = structlog.stdlib.get_logger(__name__)


# Standard ArcFace 112x112 reference landmarks
ARCFACE_REFERENCE_LANDMARKS = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


@dataclass
class FaceDetection:
    bbox: tuple[float, float, float, float]
    confidence: float
    landmarks: np.ndarray
    aligned_face: Optional[np.ndarray] = field(default=None, repr=False)

    @property
    def center(self) -> tuple[float, float]:
        return (
            (self.bbox[0] + self.bbox[2]) / 2.0,
            (self.bbox[1] + self.bbox[3]) / 2.0,
        )

    @property
    def area(self) -> float:
        return max(0.0, self.bbox[2] - self.bbox[0]) * max(
            0.0, self.bbox[3] - self.bbox[1]
        )


class FaceDetector:
    """
    YOLO-based face detector.

    Uses the custom trained WIDER FACE YOLO model and returns
    FaceDetection objects compatible with the existing pipeline.
    """

    MODEL_PATH = (
        r"D:\VisionAI-Aegis-main\runs\detect\runs\face_detection"
        r"\wider_face-2\weights\best.pt"
    )

    def __init__(
        self,
        session=None,
        confidence_threshold: float = 0.40,
        device: int = 0,
    ):
        self.confidence_threshold = confidence_threshold
        self.device = device

        logger.info(
            "face_detector.loading_yolo",
            model=self.MODEL_PATH,
            device=self.device,
        )

        self.model = YOLO(self.MODEL_PATH)

        logger.info("face_detector.yolo_loaded")

    def detect(
        self,
        frame: np.ndarray,
        align: bool = True,
    ) -> list[FaceDetection]:
        """
        Detect faces in a BGR OpenCV frame.
        """

        if frame is None or frame.size == 0:
            return []

        try:
            results = self.model.predict(
                source=frame,
                conf=self.confidence_threshold,
                device=self.device,
                verbose=False,
            )
        except Exception as exc:
            logger.error(
                "face_detector.inference_failed",
                error=str(exc),
            )
            return []

        if not results:
            return []

        result = results[0]

        if result.boxes is None:
            return []

        detections: list[FaceDetection] = []

        for box in result.boxes:
            xyxy = box.xyxy[0].cpu().numpy()
            confidence = float(box.conf[0].cpu().item())

            x1, y1, x2, y2 = map(float, xyxy)

            # Clamp coordinates to image boundaries
            h, w = frame.shape[:2]

            x1 = max(0.0, min(x1, w - 1))
            y1 = max(0.0, min(y1, h - 1))
            x2 = max(0.0, min(x2, w - 1))
            y2 = max(0.0, min(y2, h - 1))

            if x2 <= x1 or y2 <= y1:
                continue

            # YOLO does not provide facial landmarks.
            # We therefore create an approximate 5-point layout
            # inside the detected face box for compatibility
            # with the existing ArcFace pipeline.
            landmarks = self._estimate_landmarks(
                x1, y1, x2, y2
            )

            aligned_face = None

            if align:
                aligned_face = self._align_face(
                    frame,
                    landmarks,
                )

            detections.append(
                FaceDetection(
                    bbox=(x1, y1, x2, y2),
                    confidence=confidence,
                    landmarks=landmarks,
                    aligned_face=aligned_face,
                )
            )

        return detections

    @staticmethod
    def _estimate_landmarks(
        x1: float,
        y1: float,
        x2: float,
        y2: float,
    ) -> np.ndarray:
        """
        Estimate five facial landmarks from the bounding box.

        NOTE:
        These are approximate landmarks because the trained YOLO
        model detects face boxes only.
        """

        width = x2 - x1
        height = y2 - y1

        landmarks = np.array(
            [
                # left eye
                [x1 + 0.30 * width, y1 + 0.38 * height],

                # right eye
                [x1 + 0.70 * width, y1 + 0.38 * height],

                # nose
                [x1 + 0.50 * width, y1 + 0.56 * height],

                # left mouth
                [x1 + 0.35 * width, y1 + 0.75 * height],

                # right mouth
                [x1 + 0.65 * width, y1 + 0.75 * height],
            ],
            dtype=np.float32,
        )

        return landmarks

    @staticmethod
    def _align_face(
        frame: np.ndarray,
        landmarks: np.ndarray,
    ) -> Optional[np.ndarray]:
        """
        Align face to the standard 112x112 ArcFace format.
        """

        try:
            transform, _ = cv2.estimateAffinePartial2D(
                landmarks,
                ARCFACE_REFERENCE_LANDMARKS,
                method=cv2.LMEDS,
            )

            if transform is None:
                return None

            aligned = cv2.warpAffine(
                frame,
                transform,
                (112, 112),
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0),
            )

            return aligned

        except Exception as exc:
            logger.warning(
                "face_detector.alignment_failed",
                error=str(exc),
            )
            return None