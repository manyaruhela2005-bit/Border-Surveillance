import cv2
import numpy as np

from app.cv.model_registry import ModelRegistry
from app.cv.detectors.object_detector import ObjectDetector
from app.cv.trackers.byte_tracker import ByteTracker

MODEL_PATH = r"D:\VisionAI-Aegis-main\runs\detect\runs\human_detection\crowdhuman\weights\best.onnx"

registry = ModelRegistry()

session = registry.load_model(
    "yolov8n",
    MODEL_PATH,
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
)

detector = ObjectDetector(
    session,
    confidence_threshold=0.5,
)

tracker = ByteTracker(
    high_threshold=0.5,
    low_threshold=0.1,
    match_threshold=0.15,
    max_lost_frames=30,
    min_hits=1,
)

cap = cv2.VideoCapture(0)

print("Tracking test started.")
print("Move in front of camera. Press Q to quit.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Camera frame failed.")
        break

    detections = detector.detect(frame)

    tracker_input = []

    for det in detections:
        tracker_input.append(
            (
                np.asarray(det.bbox),
                float(det.confidence),
                int(det.class_id),
            )
        )

    tracks = tracker.update(tracker_input)

    for track in tracks:
        x1, y1, x2, y2 = map(int, track.bbox)

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2,
        )

        cv2.putText(
            frame,
            f"Person ID: {track.track_id}",
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

    cv2.imshow("Human Tracking Test", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("Tracking test finished.")