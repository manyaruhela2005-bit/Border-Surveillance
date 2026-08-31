import cv2

from app.cv.model_registry import ModelRegistry
from app.cv.detectors.object_detector import ObjectDetector


MODEL_PATH = r"D:\VisionAI-Aegis-main\runs\detect\runs\human_detection\crowdhuman\weights\best.onnx"


def main():
    # Load model through ModelRegistry
    registry = ModelRegistry()

    session = registry.load_model(
        "yolov8n",
        MODEL_PATH,
        providers=[
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ],
    )

    print("Model providers:", session.get_providers())

    # Create detector
    detector = ObjectDetector(
        session,
        confidence_threshold=0.5,
    )

    # Open laptop camera
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("ERROR: Camera could not be opened.")
        return

    print("Camera started.")
    print("Press Q to quit.")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("ERROR: Could not read camera frame.")
            break

        # Run human detection
        detections = detector.detect(frame)

        # Draw bounding boxes
        for detection in detections:
            x1, y1, x2, y2 = map(int, detection.bbox)

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2,
            )

            label = f"{detection.class_name} {detection.confidence:.2f}"

            cv2.putText(
                frame,
                label,
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

        cv2.putText(
            frame,
            f"Persons: {len(detections)}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )

        cv2.imshow("VisionAI - Human Detection", frame)

        # Press Q to exit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()