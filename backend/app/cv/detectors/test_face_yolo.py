import cv2
from ultralytics import YOLO

MODEL_PATH = r"D:\VisionAI-Aegis-main\runs\detect\runs\face_detection\wider_face-2\weights\best.pt"

print("Loading face model...")
model = YOLO(MODEL_PATH)

print("Starting camera...")
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Camera could not be opened.")
    raise SystemExit

while True:
    ret, frame = cap.read()

    if not ret:
        print("ERROR: Could not read camera frame.")
        break

    results = model.predict(
        source=frame,
        conf=0.40,
        device=0,
        verbose=False
    )

    annotated_frame = results[0].plot()

    cv2.imshow("YOLO Face Detection - RTX 3050", annotated_frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()