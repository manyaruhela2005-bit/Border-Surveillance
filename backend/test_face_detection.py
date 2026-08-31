import cv2
import numpy as np
import onnxruntime as ort

from app.cv.detectors.face_detector import FaceDetector
from app.cv.recognizers.face_recognizer import FaceRecognizer


# ============================================================
# MODEL PATHS
# ============================================================

FACE_MODEL_PATH = (
    r"D:\VisionAI-Aegis-main\models\w600k_r50.onnx"
)


# ============================================================
# LOAD ARCface MODEL
# ============================================================

print("Loading ArcFace model...")

session = ort.InferenceSession(
    FACE_MODEL_PATH,
    providers=[
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ],
)

print("ArcFace model loaded.")


# ============================================================
# CREATE RECOGNIZER
# ============================================================

recognizer = FaceRecognizer(session)

print("Face recognizer initialized.")


# ============================================================
# CREATE FACE DETECTOR
# ============================================================

print("Loading face detector...")

detector = FaceDetector(
    confidence_threshold=0.40,
    device=0,
)

print("Face detector initialized.")


# ============================================================
# CAMERA
# ============================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Camera could not be opened.")
    raise SystemExit

print("Face recognition test started.")
print("Look at the camera.")
print("Press Q to quit.")


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("Camera frame failed.")
        break

    # --------------------------------------------------------
    # FACE DETECTION
    # --------------------------------------------------------

    faces = detector.detect(
        frame,
        align=True,
    )

    # --------------------------------------------------------
    # PROCESS EACH FACE
    # --------------------------------------------------------

    for face in faces:

        x1, y1, x2, y2 = map(
            int,
            face.bbox,
        )

        # Draw face box
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2,
        )

        # ----------------------------------------------------
        # FACE EMBEDDING
        # ----------------------------------------------------

        if face.aligned_face is not None:

            try:

                embedding = recognizer.get_embedding(
                    face.aligned_face
                )

                # Show embedding information
                text = (
                    f"Face | Embedding: "
                    f"{embedding.shape[0]}D"
                )

                cv2.putText(
                    frame,
                    text,
                    (x1, max(25, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

            except Exception as exc:

                print(
                    "Embedding extraction failed:",
                    exc,
                )

    # --------------------------------------------------------
    # DISPLAY
    # --------------------------------------------------------

    cv2.imshow(
        "Face Recognition Test",
        frame,
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break


# ============================================================
# CLEANUP
# ============================================================

cap.release()
cv2.destroyAllWindows()

print("Face recognition test finished.")