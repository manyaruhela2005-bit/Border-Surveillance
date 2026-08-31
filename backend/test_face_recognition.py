import cv2
import numpy as np
import onnxruntime as ort

from app.cv.detectors.face_detector import FaceDetector
from app.cv.recognizers.face_recognizer import FaceRecognizer


# ============================================================
# CONFIGURATION
# ============================================================

ARCFACE_MODEL_PATH = (
    r"D:\VisionAI-Aegis-main\models\w600k_r50.onnx"
)

RECOGNITION_THRESHOLD = 0.45


# ============================================================
# LOAD ARCFACE
# ============================================================

print("Loading ArcFace model...")

session = ort.InferenceSession(
    ARCFACE_MODEL_PATH,
    providers=[
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ],
)

print("ArcFace model loaded.")

recognizer = FaceRecognizer(session)

print("Face recognizer initialized.")


# ============================================================
# LOAD FACE DETECTOR
# ============================================================

print("Loading face detector...")

detector = FaceDetector(
    confidence_threshold=0.40,
    device=0,
)

print("Face detector initialized.")


# ============================================================
# FACE GALLERY
# ============================================================

# Dictionary:
#
# {
#     "Aditi": embedding,
#     "Rahul": embedding,
#     "Person3": embedding
# }
#
# Each embedding is a 512-dimensional vector.

gallery = {}


# ============================================================
# CAMERA
# ============================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("ERROR: Camera could not be opened.")
    raise SystemExit


print()
print("================================================")
print("MULTI-PERSON FACE RECOGNITION")
print("================================================")
print()
print("Controls:")
print("R = Register current face")
print("L = Show registered people")
print("C = Clear gallery")
print("Q = Quit")
print()
print("Look at the camera.")
print()


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    ret, frame = cap.read()

    if not ret:

        print("Camera frame failed.")
        break


    # --------------------------------------------------------
    # DETECT FACES
    # --------------------------------------------------------

    faces = detector.detect(
        frame,
        align=True,
    )


    # --------------------------------------------------------
    # CREATE EMBEDDINGS
    # --------------------------------------------------------

    current_embeddings = []

    for face in faces:

        if face.aligned_face is None:
            continue

        try:

            embedding = recognizer.get_embedding(
                face.aligned_face
            )

            current_embeddings.append(
                (face, embedding)
            )

        except Exception as exc:

            print(
                "Embedding extraction failed:",
                exc,
            )


    # --------------------------------------------------------
    # DRAW / RECOGNIZE
    # --------------------------------------------------------

    for face, embedding in current_embeddings:

        x1, y1, x2, y2 = map(
            int,
            face.bbox,
        )


        # ====================================================
        # DEFAULT
        # ====================================================

        label = "UNKNOWN"
        similarity = 0.0

        box_color = (0, 0, 255)


        # ====================================================
        # MATCH AGAINST GALLERY
        # ====================================================

        if gallery:

            best_name = None
            best_similarity = -1.0

            for name, known_embedding in gallery.items():

                sim = recognizer.compute_similarity(
                    embedding,
                    known_embedding,
                )

                if sim > best_similarity:

                    best_similarity = sim
                    best_name = name


            similarity = best_similarity


            # ------------------------------------------------
            # MATCH
            # ------------------------------------------------

            if (
                best_name is not None
                and best_similarity >= RECOGNITION_THRESHOLD
            ):

                label = (
                    f"{best_name} "
                    f"{best_similarity:.2f}"
                )

                box_color = (0, 255, 0)


            # ------------------------------------------------
            # UNKNOWN
            # ------------------------------------------------

            else:

                label = (
                    f"UNKNOWN "
                    f"{similarity:.2f}"
                )

                box_color = (0, 0, 255)


        else:

            label = "NO REGISTERED FACES"


        # ====================================================
        # DRAW FACE BOX
        # ====================================================

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            box_color,
            2,
        )


        # ====================================================
        # DRAW LABEL
        # ====================================================

        cv2.putText(
            frame,
            label,
            (x1, max(25, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            box_color,
            2,
        )


    # ========================================================
    # DISPLAY INFORMATION
    # ========================================================

    info = (
        f"Registered: {len(gallery)} | "
        f"Faces: {len(faces)}"
    )

    cv2.putText(
        frame,
        info,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )


    cv2.putText(
        frame,
        "R:Register  L:List  C:Clear  Q:Quit",
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
    )


    # ========================================================
    # SHOW CAMERA
    # ========================================================

    cv2.imshow(
        "VisionAI - Multi Person Face Recognition",
        frame,
    )


    # ========================================================
    # KEYBOARD
    # ========================================================

    key = cv2.waitKey(1) & 0xFF


    # ========================================================
    # REGISTER
    # ========================================================

    if key == ord("r"):

        if not current_embeddings:

            print()
            print("No face detected.")
            print("Please look at the camera.")
            print()

            continue


        # Use first detected face for registration

        _, new_embedding = current_embeddings[0]


        print()
        print("--------------------------------------------")

        name = input(
            "Enter name for this face: "
        ).strip()


        if not name:

            print("Invalid name.")
            print("--------------------------------------------")
            print()

            continue


        # Store normalized embedding

        gallery[name] = new_embedding.copy()


        print()
        print(
            f"Face registered successfully as: {name}"
        )

        print(
            f"Embedding shape: {new_embedding.shape}"
        )

        print(
            f"Total registered people: {len(gallery)}"
        )

        print("--------------------------------------------")
        print()


    # ========================================================
    # LIST REGISTERED PEOPLE
    # ========================================================

    elif key == ord("l"):

        print()
        print("============================================")
        print("REGISTERED PEOPLE")
        print("============================================")


        if not gallery:

            print("No people registered.")


        else:

            for index, name in enumerate(
                gallery.keys(),
                start=1,
            ):

                print(
                    f"{index}. {name}"
                )


        print(
            f"Total: {len(gallery)}"
        )

        print("============================================")
        print()


    # ========================================================
    # CLEAR GALLERY
    # ========================================================

    elif key == ord("c"):

        gallery.clear()

        print()
        print("============================================")
        print("FACE GALLERY CLEARED.")
        print("All registered people removed.")
        print("============================================")
        print()


    # ========================================================
    # QUIT
    # ========================================================

    elif key == ord("q"):

        break


# ============================================================
# CLEANUP
# ============================================================

cap.release()

cv2.destroyAllWindows()

print()
print("============================================")
print("Face recognition test finished.")
print(
    f"Total registered people: {len(gallery)}"
)
print("============================================")