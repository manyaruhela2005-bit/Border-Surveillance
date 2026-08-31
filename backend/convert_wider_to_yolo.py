from pathlib import Path
from PIL import Image

# ============================================================
# PATHS
# ============================================================

BASE = Path(__file__).resolve().parent

DATASET = BASE / "dataset" / "wider_face"

# WIDER FACE annotation file
ANNOTATION_FILE = (
    DATASET
    / "wider_face_split"
    / "wider_face_train_bbx_gt.txt"
)

# WIDER FACE images
IMAGE_DIR = (
    DATASET
    / "WIDER_train"
    / "images"
)

# YOLO labels will be saved here
LABEL_DIR = (
    DATASET
    / "WIDER_train"
    / "labels"
)

LABEL_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONVERSION FUNCTION
# ============================================================

def convert_annotations():

    print("=" * 60)
    print("WIDER FACE -> YOLO CONVERSION")
    print("=" * 60)

    print(f"\nAnnotation file:")
    print(ANNOTATION_FILE)

    print(f"\nImage directory:")
    print(IMAGE_DIR)

    print(f"\nLabel directory:")
    print(LABEL_DIR)

    # --------------------------------------------------------
    # Check annotation file
    # --------------------------------------------------------

    if not ANNOTATION_FILE.exists():
        print("\nERROR: Annotation file not found!")
        print(ANNOTATION_FILE)
        return

    # --------------------------------------------------------
    # Check image directory
    # --------------------------------------------------------

    if not IMAGE_DIR.exists():
        print("\nERROR: Image directory not found!")
        print(IMAGE_DIR)
        return

    print("\nPaths verified successfully.")
    print("Reading annotations...\n")

    # --------------------------------------------------------
    # Read annotation file
    # --------------------------------------------------------

    with open(
        ANNOTATION_FILE,
        "r",
        encoding="utf-8"
    ) as f:
        lines = f.readlines()

    i = 0

    total_images = 0
    total_faces = 0
    missing_images = 0
    invalid_boxes = 0

    # ========================================================
    # PROCESS EACH IMAGE
    # ========================================================

    while i < len(lines):

        image_path = lines[i].strip()
        i += 1

        # Skip empty lines
        if not image_path:
            continue

        # ----------------------------------------------------
        # Number of faces in image
        # ----------------------------------------------------

        if i >= len(lines):
            break

        try:
            num_faces = int(lines[i].strip())
        except ValueError:
            print(f"WARNING: Invalid face count for {image_path}")
            continue

        i += 1

        boxes = []

        # ----------------------------------------------------
        # Read bounding boxes
        # ----------------------------------------------------

        for _ in range(num_faces):

            if i >= len(lines):
                break

            parts = lines[i].strip().split()
            i += 1

            if len(parts) < 4:
                continue

            try:
                x = int(parts[0])
                y = int(parts[1])
                w = int(parts[2])
                h = int(parts[3])
            except ValueError:
                continue

            # Ignore invalid bounding boxes
            if w <= 0 or h <= 0:
                invalid_boxes += 1
                continue

            boxes.append((x, y, w, h))

        # ----------------------------------------------------
        # Full image path
        # ----------------------------------------------------

        image_file = IMAGE_DIR / image_path

        if not image_file.exists():

            print(
                f"WARNING: Image not found: "
                f"{image_file}"
            )

            missing_images += 1
            continue

        # ----------------------------------------------------
        # Read image dimensions
        # ----------------------------------------------------

        try:

            with Image.open(image_file) as img:
                img_width, img_height = img.size

        except Exception as e:

            print(
                f"WARNING: Could not read "
                f"{image_file}: {e}"
            )

            continue

        # ----------------------------------------------------
        # YOLO label path
        # ----------------------------------------------------

        label_file = (
            LABEL_DIR
            / Path(image_path).with_suffix(".txt")
        )

        # Create required subfolders
        label_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        # ----------------------------------------------------
        # Write YOLO annotations
        # ----------------------------------------------------

        with open(
            label_file,
            "w",
            encoding="utf-8"
        ) as out:

            for x, y, w, h in boxes:

                # WIDER FACE:
                # x, y = top-left corner
                # w, h = width and height

                # YOLO:
                # x_center, y_center, width, height
                # all normalized between 0 and 1

                x_center = (
                    x + w / 2
                ) / img_width

                y_center = (
                    y + h / 2
                ) / img_height

                width = w / img_width
                height = h / img_height

                # Class 0 = face
                out.write(
                    f"0 "
                    f"{x_center:.6f} "
                    f"{y_center:.6f} "
                    f"{width:.6f} "
                    f"{height:.6f}\n"
                )

                total_faces += 1

        total_images += 1

        # ----------------------------------------------------
        # Progress
        # ----------------------------------------------------

        if total_images % 1000 == 0:

            print(
                f"Processed {total_images} images | "
                f"{total_faces} faces"
            )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n")
    print("=" * 60)
    print("CONVERSION COMPLETE!")
    print("=" * 60)

    print(f"\nImages processed : {total_images}")
    print(f"Faces converted  : {total_faces}")
    print(f"Missing images   : {missing_images}")
    print(f"Invalid boxes    : {invalid_boxes}")

    print(f"\nYOLO labels saved to:")
    print(LABEL_DIR)

    print("\nDone!")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    convert_annotations()