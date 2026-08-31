from pathlib import Path
import json
import shutil

# ============================================================
# Paths
# ============================================================

BASE = Path(r"D:\VisionAI-Aegis-main\backend\dataset\crowdhuman")

OUT = BASE / "crowdhuman_yolo"

TRAIN_ANN = BASE / "annotation_train.odgt"
VAL_ANN = BASE / "annotation_val.odgt"

# CrowdHuman extracted image folders
TRAIN_IMAGE_DIRS = [
    BASE / "CrowdHuman_train01" / "Images",
    BASE / "CrowdHuman_train02" / "Images",
    BASE / "CrowdHuman_train03" / "Images",
]

VAL_IMAGE_DIR = BASE / "CrowdHuman_val" / "Images"

# Output folders
TRAIN_IMAGES = OUT / "train" / "images"
TRAIN_LABELS = OUT / "train" / "labels"

VAL_IMAGES = OUT / "val" / "images"
VAL_LABELS = OUT / "val" / "labels"


# ============================================================
# Create folders
# ============================================================

for folder in [
    TRAIN_IMAGES,
    TRAIN_LABELS,
    VAL_IMAGES,
    VAL_LABELS,
]:
    folder.mkdir(parents=True, exist_ok=True)


# ============================================================
# Build image lookup
# ============================================================

print("Building image index...")

image_lookup = {}

for image_dir in TRAIN_IMAGE_DIRS + [VAL_IMAGE_DIR]:
    if not image_dir.exists():
        print(f"WARNING: Folder not found: {image_dir}")
        continue

    for img in image_dir.glob("*.jpg"):
        image_lookup[img.stem] = img

print(f"Images found: {len(image_lookup)}")


# ============================================================
# Convert CrowdHuman annotations to YOLO
# ============================================================

def convert_annotation(annotation_file, split):
    if split == "train":
        output_images = TRAIN_IMAGES
        output_labels = TRAIN_LABELS
    else:
        output_images = VAL_IMAGES
        output_labels = VAL_LABELS

    converted = 0
    skipped = 0
    total_people = 0

    print(f"\nReading: {annotation_file}")

    with annotation_file.open("r", encoding="utf-8") as f:

        for line_number, line in enumerate(f, start=1):

            line = line.strip()

            if not line:
                continue

            data = json.loads(line)

            image_id = data["ID"]

            image_path = image_lookup.get(image_id)

            if image_path is None:
                skipped += 1
                continue

            # Read image dimensions
            try:
                import cv2

                image = cv2.imread(str(image_path))

                if image is None:
                    skipped += 1
                    continue

                image_height, image_width = image.shape[:2]

            except Exception:
                skipped += 1
                continue

            yolo_labels = []

            for obj in data.get("gtboxes", []):

                # We only want actual persons
                if obj.get("tag") != "person":
                    continue

                # fbox = full human/person bounding box
                fbox = obj.get("fbox")

                if not fbox or len(fbox) != 4:
                    continue

                x, y, w, h = map(float, fbox)

                # Ignore invalid boxes
                if w <= 0 or h <= 0:
                    continue

                # Convert XYWH → YOLO normalized XYWH
                x_center = x + w / 2
                y_center = y + h / 2

                x_center /= image_width
                y_center /= image_height
                w /= image_width
                h /= image_height

                # Clamp values to valid YOLO range
                x_center = max(0.0, min(1.0, x_center))
                y_center = max(0.0, min(1.0, y_center))
                w = max(0.0, min(1.0, w))
                h = max(0.0, min(1.0, h))

                # Class 0 = person
                yolo_labels.append(
                    f"0 {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}"
                )

            # Save only images that have person annotations
            if not yolo_labels:
                skipped += 1
                continue

            destination_image = output_images / image_path.name
            destination_label = output_labels / f"{image_path.stem}.txt"

            shutil.copy2(image_path, destination_image)

            destination_label.write_text(
                "\n".join(yolo_labels) + "\n",
                encoding="utf-8",
            )

            converted += 1
            total_people += len(yolo_labels)

            if converted % 1000 == 0:
                print(
                    f"{split}: {converted} images converted | "
                    f"{total_people} persons"
                )

    print(f"\n{split.upper()} COMPLETE")
    print(f"Images converted : {converted}")
    print(f"Images skipped   : {skipped}")
    print(f"Person boxes     : {total_people}")

    return converted, total_people


# ============================================================
# Run conversion
# ============================================================

train_count, train_people = convert_annotation(
    TRAIN_ANN,
    "train",
)

val_count, val_people = convert_annotation(
    VAL_ANN,
    "val",
)


# ============================================================
# Create data.yaml
# ============================================================

yaml_content = f"""path: {OUT.as_posix()}
train: train/images
val: val/images

names:
  0: person
"""

yaml_path = OUT / "data.yaml"

yaml_path.write_text(
    yaml_content,
    encoding="utf-8",
)


# ============================================================
# Final summary
# ============================================================

print("\n" + "=" * 60)
print("CROWDHUMAN → YOLO CONVERSION COMPLETE")
print("=" * 60)

print(f"Train images : {train_count}")
print(f"Train persons: {train_people}")

print(f"Val images   : {val_count}")
print(f"Val persons  : {val_people}")

print(f"\nDataset location:")
print(OUT)

print(f"\ndata.yaml:")
print(yaml_path)

print("\nClass:")
