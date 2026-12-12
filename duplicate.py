from pathlib import Path
from collections import defaultdict
import hashlib
import csv

DATASET_ROOT = Path("dataset")
REPORT_DIR = Path("reports")

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


def calculate_hash(file_path):
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def find_duplicates():
    REPORT_DIR.mkdir(exist_ok=True)

    hashes = defaultdict(list)

    for dataset_folder in sorted(DATASET_ROOT.iterdir()):
        if not dataset_folder.is_dir():
            continue

        for image_path in dataset_folder.rglob("*"):
            if not image_path.is_file():
                continue

            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            try:
                image_hash = calculate_hash(image_path)

                hashes[image_hash].append({
                    "path": image_path,
                    "dataset": dataset_folder.name
                })

            except OSError as error:
                print(f"Could not read {image_path}: {error}")

    duplicate_groups = {
        image_hash: entries
        for image_hash, entries in hashes.items()
        if len(entries) > 1
    }

    within_dataset_groups = 0
    cross_dataset_groups = 0

    report_path = REPORT_DIR / "duplicate_analysis.csv"

    with open(report_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow([
            "SHA256",
            "Dataset",
            "Image_Path",
            "Group_Size",
            "Duplicate_Type"
        ])

        for image_hash, entries in duplicate_groups.items():

            datasets = {entry["dataset"] for entry in entries}

            if len(datasets) > 1:
                duplicate_type = "Cross-dataset"
                cross_dataset_groups += 1
            else:
                duplicate_type = "Within-dataset"
                within_dataset_groups += 1

            for entry in entries:
                writer.writerow([
                    image_hash,
                    entry["dataset"],
                    str(entry["path"]),
                    len(entries),
                    duplicate_type
                ])

    print("\n========== DUPLICATE ANALYSIS ==========")
    print(f"Unique image contents: {len(hashes)}")
    print(f"Duplicate groups: {len(duplicate_groups)}")
    print(f"Within-dataset duplicate groups: {within_dataset_groups}")
    print(f"Cross-dataset duplicate groups: {cross_dataset_groups}")

    print(f"\nReport saved to: {report_path.resolve()}")
    print("No images were deleted or modified.")


if __name__ == "__main__":
    find_duplicates()