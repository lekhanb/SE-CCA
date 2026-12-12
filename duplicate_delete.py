from pathlib import Path
from collections import defaultdict
import hashlib
import csv
import shutil

# Input and output folders
DATASET_ROOT = Path("dataset")
OUTPUT_ROOT = Path("cleaned_dataset")
REPORT_ROOT = Path("reports")

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


def calculate_hash(file_path):
    """Calculate SHA-256 hash of a file."""
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def clean_dataset():
    if not DATASET_ROOT.exists():
        print("Dataset folder not found!")
        return

    # Prevent accidentally mixing old output with new results.
    if OUTPUT_ROOT.exists() and any(OUTPUT_ROOT.iterdir()):
        print(f"Output folder already contains files: {OUTPUT_ROOT}")
        print("Rename or move the existing output folder before running again.")
        return

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)

    # Group image paths by their exact file content.
    hashes = defaultdict(list)

    print("Scanning datasets and calculating hashes...\n")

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
                hashes[image_hash].append(image_path)

            except OSError as error:
                print(f"Could not read {image_path}: {error}")

    unique_images = 0
    duplicate_copies = 0
    report_path = REPORT_ROOT / "cleaning_report.csv"

    with open(report_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow([
            "SHA256",
            "Kept_Image",
            "Skipped_Duplicate_Copies",
            "Status"
        ])

        for image_hash, paths in hashes.items():

            # Prefer HAM10000 copies, then sort deterministically.
            paths = sorted(
                paths,
                key=lambda p: (
                    "ham10000" not in str(p).lower(),
                    str(p).lower()
                )
            )

            kept_image = paths[0]

            # Preserve the original dataset folder structure.
            relative_path = kept_image.relative_to(DATASET_ROOT)
            destination = OUTPUT_ROOT / relative_path

            destination.parent.mkdir(parents=True, exist_ok=True)

            # Copy rather than move: originals remain untouched.
            shutil.copy2(kept_image, destination)

            unique_images += 1
            skipped = paths[1:]

            if skipped:
                duplicate_copies += len(skipped)

            writer.writerow([
                image_hash,
                str(kept_image),
                " | ".join(str(p) for p in skipped),
                "Copied" if not skipped else "Copied; duplicate copies skipped"
            ])

    print("\n========== CLEANING COMPLETE ==========")
    print(f"Original image files scanned: {sum(len(v) for v in hashes.values())}")
    print(f"Unique images copied: {unique_images}")
    print(f"Duplicate copies skipped: {duplicate_copies}")
    print(f"Cleaned dataset: {OUTPUT_ROOT.resolve()}")
    print(f"Cleaning report: {report_path.resolve()}")
    print("Original datasets were not modified.")


if __name__ == "__main__":
    clean_dataset()