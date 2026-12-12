from pathlib import Path

DATASET_ROOT = Path("dataset")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def inspect_dataset(root):
    if not root.exists():
        print(f"Dataset folder not found: {root.resolve()}")
        return

    total_images = 0

    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue

        print(f"\n{'=' * 40}")
        print(f"DATASET: {folder.name}")
        print("=" * 40)

        image_count = sum(
            1 for path in folder.rglob("*")
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        )

        csv_files = list(folder.rglob("*.csv"))

        print(f"Images found: {image_count}")
        print(f"CSV files found: {len(csv_files)}")

        total_images += image_count

        for csv_file in csv_files:
            print(f"  CSV: {csv_file.relative_to(root)}")

    print(f"\nTOTAL IMAGES: {total_images}")
    print("Inspection complete!")


if __name__ == "__main__":
    inspect_dataset(DATASET_ROOT)