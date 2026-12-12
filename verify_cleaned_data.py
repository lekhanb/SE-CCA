from pathlib import Path
from collections import Counter
from PIL import Image

DATASET_ROOT = Path("cleaned_dataset")

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


def verify_dataset():
    if not DATASET_ROOT.exists():
        print("Cleaned dataset folder not found!")
        print("Run clean_dataset.py first.")
        return

    total_images = 0
    corrupted_images = []
    dataset_counts = Counter()
    unique_hashes = set()

    import hashlib

    print("Verifying cleaned dataset...\n")

    for image_path in DATASET_ROOT.rglob("*"):
        if not image_path.is_file():
            continue

        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        total_images += 1

        # Identify which dataset contains the image.
        relative_path = image_path.relative_to(DATASET_ROOT)
        dataset_name = relative_path.parts[0]
        dataset_counts[dataset_name] += 1

        try:
            with Image.open(image_path) as image:
                image.verify()

            # Confirm that the image can be decoded.
            with Image.open(image_path) as image:
                image.load()

            # Check for remaining exact duplicate files.
            digest = hashlib.sha256(image_path.read_bytes()).hexdigest()

            if digest in unique_hashes:
                print(f"Duplicate found: {image_path}")

            unique_hashes.add(digest)

        except Exception as error:
            corrupted_images.append((image_path, str(error)))

    print("\n========== VERIFICATION RESULTS ==========")
    print(f"Total images: {total_images}")

    print("\nImages by dataset:")

    for name, count in dataset_counts.items():
        print(f"{name}: {count}")

    print(f"\nUnique file contents: {len(unique_hashes)}")
    print(f"Corrupted or unreadable images: {len(corrupted_images)}")

    if corrupted_images:
        for path, error in corrupted_images[:20]:
            print(f"\nUnreadable: {path}")
            print(f"Reason: {error}")

    print("\nVerification complete!")


if __name__ == "__main__":
    verify_dataset()