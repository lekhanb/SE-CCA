from pathlib import Path

import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns

LABELS_CSV = Path("reports/cleaned_dataset_labels.csv")
REPORT_DIR = Path("reports")

REPORT_DIR.mkdir(exist_ok=True)


def main():
    print("Loading labeled dataset...")

    df = pd.read_csv(LABELS_CSV)

    print("\n========== DATASET SUMMARY ==========")
    print(f"Total labeled images: {len(df)}")
    print(f"Unique image paths: {df['image_path'].nunique()}")
    print(f"Missing labels: {df['diagnosis'].isna().sum()}")

    print("\nImages by source dataset:")
    print(df["source_dataset"].value_counts())

    print("\nDiagnosis distribution:")
    counts = df["diagnosis"].value_counts().sort_values(
        ascending=False
    )
    print(counts)

    # Save diagnosis distribution.
    counts.to_csv(REPORT_DIR / "class_distribution.csv")

    # Visualize diagnosis distribution.
    plt.figure(figsize=(10, 6))

    sns.barplot(
        x=counts.index,
        y=counts.values
    )

    plt.title("Skin Lesion Dataset: Class Distribution")
    plt.xlabel("Diagnosis")
    plt.ylabel("Number of Images")
    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "class_distribution.png",
        dpi=200
    )

    plt.close()

    # Check image readability.
    print("\nChecking image readability...")

    corrupted = []

    for image_path in df["image_path"]:
        try:
            with Image.open(image_path) as image:
                image.verify()

            with Image.open(image_path) as image:
                image.load()

        except Exception as error:
            corrupted.append({
                "image_path": image_path,
                "error": str(error)
            })

    pd.DataFrame(
        corrupted,
        columns=["image_path", "error"]
    ).to_csv(
        REPORT_DIR / "corrupted_images.csv",
        index=False
    )

    print(f"Unreadable images: {len(corrupted)}")
    print(
        f"Class distribution chart: "
        f"{(REPORT_DIR / 'class_distribution.png').resolve()}"
    )
    print(
        f"Corrupted image report: "
        f"{(REPORT_DIR / 'corrupted_images.csv').resolve()}"
    )


if __name__ == "__main__":
    main()