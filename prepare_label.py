from pathlib import Path
import pandas as pd

DATASET_ROOT = Path("dataset")
CLEANED_ROOT = Path("cleaned_dataset")
REPORT_ROOT = Path("reports")

HAM_ROOT = DATASET_ROOT / "HAM10000 dataset"
ISIC_ROOT = DATASET_ROOT / "isic dataset"

HAM_CSV = HAM_ROOT / "HAM10000_metadata.csv"
ISIC_CSV = ISIC_ROOT / "ISIC_2019_Training_GroundTruth.csv"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

REPORT_ROOT.mkdir(exist_ok=True)


def load_ham_labels():
    print("Loading HAM10000 labels...")

    df = pd.read_csv(HAM_CSV)

    required = {"image_id", "dx"}

    if not required.issubset(df.columns):
        raise ValueError(f"Unexpected HAM10000 columns: {df.columns.tolist()}")

    df = df[["image_id", "dx"]].copy()

    df["image_id"] = df["image_id"].astype(str).str.strip()
    df["diagnosis"] = df["dx"].astype(str).str.strip().str.upper()

    # Standardize HAM10000 label names.
    df["diagnosis"] = df["diagnosis"].replace({
        "MEL": "MEL",
        "NV": "NV",
        "BCC": "BCC",
        "AKIEC": "AK",
        "BKL": "BKL",
        "DF": "DF",
        "VASC": "VASC"
    })

    df["source_dataset"] = "HAM10000"

    return df[["image_id", "diagnosis", "source_dataset"]]


def load_isic_labels():
    print("Loading ISIC 2019 labels...")

    df = pd.read_csv(ISIC_CSV)

    classes = [
        "MEL", "NV", "BCC", "AK",
        "BKL", "DF", "VASC", "SCC", "UNK"
    ]

    if "image" not in df.columns:
        raise ValueError("ISIC ground-truth CSV has no 'image' column.")

    missing = set(classes) - set(df.columns)

    if missing:
        raise ValueError(f"Missing ISIC diagnosis columns: {missing}")

    df["image_id"] = df["image"].astype(str).str.strip()

    values = df[classes].apply(pd.to_numeric, errors="coerce")

    # A valid diagnosis must have exactly one positive class.
    valid = (
        values.notna().all(axis=1)
        & values.isin([0, 1]).all(axis=1)
        & values.eq(1).sum(axis=1).eq(1)
    )

    df["diagnosis"] = values.idxmax(axis=1)
    df.loc[~valid, "diagnosis"] = pd.NA

    # Exclude unknown diagnoses for this classification dataset.
    df.loc[df["diagnosis"] == "UNK", "diagnosis"] = pd.NA

    df["source_dataset"] = "ISIC2019"

    return df[["image_id", "diagnosis", "source_dataset"]]


def main():
    ham_labels = load_ham_labels()
    isic_labels = load_isic_labels()

    labels = pd.concat(
        [ham_labels, isic_labels],
        ignore_index=True
    )

    # Do not silently choose a label if a source contains conflicting
    # records for the same image ID.
    duplicate_ids = labels.duplicated(
        subset=["source_dataset", "image_id"],
        keep=False
    )

    conflicts = labels[duplicate_ids].copy()

    if not conflicts.empty:
        conflicts.to_csv(
            REPORT_ROOT / "duplicate_label_records.csv",
            index=False
        )

        print(
            f"WARNING: {len(conflicts)} records have repeated "
            "source-specific image IDs."
        )

        labels = labels.loc[~duplicate_ids].copy()

    labels = labels.dropna(subset=["diagnosis"])

    # Separate lookup tables prevent cross-dataset ID collisions.
    lookup = {
        source: group.set_index("image_id")["diagnosis"].to_dict()
        for source, group in labels.groupby("source_dataset")
    }

    print("\nScanning cleaned images...")

    rows = []
    unmatched = []

    for path in CLEANED_ROOT.rglob("*"):
        if not path.is_file():
            continue

        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        relative = path.relative_to(CLEANED_ROOT)

        # The cleaning script preserves the original dataset folder.
        folder_name = relative.parts[0].lower()

        if "ham10000" in folder_name:
            source = "HAM10000"
        elif "isic" in folder_name:
            source = "ISIC2019"
        else:
            unmatched.append({
                "image_path": str(path),
                "reason": "Unknown source folder"
            })
            continue

        image_id = path.stem
        diagnosis = lookup[source].get(image_id)

        if diagnosis is None:
            unmatched.append({
                "image_path": str(path),
                "reason": "Missing or invalid diagnosis label"
            })
            continue

        rows.append({
            "image_id": image_id,
            "image_path": str(path.resolve()),
            "diagnosis": diagnosis,
            "source_dataset": source
        })

    result = pd.DataFrame(
        rows,
        columns=[
            "image_id",
            "image_path",
            "diagnosis",
            "source_dataset"
        ]
    )

    output_csv = REPORT_ROOT / "cleaned_dataset_labels.csv"
    unmatched_csv = REPORT_ROOT / "unmatched_images.csv"

    result.to_csv(output_csv, index=False)

    pd.DataFrame(
        unmatched,
        columns=["image_path", "reason"]
    ).to_csv(unmatched_csv, index=False)

    print("\n========== LABEL MATCHING RESULTS ==========")
    print(f"Cleaned images scanned: {len(rows) + len(unmatched)}")
    print(f"Images matched with labels: {len(result)}")
    print(f"Images without valid labels: {len(unmatched)}")

    print("\nImages by source:")
    if not result.empty:
        print(result["source_dataset"].value_counts())

        print("\nDiagnosis distribution:")
        print(result["diagnosis"].value_counts().sort_index())

    print(f"\nLabel CSV: {output_csv.resolve()}")
    print(f"Unmatched report: {unmatched_csv.resolve()}")
    print("\nOriginal datasets and cleaned images were not modified.")


if __name__ == "__main__":
    main()