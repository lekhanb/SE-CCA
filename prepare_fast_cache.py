import os
import pandas as pd
from PIL import Image, ImageOps
from concurrent.futures import ThreadPoolExecutor

CACHE_DIR = r"C:\skin_cache_384"
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs("reports", exist_ok=True)

def process_row(row):
    src_path = row["image_path"]
    filename = os.path.basename(src_path)
    dst_path = os.path.join(CACHE_DIR, filename)
    if not os.path.exists(dst_path):
        with Image.open(src_path) as img:
            img = ImageOps.fit(img.convert("RGB"), (384, 384), method=Image.Resampling.BILINEAR)
            img.save(dst_path, quality=95)
    return dst_path

for split in ["train_labels.csv", "val_labels.csv", "test_labels.csv"]:
    csv_path = os.path.join("reports", split)
    if not os.path.exists(csv_path):
        continue
    df = pd.read_csv(csv_path)
    print(f"Caching {len(df)} images from {split} to {CACHE_DIR}...")
    with ThreadPoolExecutor(max_workers=8) as ex:
        df["image_path"] = list(ex.map(process_row, [row for _, row in df.iterrows()]))
    df.to_csv(os.path.join(CACHE_DIR, split), index=False)

print("Done! Fast local cache ready at C:\\skin_cache_384")