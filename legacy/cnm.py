# prepare_local_dataset.py
import os
from datasets import load_dataset

CACHE_DIR = r"D:\datasets\gd"
OUT_DIR   = r"D:\datasets\gd\gd_dataset"


ds = load_dataset(
    "yusp48/geometry-dash-levels",
    split="train",
    cache_dir=CACHE_DIR,
    download_mode="reuse_dataset_if_exists",
)

ds.save_to_disk(OUT_DIR)
print("Saved to:", OUT_DIR)
