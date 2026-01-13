# hf_levels.py
from __future__ import annotations

import hashlib
import os
import pickle
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from datasets import load_dataset, load_from_disk

try:
    from datasets import DownloadConfig
except Exception:
    DownloadConfig = None  # type: ignore

HF_DATASET_NAME = "yusp48/geometry-dash-levels"

# Drop these columns during index scan to avoid memory blowups.
BIG_TEXT_COL_CANDIDATES = [
    "level_string",
    "level_string_base64",
    "level_string_encoded",
    "level_data",
    "level",
]

def map_hf_difficulty_to_env(diff_num: int, demon: bool, auto: bool) -> Optional[str]:
    if auto:
        return None
    if demon:
        return "extreme"
    if diff_num <= 20:
        return "easy"
    if diff_num <= 30:
        return "medium"
    if diff_num <= 40:
        return "hard"
    return "extreme"

def _stable_u64(value: str) -> int:
    h = hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, byteorder="little", signed=False)

def _split_is_train(level_id: int, seed: int, train_frac: float) -> bool:
    x = _stable_u64(f"{seed}:{level_id}") % 10_000
    return x < int(train_frac * 10_000)

def _download_config(local_files_only: bool):
    if DownloadConfig is None:
        return None
    try:
        return DownloadConfig(local_files_only=local_files_only)
    except Exception:
        return None

def _force_offline(local_files_only: bool) -> None:
    if not local_files_only:
        return
    # Force overwrite; do not use setdefault.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

def _load_base_dataset(
    *,
    hf_name: str,
    dataset_path: Optional[str],
    cache_dir: Optional[str],
    local_files_only: bool,
) -> Any:
    # Use load_from_disk on the exported save_to_disk directory.
    if dataset_path:
        return load_from_disk(dataset_path)

    # Compatibility: load_dataset still works if needed.
    return load_dataset(
        hf_name,
        split="train",
        streaming=False,
        cache_dir=cache_dir,
        download_config=_download_config(local_files_only),
        download_mode="reuse_dataset_if_exists",
    )

def load_hf_indexed_splits(
    *,
    hf_name: str = HF_DATASET_NAME,
    dataset_path: Optional[str] = None,     # Pass gd_dataset path.
    cache_dir: Optional[str] = None,        # Index cache directory.
    local_files_only: bool = True,

    train_frac: float = 0.9,
    seed: int = 42,
    min_stars: int = 1,
    demon_only: bool = False,
    exclude_auto: bool = True,

    buckets: Optional[List[str]] = None,    # e.g. ["extreme"]
    only_split: Optional[str] = None,       # "train" / "val" / None

    max_per_bucket_train: int = 20000,
    max_per_bucket_val: int = 5000,
    max_probe: int = 1_000_000,             # Random probe limit.
    max_scan_rows: int = 5_000_000,         # Sequential scan fallback limit.

    use_cache: bool = True,
    idx_cache_path: Optional[str] = None,
) -> Tuple[Any, Any, Dict[str, List[int]], Dict[str, List[int]]]:
    if only_split not in (None, "train", "val"):
        raise ValueError("only_split must be None/'train'/'val'")

    if buckets is not None:
        buckets = [b for b in buckets if b in ("easy", "medium", "hard", "extreme")]
        if not buckets:
            buckets = None

    _force_offline(local_files_only)

    # idx cache file
    if idx_cache_path is None:
        root = Path(cache_dir) if cache_dir else Path(".")
        root = root / ".hf_idx_cache"
        root.mkdir(parents=True, exist_ok=True)
        buckets_key = "all" if buckets is None else "-".join(sorted(buckets))
        only_key = "both" if only_split is None else only_split
        ds_key = "fromdisk" if dataset_path else "fromhub"
        idx_cache_path = str(
            root / f"idx_{hf_name.replace('/','__')}_{ds_key}_seed{seed}_frac{train_frac}_stars{min_stars}"
                   f"_demon{int(demon_only)}_auto{int(exclude_auto)}_{buckets_key}_{only_key}.pkl"
        )

    if use_cache and Path(idx_cache_path).exists():
        with open(idx_cache_path, "rb") as f:
            cached = pickle.load(f)
        ds = _load_base_dataset(
            hf_name=hf_name,
            dataset_path=dataset_path,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        return ds, ds, cached["train_idx_by_diff"], cached["val_idx_by_diff"]

    ds = _load_base_dataset(
        hf_name=hf_name,
        dataset_path=dataset_path,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )

    # Drop large columns during index scan.
    big_cols = [c for c in BIG_TEXT_COL_CANDIDATES if c in getattr(ds, "column_names", [])]
    ds_scan = ds.remove_columns(big_cols) if big_cols else ds

    train_idx_by_diff: Dict[str, List[int]] = {"easy": [], "medium": [], "hard": [], "extreme": []}
    val_idx_by_diff: Dict[str, List[int]] = {"easy": [], "medium": [], "hard": [], "extreme": []}
    train_seen = {k: set() for k in train_idx_by_diff}
    val_seen = {k: set() for k in val_idx_by_diff}

    want_train = (only_split in (None, "train"))
    want_val = (only_split in (None, "val"))

    def caps_ok() -> bool:
        def ok(d: Dict[str, List[int]], cap: int) -> bool:
            if buckets is None:
                return all(len(v) >= cap for v in d.values())
            return all(len(d[b]) >= cap for b in buckets)
        if want_train and not ok(train_idx_by_diff, max_per_bucket_train):
            return False
        if want_val and not ok(val_idx_by_diff, max_per_bucket_val):
            return False
        return True

    # ---- 1) Random probe to avoid full scans.
    N = len(ds_scan)
    rng = random.Random(seed ^ 0xC0FFEE)

    probes = 0
    while probes < max_probe and not caps_ok():
        probes += 1
        idx = rng.randrange(N)
        row = ds_scan[idx]

        auto = bool(row.get("auto", False))
        demon = bool(row.get("demon", False))
        if exclude_auto and auto:
            continue
        if demon_only and not demon:
            continue

        stars = row.get("stars", 0)
        try:
            stars = int(stars) if stars is not None else 0
        except Exception:
            stars = 0
        if stars < min_stars:
            continue

        diff_num = row.get("difficulty_numerator", row.get("difficulty", 0))
        try:
            diff_num = int(diff_num) if diff_num is not None else 0
        except Exception:
            diff_num = 0

        bucket = map_hf_difficulty_to_env(diff_num, demon, auto)
        if bucket is None:
            continue
        if buckets is not None and bucket not in buckets:
            continue

        level_id = row.get("id", row.get("level_id", idx))
        try:
            level_id = int(level_id)
        except Exception:
            level_id = idx

        is_train = _split_is_train(level_id, seed, train_frac)
        if is_train and want_train:
            if len(train_idx_by_diff[bucket]) < max_per_bucket_train and idx not in train_seen[bucket]:
                train_seen[bucket].add(idx)
                train_idx_by_diff[bucket].append(idx)
        elif (not is_train) and want_val:
            if len(val_idx_by_diff[bucket]) < max_per_bucket_val and idx not in val_seen[bucket]:
                val_seen[bucket].add(idx)
                val_idx_by_diff[bucket].append(idx)

    # ---- 2) If still short, scan a bit more sequentially.
    if not caps_ok():
        scan = 0
        for idx, row in enumerate(ds_scan):
            scan += 1
            if scan > max_scan_rows:
                break
            if caps_ok():
                break

            auto = bool(row.get("auto", False))
            demon = bool(row.get("demon", False))
            if exclude_auto and auto:
                continue
            if demon_only and not demon:
                continue

            stars = row.get("stars", 0)
            try:
                stars = int(stars) if stars is not None else 0
            except Exception:
                stars = 0
            if stars < min_stars:
                continue

            diff_num = row.get("difficulty_numerator", row.get("difficulty", 0))
            try:
                diff_num = int(diff_num) if diff_num is not None else 0
            except Exception:
                diff_num = 0

            bucket = map_hf_difficulty_to_env(diff_num, demon, auto)
            if bucket is None:
                continue
            if buckets is not None and bucket not in buckets:
                continue

            level_id = row.get("id", row.get("level_id", idx))
            try:
                level_id = int(level_id)
            except Exception:
                level_id = idx

            is_train = _split_is_train(level_id, seed, train_frac)
            if is_train and want_train:
                if len(train_idx_by_diff[bucket]) < max_per_bucket_train and idx not in train_seen[bucket]:
                    train_seen[bucket].add(idx)
                    train_idx_by_diff[bucket].append(idx)
            elif (not is_train) and want_val:
                if len(val_idx_by_diff[bucket]) < max_per_bucket_val and idx not in val_seen[bucket]:
                    val_seen[bucket].add(idx)
                    val_idx_by_diff[bucket].append(idx)

    if use_cache:
        with open(idx_cache_path, "wb") as f:
            pickle.dump(
                {"train_idx_by_diff": train_idx_by_diff, "val_idx_by_diff": val_idx_by_diff},
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )

    return ds, ds, train_idx_by_diff, val_idx_by_diff
