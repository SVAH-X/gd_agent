#!/usr/bin/env python3
"""
add_death_idx.py (v2)

Adds death_idx (and death window bounds) to existing ep_*.npz WITHOUT re-recording.
Optionally trims SUCCESS episodes using a manual CSV mapping that can also remove a bad prefix
(e.g., leftover frames from previous attempt).

Failure episodes (success==0):
  attempt_rise_idx_est ≈ T - attempt_lag
  death_idx           ≈ attempt_rise_idx_est - gap
  death window        = [max(0, death_idx - death_window), death_idx]

Success episodes (success==1) with --cuts_csv:
  Supports two CSV formats:
    (A) old: ep_id,cut_idx[,total_frames_observed]
    (B) new: ep_id,start_idx,cut_idx[,total_frames_observed]
  We will:
    1) trim prefix to start_idx (default 0 if not provided)
    2) trim tail to cut_idx - cuts_margin (inclusive) on the *original* indexing
       (i.e., cut_idx refers to the original episode before prefix trim)
  After trimming, success episodes get death_idx=-1.

Usage:
  python add_death_idx.py --in_dir gd_human_demos --out_dir gd_human_demos_ready --attempt_lag 15 --gap 184 --death_window 400

With success trimming (new CSV format):
  python add_death_idx.py --in_dir gd_human_demos --out_dir gd_human_demos_ready ^
    --attempt_lag 15 --gap 184 --death_window 400 ^
    --cuts_csv success_cuts.csv --cuts_margin 0

Notes:
- Preserves all existing keys in the npz, but overwrites/sets the keys it manages.
- Writes into a NEW folder; originals are untouched.
"""
import os
import argparse
from glob import glob
import numpy as np
import re

try:
    import pandas as pd
    HAS_PANDAS = True
except Exception:
    HAS_PANDAS = False

def ep_id_from_filename(fname: str):
    m = re.search(r'ep_(\d+)\.npz$', os.path.basename(fname))
    return int(m.group(1)) if m else None

def load_payload(path: str) -> dict:
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}

def save_payload(path: str, payload: dict):
    np.savez_compressed(path, **payload)

def as_int_scalar(arr, default=0) -> int:
    if arr is None:
        return int(default)
    return int(np.asarray(arr).reshape(-1)[0])

def compute_failure_indices(T: int, attempt_lag: int, gap: int, death_window: int):
    attempt_rise = T - attempt_lag
    attempt_rise = max(0, min(T - 1, attempt_rise))

    death_idx = attempt_rise - gap
    death_idx = max(0, min(T - 1, death_idx))

    w_end = death_idx
    w_start = max(0, w_end - death_window)
    return death_idx, attempt_rise, w_start, w_end

def trim_success_prefix_and_tail(payload: dict, start_idx: int, cut_idx: int, margin: int):
    """
    start_idx and cut_idx are in ORIGINAL indexing (before any trimming).
    We keep frames/actions/ts from [start_idx, cut_idx - margin] inclusive.
    """
    frames = payload.get("frames")
    actions = payload.get("actions")
    ts = payload.get("ts")
    if frames is None or actions is None or ts is None:
        return payload

    T0 = frames.shape[0]
    start = max(0, min(T0 - 1, int(start_idx)))
    cut = int(cut_idx) - max(0, int(margin))
    cut = max(0, min(T0 - 1, cut))

    # If user makes a mistake (cut < start), clamp to at least keep 1 frame
    if cut < start:
        cut = start

    payload["frames"] = frames[start:cut+1]
    payload["actions"] = actions[start:cut+1]
    payload["ts"] = ts[start:cut+1]

    payload["success_trim_start_idx"] = np.asarray([start], dtype=np.int32)
    payload["success_trim_cut_idx"] = np.asarray([cut], dtype=np.int32)
    payload["success_trim_margin"] = np.asarray([max(0, int(margin))], dtype=np.int32)
    payload["success_trim_T0"] = np.asarray([T0], dtype=np.int32)
    return payload

def load_cuts_csv(path: str):
    """
    Returns: dict ep_id -> dict(start_idx=int, cut_idx=int)
    Accepts:
      old: ep_id,cut_idx
      new: ep_id,start_idx,cut_idx
    """
    if not HAS_PANDAS:
        raise RuntimeError("pandas is required for --cuts_csv. Please `pip install pandas`.")

    df = pd.read_csv(path)

    cols = set(df.columns.str.strip().tolist())
    if "ep_id" not in cols:
        raise ValueError("cuts_csv must contain column: ep_id")

    has_start = "start_idx" in cols
    has_cut = "cut_idx" in cols

    # Back-compat: if user has ep_id + cut_idx only, treat start_idx as 0
    if not has_cut:
        raise ValueError("cuts_csv must contain column: cut_idx (and optionally start_idx)")

    cut_map = {}
    for r in df.itertuples(index=False):
        eid = int(getattr(r, "ep_id"))
        cut = int(getattr(r, "cut_idx"))
        start = int(getattr(r, "start_idx")) if has_start else 0
        cut_map[eid] = {"start_idx": start, "cut_idx": cut}
    return cut_map, has_start

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True)
    ap.add_argument("--out_dir", required=True)

    ap.add_argument("--attempt_lag", type=int, default=8,
                    help="Estimated frames between attempt UI appearance and stop")
    ap.add_argument("--gap", type=int, default=88,
                    help="Estimated frames between death moment and attempt UI appearance")
    ap.add_argument("--death_window", type=int, default=250,
                    help="Death window length in frames")

    ap.add_argument("--cuts_csv", type=str, default=None,
                    help="Optional CSV for trimming success (supports old/new formats)")
    ap.add_argument("--cuts_margin", type=int, default=0,
                    help="Subtract this many frames from cut_idx for safety (tail trim)")

    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    cut_map = {}
    has_start = False
    if args.cuts_csv:
        cut_map, has_start = load_cuts_csv(args.cuts_csv)

    files = sorted(glob(os.path.join(args.in_dir, "ep_*.npz")))
    if not files:
        raise RuntimeError(f"No ep_*.npz found in {args.in_dir}")

    print(f"Found {len(files)} episodes")
    print(f"Failure params: attempt_lag={args.attempt_lag}, gap={args.gap}, death_window={args.death_window}")
    if args.cuts_csv:
        fmt = "new(ep_id,start_idx,cut_idx)" if has_start else "old(ep_id,cut_idx)"
        print(f"Success trimming enabled: {fmt}, cuts_csv={args.cuts_csv}, cuts_margin={args.cuts_margin}")

    trimmed_success = 0
    copied_or_processed = 0

    for p in files:
        payload = load_payload(p)
        eid = ep_id_from_filename(p)
        base = os.path.basename(p)

        success = as_int_scalar(payload.get("success"), default=0)

        # Success: optional prefix+tail trimming using ORIGINAL indexing
        if success == 1 and args.cuts_csv and eid is not None and eid in cut_map:
            info = cut_map[eid]
            payload = trim_success_prefix_and_tail(
                payload,
                start_idx=info["start_idx"],
                cut_idx=info["cut_idx"],
                margin=args.cuts_margin,
            )
            trimmed_success += 1

        frames = payload.get("frames")
        actions = payload.get("actions")
        ts = payload.get("ts")

        if frames is None or actions is None or ts is None:
            out_path = os.path.join(args.out_dir, base)
            save_payload(out_path, payload)
            print(f"{base}: missing frames/actions/ts -> copied")
            continue

        T = int(frames.shape[0])

        if success == 1:
            payload["death_idx"] = np.asarray([-1], dtype=np.int32)
            payload["attempt_rise_idx_est"] = np.asarray([-1], dtype=np.int32)
            payload["death_window"] = np.asarray([int(args.death_window)], dtype=np.int32)
            payload["attempt_lag_used"] = np.asarray([int(args.attempt_lag)], dtype=np.int32)
            payload["gap_used"] = np.asarray([int(args.gap)], dtype=np.int32)
            payload["death_w_start"] = np.asarray([-1], dtype=np.int32)
            payload["death_w_end"] = np.asarray([-1], dtype=np.int32)

            msg = f"{base}: success=1"
            if args.cuts_csv and eid is not None and eid in cut_map:
                st = as_int_scalar(payload.get("success_trim_start_idx"), -1)
                cu = as_int_scalar(payload.get("success_trim_cut_idx"), -1)
                msg += f" (trimmed prefix+tail to [{st},{cu}] => T={T})"
            print(msg)
        else:
            death_idx, attempt_rise, w0, w1 = compute_failure_indices(
                T=T, attempt_lag=args.attempt_lag, gap=args.gap, death_window=args.death_window
            )
            payload["death_idx"] = np.asarray([int(death_idx)], dtype=np.int32)
            payload["attempt_rise_idx_est"] = np.asarray([int(attempt_rise)], dtype=np.int32)
            payload["death_window"] = np.asarray([int(args.death_window)], dtype=np.int32)
            payload["attempt_lag_used"] = np.asarray([int(args.attempt_lag)], dtype=np.int32)
            payload["gap_used"] = np.asarray([int(args.gap)], dtype=np.int32)
            payload["death_w_start"] = np.asarray([int(w0)], dtype=np.int32)
            payload["death_w_end"] = np.asarray([int(w1)], dtype=np.int32)

            print(f"{base}: T={T} attempt_rise≈{attempt_rise} death_idx≈{death_idx} window=[{w0},{w1}]")

        out_path = os.path.join(args.out_dir, base)
        save_payload(out_path, payload)
        copied_or_processed += 1

    print(f"Done. Wrote {copied_or_processed} episodes to {args.out_dir}. Success trimmed: {trimmed_success}")

if __name__ == "__main__":
    main()
