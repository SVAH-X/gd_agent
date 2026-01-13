import os
from glob import glob
import numpy as np

BIG_KEYS = {"frames", "actions", "ts"}

def safe_scalar(x, default=0):
    if x is None:
        return default
    try:
        if hasattr(x, "item"):
            return int(x.item())
        return int(x)
    except Exception:
        arr = np.asarray(x).reshape(-1)
        return int(arr[0]) if arr.size else default

def convert_one(npz_path: str, out_root: str, overwrite: bool = False):
    base = os.path.splitext(os.path.basename(npz_path))[0]  # ep_000141
    out_dir = os.path.join(out_root, base)
    os.makedirs(out_dir, exist_ok=True)

    frames_path = os.path.join(out_dir, "frames.npy")
    actions_path = os.path.join(out_dir, "actions.npy")
    ts_path = os.path.join(out_dir, "ts.npy")
    meta_path = os.path.join(out_dir, "meta.npz")

    if (not overwrite) and os.path.exists(meta_path) and os.path.exists(frames_path) and os.path.exists(actions_path):
        print(f"[skip] {base} already converted")
        return

    data = np.load(npz_path, allow_pickle=False)

    frames = data["frames"]     # (T,H,W,3) uint8
    actions = data["actions"]   # (T,) uint8
    ts = data["ts"]             # (T,) float32

    # Save big arrays as .npy (fast to load via memmap)
    np.save(frames_path, frames)    # uncompressed
    np.save(actions_path, actions)
    np.save(ts_path, ts)

    # Save meta: everything except big arrays
    meta_dict = {}
    for k in data.files:
        if k in BIG_KEYS:
            continue
        v = data[k]
        # store scalars or small arrays as-is
        meta_dict[k] = v

    # Ensure success exists
    if "success" not in meta_dict:
        meta_dict["success"] = np.array(0, dtype=np.int32)

    np.savez(meta_path, **meta_dict)

    print(f"[ok] {base} -> {out_dir}")

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_dir", type=str, required=True, help="folder containing ep_*.npz")
    parser.add_argument("--out_dir", type=str, required=True, help="output root, will create ep_xxxxx/ subfolders")
    parser.add_argument("--overwrite", action="store_true", default=False)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    paths = sorted(glob(os.path.join(args.in_dir, "ep_*.npz")))
    if not paths:
        raise SystemExit(f"No ep_*.npz found in {args.in_dir}")

    for p in paths:
        convert_one(p, args.out_dir, overwrite=args.overwrite)

if __name__ == "__main__":
    main()
