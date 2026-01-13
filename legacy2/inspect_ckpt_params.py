# inspect_ckpt_params.py
import argparse
import os
import hashlib
from typing import Any, Dict, Tuple, Optional

import torch


def sha256_file(path: str, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_checkpoint(path: str) -> Any:
    # map to CPU for safety
    return torch.load(path, map_location="cpu")


def extract_state_dict(obj: Any) -> Tuple[Dict[str, torch.Tensor], str]:
    """
    Returns (state_dict, how_extracted)
    Supports:
      - obj is a raw state_dict
      - obj has 'state_dict'
      - obj has 'model'/'model_state_dict'
    """
    if isinstance(obj, dict):
        # common patterns
        if "state_dict" in obj and isinstance(obj["state_dict"], dict):
            sd = obj["state_dict"]
            return sd, "ckpt['state_dict']"
        if "model_state_dict" in obj and isinstance(obj["model_state_dict"], dict):
            sd = obj["model_state_dict"]
            return sd, "ckpt['model_state_dict']"
        if "model" in obj and isinstance(obj["model"], dict):
            # sometimes model is itself a state dict
            sd = obj["model"]
            return sd, "ckpt['model']"
        # might itself be a state dict
        # heuristic: dict of tensors
        if all(isinstance(v, torch.Tensor) for v in obj.values()) and len(obj) > 0:
            return obj, "ckpt (raw state_dict)"
    raise ValueError(f"Could not locate a model state_dict inside checkpoint: {type(obj)}")


@torch.no_grad()
def summarize_state_dict(sd: Dict[str, torch.Tensor]) -> Dict[str, float]:
    n_params = 0
    n_tensors = 0
    total_elems = 0

    # global stats
    sum_abs = 0.0
    sum_sq = 0.0
    max_abs = 0.0

    dtypes = {}
    devices = {}

    for k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        n_tensors += 1
        devices[str(v.device)] = devices.get(str(v.device), 0) + 1
        dtypes[str(v.dtype)] = dtypes.get(str(v.dtype), 0) + 1

        numel = v.numel()
        total_elems += numel
        # consider all tensors as params
        n_params += numel

        vv = v.float().view(-1)
        abs_v = vv.abs()
        sum_abs += abs_v.sum().item()
        sum_sq += (vv * vv).sum().item()
        max_abs = max(max_abs, abs_v.max().item() if numel > 0 else 0.0)

    mean_abs = sum_abs / max(total_elems, 1)
    rms = (sum_sq / max(total_elems, 1)) ** 0.5

    return {
        "n_tensors": float(n_tensors),
        "total_elems": float(total_elems),
        "mean_abs": float(mean_abs),
        "rms": float(rms),
        "max_abs": float(max_abs),
    }


@torch.no_grad()
def compare_state_dicts(a: Dict[str, torch.Tensor], b: Dict[str, torch.Tensor]) -> Dict[str, float]:
    keys_a = set(a.keys())
    keys_b = set(b.keys())
    common = sorted(list(keys_a & keys_b))
    only_a = sorted(list(keys_a - keys_b))
    only_b = sorted(list(keys_b - keys_a))

    # diff stats on common keys
    sum_abs_diff = 0.0
    sum_sq_diff = 0.0
    total = 0
    max_abs_diff = 0.0
    max_key = None

    for k in common:
        va = a[k]
        vb = b[k]
        if not (isinstance(va, torch.Tensor) and isinstance(vb, torch.Tensor)):
            continue
        if va.shape != vb.shape:
            continue
        da = va.float().view(-1)
        db = vb.float().view(-1)
        d = (da - db).abs()
        if d.numel() == 0:
            continue
        s = d.sum().item()
        sq = (d * d).sum().item()
        m = d.max().item()
        sum_abs_diff += s
        sum_sq_diff += sq
        total += d.numel()
        if m > max_abs_diff:
            max_abs_diff = m
            max_key = k

    mean_abs_diff = sum_abs_diff / max(total, 1)
    rms_diff = (sum_sq_diff / max(total, 1)) ** 0.5

    return {
        "n_common_keys": float(len(common)),
        "n_only_a_keys": float(len(only_a)),
        "n_only_b_keys": float(len(only_b)),
        "mean_abs_diff": float(mean_abs_diff),
        "rms_diff": float(rms_diff),
        "max_abs_diff": float(max_abs_diff),
        "max_abs_diff_key": -1.0 if max_key is None else 0.0,  # placeholder; key printed separately
        "max_key_str": max_key or "",
    }


def try_get_metrics(obj: Any) -> Dict[str, Any]:
    # If your ckpt saved extra metrics, print them
    metrics = {}
    if isinstance(obj, dict):
        for k in ["epoch", "step", "global_step", "train_loss", "train_acc", "val_loss", "val_acc", "best_val_loss"]:
            if k in obj:
                metrics[k] = obj[k]
        # sometimes nested
        if "metrics" in obj and isinstance(obj["metrics"], dict):
            for kk, vv in obj["metrics"].items():
                if kk not in metrics:
                    metrics[kk] = vv
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--best", required=True, help="path to best checkpoint (lowest val loss)")
    ap.add_argument("--last", required=True, help="path to last checkpoint (final epoch)")
    args = ap.parse_args()

    for name, path in [("BEST", args.best), ("LAST", args.last)]:
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        print(f"\n==== {name}: {path} ====")
        print(f"size_MB: {os.path.getsize(path)/1024/1024:.2f}")
        print(f"sha256: {sha256_file(path)[:16]}...")

        ckpt = load_checkpoint(path)
        metrics = try_get_metrics(ckpt)
        if metrics:
            print("saved_metrics:", metrics)

        sd, how = extract_state_dict(ckpt)
        print("state_dict_extracted_via:", how)
        summ = summarize_state_dict(sd)
        print(f"tensors={int(summ['n_tensors'])} elems={int(summ['total_elems'])}")
        print(f"mean_abs={summ['mean_abs']:.6f} rms={summ['rms']:.6f} max_abs={summ['max_abs']:.6f}")

    # compare
    ckpt_best = load_checkpoint(args.best)
    ckpt_last = load_checkpoint(args.last)
    sd_best, _ = extract_state_dict(ckpt_best)
    sd_last, _ = extract_state_dict(ckpt_last)

    print("\n==== DIFF (BEST vs LAST) ====")
    diff = compare_state_dicts(sd_best, sd_last)
    print(f"common_keys={int(diff['n_common_keys'])} only_best={int(diff['n_only_a_keys'])} only_last={int(diff['n_only_b_keys'])}")
    print(f"mean_abs_diff={diff['mean_abs_diff']:.8f} rms_diff={diff['rms_diff']:.8f} max_abs_diff={diff['max_abs_diff']:.8f}")
    if diff["max_key_str"]:
        print("max_abs_diff_key:", diff["max_key_str"])
    else:
        print("max_abs_diff_key: (none)")

    print("\n(If mean_abs_diff is extremely small ~1e-8, best and last are basically identical.)")


if __name__ == "__main__":
    main()
