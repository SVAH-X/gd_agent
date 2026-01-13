import numpy as np
import os, sys

path = sys.argv[1] if len(sys.argv) > 1 else "ep_000000.npz"
d = np.load(path)

print("File:", os.path.abspath(path))
print("Keys:", d.files)

frames = d["frames"]
actions = d["actions"]
ts = d["ts"]
success = int(np.array(d["success"]).reshape(-1)[0])

# frame format
if frames.ndim == 3:
    fmt = "GRAY"
elif frames.ndim == 4 and frames.shape[-1] == 3:
    fmt = "BGR"
else:
    fmt = f"UNKNOWN(ndim={frames.ndim})"

print("\nframes:", frames.shape, frames.dtype, "| format:", fmt)
print("actions:", actions.shape, actions.dtype, "sum=", int(actions.sum()), "mean=", float(actions.mean()))
print("ts:", ts.shape, ts.dtype, "t0=", float(ts[0]), "t_end=", float(ts[-1]))
print("success:", success)

# FPS estimate
if len(ts) >= 2:
    dt = np.diff(ts)
    med_dt = float(np.median(dt))
    mean_dt = float(dt.mean())
    fps_med = (1.0 / med_dt) if med_dt > 0 else float("inf")
    fps_mean = (1.0 / mean_dt) if mean_dt > 0 else float("inf")

    # whole-episode fps (more stable)
    dur = float(ts[-1] - ts[0])
    fps_whole = ((len(ts) - 1) / dur) if dur > 0 else float("inf")

    print("\nmedian(dt) =", med_dt, "=> fps ≈", fps_med)
    print("mean(dt)   =", mean_dt, "=> fps ≈", fps_mean)
    print("whole fps  =", fps_whole)
    print("dt min/mean/max =", float(dt.min()), float(dt.mean()), float(dt.max()))
