import numpy as np
import cv2
import sys
import time

path = sys.argv[1] if len(sys.argv) > 1 else "ep_000000.npz"
d = np.load(path, allow_pickle=False)
frames = d["frames"]
actions = d["actions"]
ts = d["ts"]

H = frames.shape[1]
W = frames.shape[2]
scale = 3

cv2.namedWindow("npz playback", cv2.WINDOW_NORMAL)
cv2.resizeWindow("npz playback", W * scale, H * scale)

print("Frames:", frames.shape)
print(
    "Hotkeys:\n"
    "  q: quit\n"
    "  f: toggle FAST mode (no sleep, jump by step)\n"
    "  , / .: step /=2 or *=2  (when FAST mode ON)\n"
    "  e: jump to last 500 frames\n"
    "  g: jump to frame index (type number in console)\n"
    "  1..9 => 1x..9x, 0 => 10x (normal mode timing)\n"
)

# Normal playback speed (timestamp-based)
speed = 1.0
SPEED_MIN = 0.25
SPEED_MAX = 10.0

def clamp_speed(x: float) -> float:
    return max(SPEED_MIN, min(SPEED_MAX, float(x)))

# FAST mode: skip frames and don't sleep
fast_mode = False
step = 1  # how many frames to advance each loop in FAST mode

t_start = time.perf_counter()
t0 = float(ts[0]) if len(ts) else 0.0

i = 0
while i < frames.shape[0]:
    # Timing control (normal mode only)
    if not fast_mode and len(ts):
        target = t_start + (float(ts[i]) - t0) / max(speed, 1e-6)
        now = time.perf_counter()
        if target > now:
            time.sleep(target - now)

    img = frames[i]
    if img.ndim == 2:
        vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        vis = img  # BGR

    # Overlay (keep it lightweight)
    mode = "FAST" if fast_mode else "PLAY"
    txt = f"{mode} i={i}/{frames.shape[0]-1}  a={int(actions[i])}  x{speed:.2f}  step={step}"
    cv2.putText(vis, txt, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)

    cv2.imshow("npz playback", vis)
    k = cv2.waitKey(1) & 0xFF

    if k == ord("q"):
        break

    # Toggle fast mode
    if k == ord("f"):
        fast_mode = not fast_mode
        # reset timing anchor when returning to normal mode
        if not fast_mode and len(ts):
            t_start = time.perf_counter()
            t0 = float(ts[i])
        # keep i as-is
        continue

    # Jump to last N frames
    if k == ord("e"):
        i = max(0, frames.shape[0] - 1000)
        if not fast_mode and len(ts):
            t_start = time.perf_counter()
            t0 = float(ts[i])
        continue

    # Jump to specific frame (console input)
    if k == ord("g"):
        try:
            j = int(input("Go to frame i = ").strip())
            i = max(0, min(frames.shape[0] - 1, j))
            if not fast_mode and len(ts):
                t_start = time.perf_counter()
                t0 = float(ts[i])
        except Exception:
            pass
        continue

    # Normal mode speed set
    if ord("1") <= k <= ord("9"):
        speed = float(k - ord("0"))
        speed = clamp_speed(speed)
    elif k == ord("0"):
        speed = 10.0

    # FAST mode step control
    if fast_mode:
        if k == ord("."):
            step = min(step * 2, 4096)
        elif k == ord(","):
            step = max(step // 2, 1)

        i += step
    else:
        i += 1

cv2.destroyAllWindows()
