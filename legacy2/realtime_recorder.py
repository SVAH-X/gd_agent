# gd_realtime_recorder.py
# Record human demos for Geometry Dash (windowed)
# - Episode boundary via "Attempt" (template matching, rising edge)
# - Success label via "LEVEL COMPLETE" (template matching)
# - Pause/Resume recording via F8 (do NOT record menus / level switching)
# - Save per episode: frames(T,H,W,C), actions(T,), ts(T,), success(0/1)

import os
import json
import time
from dataclasses import dataclass
from typing import Optional, Tuple, List

import numpy as np
import cv2

try:
    import dxcam
    HAS_DXCAM = True
except Exception:
    HAS_DXCAM = False

try:
    import keyboard  # global key state, may require admin
    HAS_KEYBOARD = True
except Exception:
    HAS_KEYBOARD = False


CONFIG_PATH = "gd_roi_config.json"


def capture_on_hotkey(grabber, hotkey="f7", max_tries=200):
    print(f"[CAPTURE] Switch focus to the game (or target window), then press {hotkey.upper()} to capture the current frame.")
    keyboard.wait(hotkey)

    # Grab latest frame (may be None right after hotkey).
    for _ in range(max_tries):
        f = grabber.get_frame()
        if f is not None:
            return f
        time.sleep(0.01)
    raise RuntimeError("Capture failed: frame is always None.")


@dataclass
class ROI:
    x: int
    y: int
    w: int
    h: int

    def clamp(self, W: int, H: int) -> "ROI":
        x = max(0, min(self.x, W - 1))
        y = max(0, min(self.y, H - 1))
        w = max(1, min(self.w, W - x))
        h = max(1, min(self.h, H - y))
        return ROI(x, y, w, h)

    def as_tuple(self) -> Tuple[int, int, int, int]:
        return (int(self.x), int(self.y), int(self.w), int(self.h))


def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


class ScreenGrabber:
    def __init__(self, output_idx: int = 0, target_fps: int = 120, region=None):
        if not HAS_DXCAM:
            raise RuntimeError("dxcam not installed. Install: pip install dxcam")
        self.cam = dxcam.create(output_idx=output_idx, output_color="BGR")
        # region: (left, top, right, bottom)
        if region is None:
            self.cam.start(target_fps=target_fps, video_mode=True)
        else:
            self.cam.start(target_fps=target_fps, region=region, video_mode=True)

    def stop(self):
        try:
            self.cam.stop()
        except Exception:
            pass

    def get_frame(self) -> Optional[np.ndarray]:
        frame = self.cam.get_latest_frame()
        if frame is None:
            return None
        if frame.ndim == 3 and frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        return frame



def select_roi_interactive(frame_bgr: np.ndarray, title: str) -> ROI:
    r = cv2.selectROI(title, frame_bgr, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(title)
    x, y, w, h = map(int, r)
    if w <= 0 or h <= 0:
        raise RuntimeError(f"ROI '{title}' not selected.")
    return ROI(x, y, w, h)


def load_config() -> Optional[dict]:
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def save_config(cfg: dict):
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)


def crop(frame: np.ndarray, roi: ROI) -> np.ndarray:
    x, y, w, h = roi.as_tuple()
    return frame[y:y+h, x:x+w]


def preprocess_input(img_bgr: np.ndarray, out_w: int = 384, out_h: int = 216) -> np.ndarray:
    img = cv2.resize(img_bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)
    return img  # uint8 (H, W, 3)

def prep_text(gray: np.ndarray) -> np.ndarray:
    """
    Make UI text robust against backgrounds:
    - blur to reduce aliasing noise
    - adaptive threshold to emphasize glyph shapes
    """
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    bw = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        21, 2
    )
    return bw



class TemplateDetector:
    def __init__(self, template_gray: np.ndarray, threshold: float = 0.78, preprocess_fn=None):
        self.tpl_raw = template_gray
        self.th = float(threshold)
        self.preprocess_fn = preprocess_fn

        # precompute processed template
        if self.preprocess_fn is not None:
            self.tpl = self.preprocess_fn(self.tpl_raw)
        else:
            self.tpl = self.tpl_raw

    def score(self, search_gray: np.ndarray) -> float:
        # preprocess search area too
        if self.preprocess_fn is not None:
            search = self.preprocess_fn(search_gray)
        else:
            search = search_gray

        if search.shape[0] < self.tpl.shape[0] or search.shape[1] < self.tpl.shape[1]:
            return 0.0

        res = cv2.matchTemplate(search, self.tpl, cv2.TM_CCOEFF_NORMED)
        _, maxv, _, _ = cv2.minMaxLoc(res)
        return float(maxv)

    def present(self, search_gray: np.ndarray) -> bool:
        return self.score(search_gray) >= self.th



class EpisodeBuffer:
    def __init__(self):
        self.frames: List[np.ndarray] = []
        self.actions: List[int] = []
        self.ts: List[float] = []
        self.success: int = 0  # set to 1 if LEVEL COMPLETE seen

    def append(self, frame_gray: np.ndarray, action: int, t: float):
        self.frames.append(frame_gray)
        self.actions.append(int(action))
        self.ts.append(float(t))

    def size(self) -> int:
        return len(self.actions)

    def clear(self):
        self.frames.clear()
        self.actions.clear()
        self.ts.clear()
        self.success = 0

    def save_npz(self, out_path: str):
        frames = np.stack(self.frames, axis=0).astype(np.uint8)   # (T,H,W,C)
        actions = np.asarray(self.actions, dtype=np.uint8)        # (T,)
        ts = np.asarray(self.ts, dtype=np.float32)                # (T,)
        success = np.asarray([self.success], dtype=np.uint8)      # (1,)
        np.savez_compressed(out_path, frames=frames, actions=actions, ts=ts, success=success)


def get_action_state() -> int:
    if not HAS_KEYBOARD:
        raise RuntimeError("keyboard lib not available. Install: pip install keyboard")
    # IMPORTANT: this records keyboard jumps only
    down = keyboard.is_pressed("space") or keyboard.is_pressed("up")
    return 1 if down else 0


def draw_roi_rect(img: np.ndarray, roi: ROI, color=(0, 255, 0), label: str = ""):
    x, y, w, h = roi.as_tuple()
    cv2.rectangle(img, (x, y), (x+w, y+h), color, 2)
    if label:
        cv2.putText(img, label, (x, max(0, y-6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)


class EdgeKey:
    """Detect rising edges for a key to avoid multiple toggles while held."""
    def __init__(self, key_name: str):
        self.key = key_name
        self.prev = False

    def rising(self) -> bool:
        cur = False
        try:
            cur = keyboard.is_pressed(self.key)
        except Exception:
            cur = False
        rise = cur and (not self.prev)
        self.prev = cur
        return rise


def main(
    out_dir: str = "gd_human_demos",
    record_fps: int = 120,
    attempt_threshold: float = 0.78,
    complete_threshold: float = 0.78,
    pause_key: str = "f8",
    attempt_hz: int = 60,
    complete_hz: int = 10,
    show_ui: bool = False,
    capture_game_only: bool = True,


):
    ensure_dir(out_dir)

    if not HAS_KEYBOARD:
        raise RuntimeError("keyboard module missing. pip install keyboard (run as admin if needed)")

    grabber_full = ScreenGrabber(output_idx=0, target_fps=max(60, record_fps), region=None)
    grabber = grabber_full  # Start with full; switch to region if capture_game_only.


    # initial frame
    frame = None
    while frame is None:
        frame = grabber.get_frame()

    screen_H, screen_W = frame.shape[0], frame.shape[1]

    cfg = load_config()
    if cfg is None:
        print("\n[SETUP] First run: select 6 ROIs on your screen:")
        print("  1) GAME ROI: the whole Geometry Dash game window area")
        print("  2) INPUT ROI: what the model will see (player + front area)")
        print("  3) ATTEMPT SEARCH ROI: a larger area where 'Attempt' appears")
        print("  4) ATTEMPT TEMPLATE ROI: tightly select ONLY the word 'Attempt'")
        print("  5) COMPLETE SEARCH ROI: a larger area where 'LEVEL COMPLETE' appears")
        print("  6) COMPLETE TEMPLATE ROI: tightly select ONLY the words 'LEVEL COMPLETE'")
        print("\nTips:")
        print("  - For ROI #3/#4: enter a level, wait for 'Attempt ...' to show, then select it.")
        print("  - For ROI #5/#6: finish any level (or open a completion screen) so 'LEVEL COMPLETE' is visible.\n")

        # Capture a frame to select GAME region.
        frame1 = capture_on_hotkey(grabber, "f7")
        game_roi = select_roi_interactive(frame1, "Select GAME ROI (entire GD window)")

        # Capture a frame to select INPUT region (in-level view).
        frame2 = capture_on_hotkey(grabber, "f7")
        input_roi = select_roi_interactive(frame2, "Select INPUT ROI (model sees)")

        # ---- ATTEMPT: search ROI (big) + template ROI (tight) ----
        frame3 = capture_on_hotkey(grabber, "f7")  # Ensure Attempt is visible.
        attempt_search_roi = select_roi_interactive(frame3, "Select ATTEMPT SEARCH ROI (bigger area)")
        attempt_tpl_roi    = select_roi_interactive(frame3, "Select ATTEMPT TEMPLATE ROI (tight 'Attempt')")

        # ---- COMPLETE: search ROI (big) + template ROI (tight) ----
        frame4 = capture_on_hotkey(grabber, "f7")  # Ensure LEVEL COMPLETE is visible.
        complete_search_roi = select_roi_interactive(frame4, "Select COMPLETE SEARCH ROI (bigger area)")
        complete_tpl_roi    = select_roi_interactive(frame4, "Select COMPLETE TEMPLATE ROI (tight 'LEVEL COMPLETE')")



        # clamp
        game_roi = game_roi.clamp(screen_W, screen_H)
        input_roi = input_roi.clamp(screen_W, screen_H)
        
        attempt_search_roi = attempt_search_roi.clamp(screen_W, screen_H)
        attempt_tpl_roi    = attempt_tpl_roi.clamp(screen_W, screen_H)
        complete_search_roi = complete_search_roi.clamp(screen_W, screen_H)
        complete_tpl_roi    = complete_tpl_roi.clamp(screen_W, screen_H)

        # template must come from TEMPLATE ROI (tight), not search ROI
        attempt_tpl_gray = cv2.cvtColor(crop(frame3, attempt_tpl_roi), cv2.COLOR_BGR2GRAY)
        complete_tpl_gray = cv2.cvtColor(crop(frame4, complete_tpl_roi), cv2.COLOR_BGR2GRAY)
        attempt_tpl = attempt_tpl_gray
        complete_tpl = complete_tpl_gray


        cfg = {
            "screen_W": screen_W,
            "screen_H": screen_H,
            "game_roi": game_roi.as_tuple(),
            "input_roi": input_roi.as_tuple(),
            
            "attempt_search_roi": attempt_search_roi.as_tuple(),
            "attempt_tpl_roi": attempt_tpl_roi.as_tuple(),
            "complete_search_roi": complete_search_roi.as_tuple(),
            "complete_tpl_roi": complete_tpl_roi.as_tuple(),
            
            "attempt_template": attempt_tpl_gray.tolist(),
            "complete_template": complete_tpl_gray.tolist(),

            "attempt_threshold": float(attempt_threshold),
            "complete_threshold": float(complete_threshold),
            "pause_key": pause_key,
        }
        save_config(cfg)
        print(f"[SETUP] Saved config to {CONFIG_PATH}\n")
    else:
        game_roi = ROI(*cfg["game_roi"]).clamp(screen_W, screen_H)
        input_roi = ROI(*cfg["input_roi"]).clamp(screen_W, screen_H)
        
        attempt_search_roi = ROI(*cfg["attempt_search_roi"]).clamp(screen_W, screen_H)
        attempt_tpl_roi    = ROI(*cfg["attempt_tpl_roi"]).clamp(screen_W, screen_H)
        complete_search_roi = ROI(*cfg["complete_search_roi"]).clamp(screen_W, screen_H)
        complete_tpl_roi    = ROI(*cfg["complete_tpl_roi"]).clamp(screen_W, screen_H)

        attempt_tpl = np.array(cfg["attempt_template"], dtype=np.uint8)
        complete_tpl = np.array(cfg["complete_template"], dtype=np.uint8)

        attempt_threshold = float(cfg.get("attempt_threshold", attempt_threshold))
        complete_threshold = float(cfg.get("complete_threshold", complete_threshold))
        pause_key = str(cfg.get("pause_key", pause_key))

    def _shift_roi(roi: ROI, dx: int, dy: int, W: int, H: int) -> ROI:
        return ROI(roi.x - dx, roi.y - dy, roi.w, roi.h).clamp(W, H)

    # --- If enabled: capture only the game window region for speed ---
    if capture_game_only:
        # region coords are ABSOLUTE on the screen
        region = (game_roi.x, game_roi.y, game_roi.x + game_roi.w, game_roi.y + game_roi.h)

        # restart camera in region mode
        if grabber is not None:
            try:
                grabber.stop()
            except Exception:
                pass
        grabber = ScreenGrabber(output_idx=0, target_fps=max(60, record_fps), region=region)

        # after region-capture, all coordinates become relative to game_roi's top-left
        dx, dy = game_roi.x, game_roi.y
        game_W, game_H = game_roi.w, game_roi.h

        input_roi = _shift_roi(input_roi, dx, dy, game_W, game_H)
        attempt_search_roi = _shift_roi(attempt_search_roi, dx, dy, game_W, game_H)
        attempt_tpl_roi    = _shift_roi(attempt_tpl_roi, dx, dy, game_W, game_H)
        complete_search_roi = _shift_roi(complete_search_roi, dx, dy, game_W, game_H)
        complete_tpl_roi    = _shift_roi(complete_tpl_roi, dx, dy, game_W, game_H)

        # replace game_roi to local coordinates (0,0,w,h) for UI crop if show_ui=True
        game_roi = ROI(0, 0, game_W, game_H)

    
    attempt_det = TemplateDetector(attempt_tpl, threshold=attempt_threshold, preprocess_fn=prep_text)
    complete_det = TemplateDetector(complete_tpl, threshold=complete_threshold, preprocess_fn=prep_text)

    import re

    def _next_episode_id(out_dir: str) -> int:
        pat = re.compile(r"ep_(\d+)\.npz$")
        mx = -1
        for fn in os.listdir(out_dir):
            m = pat.match(fn)
            if m:
                mx = max(mx, int(m.group(1)))
        return mx + 1

    episode_id = _next_episode_id(out_dir)


    ep = EpisodeBuffer()
    episode_active = False
    prev_attempt_present = False

    t0_ep = None   # Episode start perf_counter.


    paused = False
    pause_edge = EdgeKey(pause_key)

    dt_target = 1.0 / float(record_fps)
    t_next = time.perf_counter()

    print("[RUN] Controls:")
    print(f"  - {pause_key.upper()} : Pause/Resume recording (recommended when switching levels / menus)")
    print("  - SPACE / UP : jump/hold (recorded as action=1)")
    if show_ui:
        print("  - Press 'q' in the GD_MONITOR window to quit.\n")
    else:
        print("  - Press Ctrl+C in the terminal to quit.\n")
    print("Behavior:")
    print("  - New episode starts when 'Attempt' appears (rising edge) while NOT paused.")
    print("  - Episode success=1 if 'LEVEL COMPLETE' detected at least once during that episode.")
    print("  - If you pause mid-episode with success=0, buffer is discarded (avoid polluted data).")
    print("  - If you pause and success=1, the episode is saved immediately.\n")

    dt_attempt = 1.0 / float(attempt_hz)   # 60Hz
    dt_complete = 1.0 / float(complete_hz) # 10Hz

    t_next_attempt = time.perf_counter()
    t_next_complete = time.perf_counter()

    attempt_score = 0.0
    attempt_present = False
    complete_score = 0.0
    complete_present = False




    # Clean up ROI selection windows and keep one main window.
    if show_ui:
        cv2.destroyAllWindows()
        cv2.namedWindow("GD_MONITOR", cv2.WINDOW_NORMAL)


    while True:
        now = time.perf_counter()
        if now < t_next:
            time.sleep(t_next - now)
            now = time.perf_counter()  # Recompute timestamp.
        t_next = max(t_next + dt_target, now)

        # pause toggle (global key)
        if pause_edge.rising():
            paused = not paused
            if paused:
                # On pause: keep completed runs, discard incomplete ones
                if episode_active and ep.size() > 2:
                    if ep.success == 1:
                        out_path = os.path.join(out_dir, f"ep_{episode_id:06d}.npz")
                        ep.save_npz(out_path)
                        print(f"[SAVE@PAUSE] ep={episode_id:06d} frames={ep.size():4d} success=1 -> {out_path}")
                        episode_id += 1
                    else:
                        print(f"[DISCARD@PAUSE] incomplete episode discarded (frames={ep.size()})")
                ep.clear()
                episode_active = False
                t0_ep = None
                # Important: re-arm attempt rising on resume
                prev_attempt_present = False
                print("[STATE] PAUSED (menu navigation not recorded)")
            else:
                # resume: wait for Attempt to start a clean episode
                ep.clear()
                episode_active = False
                t0_ep = None
                prev_attempt_present = False
                print("[STATE] RESUMED (waiting for next 'Attempt' to start recording)")

        frame = grabber.get_frame()
        if frame is None:
            continue

        # Attempt detection (for debug display always)
        rising_attempt = False

        if now >= t_next_attempt:
            t_next_attempt = now + dt_attempt

            att_gray = cv2.cvtColor(crop(frame, attempt_search_roi), cv2.COLOR_BGR2GRAY)  # Or attempt_roi, depending on version.
            attempt_score = attempt_det.score(att_gray)
            attempt_present = (attempt_score >= attempt_threshold)

            rising_attempt = attempt_present and (not prev_attempt_present)
            prev_attempt_present = attempt_present


        # only handle episode boundaries when NOT paused
        if (not paused) and rising_attempt:
            # close previous episode
            if episode_active and ep.size() > 2:
                out_path = os.path.join(out_dir, f"ep_{episode_id:06d}.npz")
                ep.save_npz(out_path)
                print(f"[SAVE] ep={episode_id:06d} frames={ep.size():4d} success={ep.success} -> {out_path}")
                episode_id += 1

            # start new episode
            ep.clear()
            episode_active = True
            t0_ep = now


        # record only when active & not paused
        # --- COMPLETE detection @10Hz (only sets success flag) ---
        if (not paused) and episode_active and (now >= t_next_complete):
            t_next_complete = now + dt_complete

            comp_gray = cv2.cvtColor(crop(frame, complete_search_roi), cv2.COLOR_BGR2GRAY)
            complete_score = complete_det.score(comp_gray)
            complete_present = (complete_score >= complete_threshold)
            if complete_present:
                ep.success = 1

        # --- RECORD @record_fps (every loop tick) ---
        if (not paused) and episode_active:
            action = get_action_state()
            inp = crop(frame, input_roi)
            inp_obs = preprocess_input(inp, out_w=384, out_h=216)

            if t0_ep is None:
                t0_ep = now
            t_stamp = time.perf_counter()
            t_rel = t_stamp - t0_ep
            ep.append(inp_obs, action, t_rel)




        # --- UI ---
        if show_ui:
            vis = frame.copy()
            draw_roi_rect(vis, game_roi, (255, 255, 0), "GAME")
            draw_roi_rect(vis, input_roi, (0, 255, 0), "INPUT")
            draw_roi_rect(vis, attempt_search_roi, (0, 0, 255), "ATTEMPT_SEARCH")
            draw_roi_rect(vis, attempt_tpl_roi, (0, 128, 255), "ATTEMPT_TPL")
            draw_roi_rect(vis, complete_search_roi, (255, 0, 255), "COMPLETE_SEARCH")
            draw_roi_rect(vis, complete_tpl_roi, (255, 128, 255), "COMPLETE_TPL")

            status = (
                f"{'PAUSED' if paused else 'REC'}  "
                f"ep={episode_id:06d}  active={int(episode_active)}  buf={ep.size()}  success={ep.success}  "
                f"Attempt={attempt_score:.2f}  Complete={complete_score:.2f}"
            )
            cv2.putText(vis, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.85,
                        (0, 255, 255), 2, cv2.LINE_AA)

            game_view = crop(vis, game_roi)

            # Embed INPUT view top-right to keep a single window.
            if (not paused) and episode_active and ep.size() > 0:
                inp_last = ep.frames[-1]
                if inp_last.ndim == 2:
                    inp_bgr = cv2.cvtColor(inp_last, cv2.COLOR_GRAY2BGR)
                else:
                    inp_bgr = inp_last.copy()   # already BGR (H,W,3)

                # Scale up for visibility (2x or 3x).
                scale = 3
                inp_bgr = cv2.resize(
                    inp_bgr,
                    (inp_bgr.shape[1] * scale, inp_bgr.shape[0] * scale),
                    interpolation=cv2.INTER_NEAREST
                )

                ih, iw = inp_bgr.shape[:2]
                gh, gw = game_view.shape[:2]

                # Leave a 10px margin at top-right.
                x0 = max(0, gw - iw - 10)
                y0 = 10

                # Clamp to bounds (extreme cases).
                if y0 + ih <= gh and x0 + iw <= gw:
                    game_view[y0:y0 + ih, x0:x0 + iw] = inp_bgr
                    cv2.rectangle(game_view, (x0, y0), (x0 + iw, y0 + ih), (0, 255, 0), 2)
                    cv2.putText(game_view, "INPUT", (x0, y0 - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)

            cv2.imshow("GD_MONITOR", game_view)


            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break

    # finalize last episode on quit (only if not paused)
    if (not paused) and episode_active and ep.size() > 2:
        out_path = os.path.join(out_dir, f"ep_{episode_id:06d}.npz")
        ep.save_npz(out_path)
        print(f"[SAVE@QUIT] ep={episode_id:06d} frames={ep.size():4d} success={ep.success} -> {out_path}")

    cv2.destroyAllWindows()
    print("[DONE]")


if __name__ == "__main__":
    main(
        out_dir="gd_human_demos",
        record_fps=120,
        attempt_threshold=0.78,
        complete_threshold=0.78,
        pause_key="f8",
    )
