# env.py (visual progress % based terminal detection)
import os
import json
import time
import ctypes
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Optional, Tuple, Dict, Any, List

import numpy as np
import cv2
import mss
import pydirectinput
try:
    import dxcam
    HAS_DXCAM = True
except Exception:
    HAS_DXCAM = False


# ----------------------------
# Utils
# ----------------------------

def now_str():
    return time.strftime("%Y%m%d_%H%M%S", time.localtime())

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def safe_mean_absdiff(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        return 1e9
    return float(np.mean(np.abs(a.astype(np.int16) - b.astype(np.int16))))

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def _vk_pressed(vk: int) -> bool:
    # GetAsyncKeyState: high bit set => currently down
    return (ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000) != 0


# ----------------------------
# Screen capture
# ----------------------------

@dataclass
class ScreenConfig:
    monitor_index: int = 1
    region: Optional[Tuple[int, int, int, int]] = None  # (left, top, width, height)
    crop_top: int = 0
    input_roi: Optional[Tuple[int, int, int, int]] = None  # (x, y, w, h) within captured frame
    use_dxcam: bool = True
    dxcam_fps: int = 120
    dxcam_output_idx: Optional[int] = None

def grab_frame(sct: mss.mss, scfg: ScreenConfig) -> np.ndarray:
    mon = sct.monitors[scfg.monitor_index]
    if scfg.region is None:
        bbox = {"left": mon["left"], "top": mon["top"], "width": mon["width"], "height": mon["height"]}
    else:
        l, t, w, h = scfg.region
        bbox = {"left": l, "top": t, "width": w, "height": h}

    img = np.array(sct.grab(bbox), dtype=np.uint8)  # BGRA
    bgr = img[:, :, :3]  # BGR
    if scfg.crop_top > 0:
        bgr = bgr[scfg.crop_top:, :, :]
    return bgr


# ----------------------------
# Terminal logger (save ROI + frames)
# ----------------------------

@dataclass
class TerminalSaveConfig:
    enabled: bool = True
    base_dir: str = os.path.join("test_runs")
    save_all: bool = True
    # save last K frames around terminal for inspection
    save_last_k_frames: int = 4

class TerminalLogger:
    def __init__(self, cfg: TerminalSaveConfig):
        self.cfg = cfg
        self.run_id = now_str()
        self.run_dir = os.path.join(cfg.base_dir, self.run_id)
        self.img_dir = os.path.join(self.run_dir, "images")
        ensure_dir(self.img_dir)
        ensure_dir(self.run_dir)
        self.log_path = os.path.join(self.run_dir, "terminals.jsonl")

        meta = {
            "run_id": self.run_id,
            "created": now_str(),
        }
        with open(os.path.join(self.run_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        self._counter = 0

    def on_terminal(
        self,
        episode_id: int,
        step_in_ep: int,
        terminal: str,
        progress_val: Optional[float],
        debug: Dict[str, Any],
        roi_bgr: np.ndarray,
        last_frames: List[np.ndarray],
    ):
        if not self.cfg.enabled:
            return

        self._counter += 1
        idx = self._counter

        # save ROI
        roi_name = f"{idx:05d}_ep{episode_id:04d}_st{step_in_ep:06d}_{terminal}_roi.png"
        roi_path = os.path.join(self.img_dir, roi_name)
        cv2.imwrite(roi_path, roi_bgr)

        # save last frames
        saved_frames = []
        k = clamp(self.cfg.save_last_k_frames, 0, len(last_frames))
        for j in range(len(last_frames) - k, len(last_frames)):
            fn = f"{idx:05d}_ep{episode_id:04d}_st{step_in_ep:06d}_{terminal}_frame{j-(len(last_frames)-k):02d}.jpg"
            fp = os.path.join(self.img_dir, fn)
            cv2.imwrite(fp, last_frames[j])
            saved_frames.append(os.path.relpath(fp, self.run_dir).replace("\\", "/"))

        rec = {
            "idx": idx,
            "ts": time.time(),
            "time": now_str(),
            "episode_id": episode_id,
            "step_in_episode": step_in_ep,
            "terminal": terminal,
            "progress": progress_val,
            "roi": os.path.relpath(roi_path, self.run_dir).replace("\\", "/"),
            "frames": saved_frames,
            "debug": debug,
        }
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ----------------------------
# Visual progress (%) detector
# ----------------------------

@dataclass
class ProgressConfig:
    # ROI in the *captured frame coordinates* (after ScreenConfig.region/crop_top applied)
    # (x, y, w, h) for the percentage text area at the very top.
    # If roi is None, ROI will be computed from ratios each frame:
    # x = rx * W, y = ry * H, w = rw * W, h = rh * H
    roi: Optional[Tuple[int, int, int, int]] = None

    # Your requested ratios
    roi_rx: float = 0.43
    roi_ry: float = 0.0
    roi_rw: float = 0.18
    roi_rh: float = 0.065
    # mask-based motion detection (no OCR)
    mask_white_thr: int = 220      # Keep near-white pixels.
    text_diff_thr: float = 0.8     # Text-change threshold (lower is more sensitive).
    stall_frames: int = 4          # Stable frames before death.
    # Stuck detection
    stall_sec: float = 0.60        # No progress/ROI change duration => death.
    min_step_interval: float = 0.02  # step loop frequency assumption
    eps_progress: float = 0.005    # Tolerance for treating progress as unchanged.

    # Complete detection
    complete_thr: float = 99.995   # >= 99.995 => 100%
    complete_template_path: str = "100.png"
    complete_match_thr: float = 0.75
    enable_complete: bool = True

    # OCR-ish thresholds (no external OCR dependency)
    bin_thresh: int = 180          # binary threshold for text
    invert: bool = True            # text is often white; invert helps segmentation


class ProgressDetector:
    """
    Lightweight OCR-free digit parser:
      - crop ROI
      - binarize
      - find connected components (digits + dot)
      - classify each blob by template matching against cv2.putText generated templates

    If parse fails, falls back to "ROI image hash stability" stall detection.
    """
    def __init__(self, cfg: ProgressConfig):
        self.cfg = cfg
        self._last_progress: Optional[float] = None
        self._last_change_ts: float = time.time()

        self._last_roi_small: Optional[np.ndarray] = None
        self._last_mask_small: Optional[np.ndarray] = None
        self._stall_roi_ts: float = time.time()
        self._stable_count = 0

        # build templates (0-9 and '.')
        self._tmpl = self._build_templates()
        self._complete_tmpl = None
        p = self.cfg.complete_template_path
        if p and os.path.exists(p):
            t = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if t is not None:
                t = cv2.GaussianBlur(t, (3, 3), 0)
                self._complete_tmpl = t

    def _build_templates(self) -> Dict[str, np.ndarray]:
        # Using Hershey font as a generic shape reference.
        chars = list("0123456789.")
        tmpls = {}
        for ch in chars:
            img = np.zeros((60, 40), dtype=np.uint8)
            cv2.putText(img, ch, (2, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.4, 255, 3, cv2.LINE_AA)
            # normalize to binary
            _, bw = cv2.threshold(img, 30, 255, cv2.THRESH_BINARY)
            tmpls[ch] = bw
        return tmpls

    def _text_region_diff(self, roi_bgr: np.ndarray) -> float:
        g = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        # Extract white-text mask.
        mask = (g >= self.cfg.mask_white_thr).astype(np.uint8) * 255
        # Denoise to remove speckles.
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8), iterations=1)

        g_small = cv2.resize(g, (160, 60), interpolation=cv2.INTER_AREA)
        m_small = cv2.resize(mask, (160, 60), interpolation=cv2.INTER_NEAREST)

        if self._last_roi_small is None:
            self._last_roi_small = g_small
            self._last_mask_small = m_small
            return 999.0

        # Compute diff only where mask overlaps.
        m = (m_small > 0) & (self._last_mask_small > 0)
        if m.sum() < 50:  # Mask too small; return large diff to avoid false death.
            self._last_roi_small = g_small
            self._last_mask_small = m_small
            return 999.0

        diff = np.mean(np.abs(g_small[m].astype(np.int16) - self._last_roi_small[m].astype(np.int16)))

        self._last_roi_small = g_small
        self._last_mask_small = m_small
        return float(diff)

    def _preprocess_roi(self, roi_bgr: np.ndarray) -> np.ndarray:
        g = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        g = cv2.GaussianBlur(g, (3, 3), 0)
        if self.cfg.invert:
            g = 255 - g
        _, bw = cv2.threshold(g, self.cfg.bin_thresh, 255, cv2.THRESH_BINARY)
        bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8), iterations=1)
        return bw

    def _classify_blob(self, blob: np.ndarray) -> Optional[str]:
        # resize blob to template size and match by correlation
        if blob.size == 0:
            return None
        blob = cv2.resize(blob, (40, 60), interpolation=cv2.INTER_AREA)
        best_ch = None
        best_score = -1e9
        for ch, t in self._tmpl.items():
            # normalized correlation
            s = cv2.matchTemplate(blob, t, cv2.TM_CCOEFF_NORMED)
            score = float(s[0, 0])
            if score > best_score:
                best_score = score
                best_ch = ch
        # reject low confidence
        if best_score < 0.25:
            return None
        return best_ch

    def _parse_percent(self, roi_bgr: np.ndarray) -> Tuple[Optional[float], Dict[str, Any]]:
        bw = self._preprocess_roi(roi_bgr)
        dbg: Dict[str, Any] = {}

        # find components
        contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        items = []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            if h < 10 or w < 3:
                continue
            if h > bw.shape[0] * 0.95:
                continue
            items.append((x, y, w, h))

        items.sort(key=lambda t: t[0])
        dbg["n_blobs"] = len(items)

        if len(items) < 3:
            return None, dbg

        chars = []
        for (x, y, w, h) in items:
            crop = bw[y:y+h, x:x+w]
            ch = self._classify_blob(crop)
            if ch is None:
                continue
            chars.append((x, ch))

        chars.sort(key=lambda t: t[0])
        s = "".join([c for _, c in chars])
        dbg["raw_str"] = s

        # remove possible extra dots, keep first structure like xx.xx
        # Find a decimal point and digits around it.
        if "." not in s:
            return None, dbg

        # Keep only digits and dot
        s2 = "".join([c for c in s if c.isdigit() or c == "."])
        # collapse multiple dots
        if s2.count(".") > 1:
            # keep first dot only
            first = s2.find(".")
            s2 = s2[:first+1] + s2[first+1:].replace(".", "")

        dbg["clean_str"] = s2

        try:
            val = float(s2)
        except Exception:
            return None, dbg

        # sanity range
        if not (0.0 <= val <= 100.0):
            return None, dbg

        return val, dbg


    def reset_state(self):
        # Reset internal temporal state to avoid false stalls right after restart
        self._last_progress = None
        self._last_change_ts = time.time()
        self._last_roi_small = None
        self._last_mask_small = None
        self._stall_roi_ts = time.time()
        self._stable_count = 0
    
    def update(self, frame_bgr: np.ndarray) -> Tuple[Optional[float], Optional[str], Dict[str, Any], np.ndarray]:
        """
        Returns:
          progress (float or None),
          terminal ("death"/"complete"/None),
          debug dict,
          roi_bgr
        """
        H, W = frame_bgr.shape[:2]

        if self.cfg.roi is None:
            x = int(self.cfg.roi_rx * W)
            y = int(self.cfg.roi_ry * H)
            w = int(self.cfg.roi_rw * W)
            h = int(self.cfg.roi_rh * H)
        else:
            x, y, w, h = self.cfg.roi

        # clamp to frame bounds (avoid empty crop)
        x = clamp(x, 0, W - 1)
        y = clamp(y, 0, H - 1)
        w = clamp(w, 1, W - x)
        h = clamp(h, 1, H - y)

        roi = frame_bgr[y:y+h, x:x+w].copy()

        # ---- auto tighten to text bbox (white digits) ----
        g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        mask = (g >= self.cfg.mask_white_thr).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8), iterations=1)

        ys, xs = np.where(mask > 0)
        if xs.size > 50:
            x0, x1 = int(xs.min()), int(xs.max())
            y0, y1 = int(ys.min()), int(ys.max())

            pad = 6  # give a small margin to avoid clipping
            x0 = max(0, x0 - pad); y0 = max(0, y0 - pad)
            x1 = min(roi.shape[1] - 1, x1 + pad); y1 = min(roi.shape[0] - 1, y1 + pad)

            roi = roi[y0:y1+1, x0:x1+1].copy()

        dbg: Dict[str, Any] = {}

        # 0) completion template match (no OCR)
        if self.cfg.enable_complete and self._complete_tmpl is not None:
            g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            g = cv2.GaussianBlur(g, (3, 3), 0)

            t = self._complete_tmpl
            if t.shape[0] <= g.shape[0] and t.shape[1] <= g.shape[1]:
                m = cv2.matchTemplate(g, t, cv2.TM_CCOEFF_NORMED)
                score = float(m.max())
                dbg["complete_match"] = score
                if score >= self.cfg.complete_match_thr:
                    dbg["reason"] = "complete_template"
                    return None, "complete", dbg, roi

        progress, ocr_dbg = self._parse_percent(roi)
        dbg.update(ocr_dbg)
        now = time.time()

        terminal = None

        # completion
        if self.cfg.enable_complete and progress is not None and progress >= self.cfg.complete_thr:
            terminal = "complete"
            dbg["reason"] = "progress>=100"
            return progress, terminal, dbg, roi

        # update stall timers based on progress if available
        if progress is not None:
            if self._last_progress is None or abs(progress - self._last_progress) > self.cfg.eps_progress:
                self._last_progress = progress
                self._last_change_ts = now
            else:
                if (now - self._last_change_ts) >= self.cfg.stall_sec and progress < self.cfg.complete_thr:
                    terminal = "death"
                    dbg["reason"] = "progress_stalled"
                    dbg["stall_sec"] = now - self._last_change_ts
                    return progress, terminal, dbg, roi

            dbg["last_progress"] = self._last_progress
            dbg["since_change"] = now - self._last_change_ts
            return progress, None, dbg, roi

        # fallback: text-mask stability stall (when OCR fails)
        diff = self._text_region_diff(roi)
        dbg["text_diff"] = diff

        if diff > self.cfg.text_diff_thr:
            self._stable_count = 0
            dbg["reason"] = "text_changed"
            return None, None, dbg, roi

        # If white-text region is stable for too long, treat as death.
        # diff small => treat as stable text
        self._stable_count += 1
        dbg["stable_count"] = self._stable_count

        if self._stable_count >= self.cfg.stall_frames:
            terminal = "death"
            dbg["reason"] = "text_stalled_no_ocr"
            return None, terminal, dbg, roi

        dbg["reason"] = "text_stable_waiting"
        return None, None, dbg, roi


# ----------------------------
# Geometry Dash Env
# ----------------------------

@dataclass
class GDEConfig:
    seq_len: int = 64
    resize_hw: Tuple[int, int] = (216, 384)
    key: str = "space"
    hold_action: bool = True
    # ---- rhythm regularization ----
    rhythm_enabled: bool = True
    rhythm_min_press_gap_steps: int = 8
    rhythm_penalty_press_spam: float = 0.02

    r_alive: float = 0.01
    r_death: float = -1.0
    r_complete: float = 5.0

    screen: ScreenConfig = field(default_factory=ScreenConfig)
    progress: ProgressConfig = field(default_factory=ProgressConfig)
    terminal_save: TerminalSaveConfig = field(default_factory=TerminalSaveConfig)
    progress_every: int = 1

    # after terminal, auto restart level by pressing SPACE (handled in reset())
    auto_restart: bool = True
    restart_key: str = "space"
    death_restart_delay: float = 1.5
    complete_restart_delay: float = 5.5
    paused_by_default: bool = True
    pause_toggle_vk: int = 0x77  # F8
    pause_debounce_sec: float = 0.25


class GeometryDashEnv:
    def __init__(self, cfg: GDEConfig):
        self.cfg = cfg
        self.sct = None
        self.cam = None
        self._use_dxcam = False
        self._last_frame = None
        if HAS_DXCAM and self.cfg.screen.use_dxcam:
            try:
                output_idx = self.cfg.screen.dxcam_output_idx
                if output_idx is None:
                    output_idx = max(0, self.cfg.screen.monitor_index - 1)
                self.cam = dxcam.create(output_idx=output_idx, output_color="BGR")
                region = None
                if self.cfg.screen.region is not None:
                    l, t, w, h = self.cfg.screen.region
                    region = (l, t, l + w, t + h)
                self.cam.start(
                    target_fps=self.cfg.screen.dxcam_fps,
                    region=region,
                    video_mode=True,
                )
                for _ in range(30):
                    frame = self.cam.get_latest_frame()
                    if frame is not None:
                        if frame.ndim == 3 and frame.shape[2] == 4:
                            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
                        if self.cfg.screen.crop_top > 0:
                            frame = frame[self.cfg.screen.crop_top:, :, :]
                        self._last_frame = frame
                        break
                    time.sleep(0.01)
                if self._last_frame is None:
                    raise RuntimeError("dxcam returned no frames")
                self._use_dxcam = True
                print(f"[DXCAM] enabled output={output_idx} region={region}")
            except Exception as e:
                print(f"[DXCAM] init failed, fallback to mss: {e}")
                try:
                    if self.cam is not None:
                        self.cam.stop()
                except Exception:
                    pass
                self.cam = None
                self._use_dxcam = False

        if not self._use_dxcam:
            self.sct = mss.mss()
        self.frames: Deque[np.ndarray] = deque(maxlen=cfg.seq_len)

        self.progress_det = ProgressDetector(cfg.progress)
        self.term_logger = TerminalLogger(cfg.terminal_save)

        self.episode_id = 0
        self._episode_steps = 0
        self.paused = cfg.paused_by_default
        self._last_toggle_ts = 0.0
        self._pause_prev_down = False
        self._action_down = False
        self._prev_action = 0
        self._press_cooldown = 0

        pydirectinput.PAUSE = 0.0

        self._last_roi = None
        self._last_progress = None
        self._last_dbg = {}

        self._last_terminal: Optional[str] = None

    def start(self):
        # nothing async needed
        pass

    def close(self):
        try:
            self._release_action()
            if self.cam is not None:
                try:
                    self.cam.stop()
                except Exception:
                    pass
            if self.sct is not None:
                self.sct.close()
        except Exception:
            pass

    def _grab_frame(self) -> np.ndarray:
        if self.cam is not None:
            frame = self.cam.get_latest_frame()
            if frame is None and self._last_frame is not None:
                return self._last_frame
            if frame is None:
                for _ in range(5):
                    time.sleep(0.005)
                    frame = self.cam.get_latest_frame()
                    if frame is not None:
                        break
            if frame is None:
                raise RuntimeError("dxcam returned no frame")
            if frame.ndim == 3 and frame.shape[2] == 4:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
            if self.cfg.screen.crop_top > 0:
                frame = frame[self.cfg.screen.crop_top:, :, :]
            self._last_frame = frame
            return frame

        frame = grab_frame(self.sct, self.cfg.screen)
        self._last_frame = frame
        return frame

    def _preprocess(self, frame_bgr: np.ndarray) -> np.ndarray:
        if self.cfg.screen.input_roi is not None:
            x, y, w, h = self.cfg.screen.input_roi
            fh, fw = frame_bgr.shape[:2]
            x = clamp(x, 0, fw - 1)
            y = clamp(y, 0, fh - 1)
            w = clamp(w, 1, fw - x)
            h = clamp(h, 1, fh - y)
            frame_bgr = frame_bgr[y:y + h, x:x + w]

        H, W = self.cfg.resize_hw
        return cv2.resize(frame_bgr, (W, H), interpolation=cv2.INTER_AREA)

    def _get_obs(self) -> np.ndarray:
        if len(self.frames) == 0:
            dummy = np.zeros((self.cfg.resize_hw[0], self.cfg.resize_hw[1], 3), dtype=np.uint8)
            stack = [dummy for _ in range(self.cfg.seq_len)]
        else:
            last = self.frames[-1]
            stack = list(self.frames)
            while len(stack) < self.cfg.seq_len:
                stack.insert(0, last)
        return np.stack(stack, axis=0)

    def reset(self) -> np.ndarray:
        """Start a new episode.
    
        We keep training clean by doing terminal-dependent waiting + SPACE restart
        *inside reset()*, so the waiting UI is never stored as training transitions.
        """
        # If we just finished an episode, restart the level (SPACE) with a delay.
        self._release_action()
        if self._last_terminal is not None and self.cfg.auto_restart:
            if self._last_terminal == "death":
                time.sleep(self.cfg.death_restart_delay)
            elif self._last_terminal == "complete":
                time.sleep(self.cfg.complete_restart_delay)
    
            pydirectinput.press(self.cfg.restart_key)
    
            # Clear detector temporal state to avoid immediate false "stall"
            try:
                self.progress_det.reset_state()
            except Exception:
                pass
    
        self._last_terminal = None
    
        self.episode_id += 1
        self._episode_steps = 0
        self._prev_action = 0
        self._press_cooldown = 0
        self.frames.clear()
    
        for _ in range(self.cfg.seq_len):
            fr = self._grab_frame()
            fr = self._preprocess(fr)
            self.frames.append(fr)
            time.sleep(0.001)
    
        return self._get_obs()
    
    def _send_action(self, a: int):
        if not self.cfg.hold_action:
            if a == 1:
                pydirectinput.keyDown(self.cfg.key)
                pydirectinput.keyUp(self.cfg.key)
            return

        if a == 1 and not self._action_down:
            pydirectinput.keyDown(self.cfg.key)
            self._action_down = True
        elif a == 0 and self._action_down:
            pydirectinput.keyUp(self.cfg.key)
            self._action_down = False

    def _release_action(self):
        if self._action_down:
            pydirectinput.keyUp(self.cfg.key)
            self._action_down = False

    def release_action(self):
        self._release_action()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        # ---- pause toggle (F8) ----
        now = time.time()
        down = _vk_pressed(self.cfg.pause_toggle_vk)
        if down and (not self._pause_prev_down) and (now - self._last_toggle_ts) > self.cfg.pause_debounce_sec:
            self.paused = not self.paused
            self._last_toggle_ts = now
        self._pause_prev_down = down

        if self.paused:
            self._release_action()
            self._prev_action = 0
            fr = self._grab_frame()
            fr_small = self._preprocess(fr)
            self.frames.append(fr_small)
            info = {
                "paused": True,
                "episode_id": self.episode_id,
                "episode_steps": self._episode_steps,
            }
            return self._get_obs(), 0.0, False, info

        a = int(action)
        press_edge = (self._prev_action == 0 and a == 1)
        hold = (self._prev_action == 1 and a == 1)
        release_edge = (self._prev_action == 1 and a == 0)

        was_in_cooldown = (self._press_cooldown > 0)
        press_spam = bool(press_edge and was_in_cooldown)

        # cooldown update (important order)
        if press_edge:
            self._press_cooldown = self.cfg.rhythm_min_press_gap_steps
        else:
            self._press_cooldown = max(0, self._press_cooldown - 1)

        self._send_action(a)

        fr = self._grab_frame()
        fr_small = self._preprocess(fr)
        self.frames.append(fr_small)

        progress, terminal, dbg, roi = self.progress_det.update(fr)
        self._last_roi = roi
        self._last_progress = progress
        self._last_dbg = dbg

        done = False
        reward = self.cfg.r_alive
        info: Dict[str, Any] = {
            "episode_id": self.episode_id,
            "episode_steps": self._episode_steps + 1,
            "progress": progress,
            "progress_debug": dbg,
        }

        if terminal == "complete":
            done = True
            reward = self.cfg.r_complete
            info["terminal"] = "complete"
        elif terminal == "death":
            done = True
            reward = self.cfg.r_death
            info["terminal"] = "death"

        if self.cfg.rhythm_enabled and (not done) and press_spam:
            reward -= self.cfg.rhythm_penalty_press_spam

        info.update({
            "press_edge": int(press_edge),
            "hold": int(hold),
            "release_edge": int(release_edge),
            "press_spam": int(press_spam),
            "press_cooldown": int(self._press_cooldown),
        })

        self._episode_steps += 1


        if done and "terminal" in info:
            self._release_action()
            # Remember terminal for reset()-time restart behavior
            self._last_terminal = info["terminal"]
        
            if self.cfg.terminal_save.enabled:
                self.term_logger.on_terminal(
                    episode_id=self.episode_id,
                    step_in_ep=self._episode_steps,
                    terminal=info["terminal"],
                    progress_val=progress,
                    debug=dbg,
                    roi_bgr=roi,
                    last_frames=list(self.frames),
                )
        
        self._prev_action = a
        return self._get_obs(), float(reward), bool(done), info
