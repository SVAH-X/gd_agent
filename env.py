import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pymem
import pymem.process
import ctypes
import cv2
import dxcam 
import time

# Configuration
GAME_PROCESS = "GeometryDash.exe"
TARGET_FPS = 60.0
FRAME_TIME = 1.0 / TARGET_FPS

# Core pointer chain.
POINTER_BASE_OFFSET = 0x6A4E68
POINTER_CHAIN_X = [0x130, 0x10, 0x208, 0xD98, 0x130, 0x10, 0xA90]

# Relative offsets from X.
OFFSET_X_TO_Y = -0x9F0
OFFSET_X_TO_DEAD = -0xd0
OFFSET_X_TO_WIN = -0x66  # Newly identified offset.


class GeometryDashEnv(gym.Env):
    def __init__(self):
        super(GeometryDashEnv, self).__init__()
        
        self.action_space = spaces.Discrete(2)
        # Observation: 128x128 RGB.
        self.observation_space = spaces.Box(low=0, high=255, shape=(128, 128, 3), dtype=np.uint8)
        
        self.pm = None
        self._connect_memory()

        # Initialize DXCam.
        self.camera = dxcam.create(output_idx=0, output_color="BGR")  # DXCam outputs BGR.
        self.camera.start(target_fps=60, video_mode=True) 
        
        # State tracking.
        self.prev_x = 0.0
        self.steps = 0
        self.last_action = -1  # Used to debounce input.
        self.last_frame_time = time.time()

    def _connect_memory(self):
        try:
            self.pm = pymem.Pymem(GAME_PROCESS)
            self.base_address = self.pm.process_base.lpBaseOfDll
            print(f"[ENV] Memory connected | base address: {hex(self.base_address)}")
        except Exception as e:
            print(f"[ENV] Memory connection failed: {e}")
            self.pm = None

    def get_pointer_addr(self, base, offsets):
        try:
            addr = self.pm.read_longlong(base)
            for offset in offsets[:-1]:
                addr = self.pm.read_longlong(addr + offset)
            return addr + offsets[-1]
        except: return 0

    def _read_memory(self):
        """Read game state; returns (x, y, is_dead, is_win, is_valid)."""
        if self.pm is None: return 0.0, 0.0, False, False, False
        
        try:
            # Resolve X anchor.
            x_addr = self.get_pointer_addr(self.base_address + POINTER_BASE_OFFSET, POINTER_CHAIN_X)
            if x_addr == 0: 
                # Pointer broken (menu/loading/closed).
                return 0.0, 0.0, False, False, False 

            x_pos = self.pm.read_float(x_addr)
            y_pos = self.pm.read_float(x_addr + OFFSET_X_TO_Y)
            
            is_dead = (self.pm.read_uchar(x_addr + OFFSET_X_TO_DEAD) == 1)
            is_win = (self.pm.read_uchar(x_addr + OFFSET_X_TO_WIN) == 1)
            
            return x_pos, y_pos, is_dead, is_win, True  # True indicates a valid read.
            
        except Exception:
            return 0.0, 0.0, False, False, False

    def step(self, action):
        # Frame pacing: avoid exceeding the target FPS.
        elapsed = time.time() - self.last_frame_time
        if elapsed < FRAME_TIME:
            time.sleep(FRAME_TIME - elapsed)
        self.last_frame_time = time.time()

        # Stateful input: only send key events on changes.
        if action != self.last_action:
            if action == 1:
                ctypes.windll.user32.keybd_event(0x20, 0, 0, 0) # Press Space
            else:
                ctypes.windll.user32.keybd_event(0x20, 0, 0x0002, 0) # Release Space
            self.last_action = action
            
        # Visual observation.
        raw = self.camera.get_latest_frame()
        if raw is None: 
            obs = np.zeros((128, 128, 3), dtype=np.uint8)
        else:
            # Convert BGR to RGB to match training.
            obs = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
            obs = cv2.resize(obs, (128, 128))

        # Memory feedback.
        x_pos, y_pos, is_dead, is_win, is_valid = self._read_memory()
        
        # Reward and termination.
        reward = 0.0
        done = False
        info = {
            "x": x_pos, 
            "y": y_pos, 
            "is_dead": is_dead, 
            "is_win": is_win,
            "valid": is_valid
        }

        if not is_valid:
            # Treat invalid reads as a soft reset without penalty.
            done = True
            reward = 0.0
            return obs, reward, done, False, info

        # Forward progress reward.
        delta_x = x_pos - self.prev_x
        # Only reward reasonable forward motion to avoid teleports.
        if delta_x > 0 and delta_x < 100: 
            reward += delta_x * 0.1
            
        if is_dead:
            reward -= 100.0
            done = True
        elif is_win:
            print(f"Memory check: win detected (X: {x_pos:.1f})")
            reward += 1000.0
            done = True
        else:
            reward += 0.01  # Living reward.

        self.prev_x = x_pos
        self.steps += 1
        
        # Gymnasium expects 5 values: obs, reward, terminated, truncated, info.
        return obs, reward, done, False, info

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Reset input state.
        ctypes.windll.user32.keybd_event(0x20, 0, 0x0002, 0)
        self.last_action = 0
        self.prev_x = 0.0
        self.steps = 0
        
        # Wait for a valid first frame.
        raw = self.camera.get_latest_frame()
        while raw is None:
            time.sleep(0.01)
            raw = self.camera.get_latest_frame()
            
        obs = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        return cv2.resize(obs, (128, 128)), {}

    def close(self):
        if self.camera:
            self.camera.stop()
            del self.camera
            
            
            
