import time
import os
import numpy as np
import threading
try: import dxcam
except: print("pip install dxcam")
from env_mem import GeometryDashMemoryEnv

# Configuration
OUTPUT_DIR = "dataset_v1_final"  # Save directly to the final directory.
RECORD_FPS = 60.0                # Video frame rate (Dreamer only needs 60).
POLLING_RATE = 2000              # Input polling rate (Hz), ~0.5ms interval.

class InputMonitor:
    """
    High-frequency memory input monitor (1000Hz+).
    Captures short presses via memory polling.
    """
    def __init__(self, env):
        self.env = env
        self.running = True
        self.latch = False
        self.lock = threading.Lock()
        self.input_addr = 0

        # Start monitor thread.
        self.thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.thread.start()
        print("[Input] Memory monitor started (listening to 0x107 only)")

    def _monitor_loop(self):
        interval = 1.0 / POLLING_RATE
        while self.running:
            start_t = time.perf_counter()
            
            mem_pressed = False
            if self.input_addr == 0:
                self.input_addr = self.env.get_input_memory_address()
                if self.input_addr != 0:
                    print(f"[Input] Locked input address: {hex(self.input_addr)}")

            if self.input_addr != 0:
                try:
                    val = self.env.pm.read_uchar(self.input_addr)
                    mem_pressed = (val > 0)
                except:
                    self.input_addr = 0
            
            # Latch any press within this frame.
            if mem_pressed:
                with self.lock:
                    self.latch = True
            
            # Sleep to control polling rate.
            elapsed = time.perf_counter() - start_t
            sleep_time = interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    def get_and_reset(self):
        """Return whether a press occurred this frame, then reset the latch."""
        with self.lock:
            val = self.latch
            self.latch = False

        if self.input_addr != 0 and self.env.pm is not None:
            try:
                if self.env.pm.read_uchar(self.input_addr) > 0:
                    return True
            except:
                self.input_addr = 0

        return val

    def stop(self):
        self.running = False
        self.thread.join()

class PrecisionRecorder:
    def __init__(self):
        print(">>> Initializing V7 precision recorder (Latch Architecture)...")
        
        self.cam = dxcam.create(output_idx=0, output_color="BGR", max_buffer_len=2)
        self.cam.start(target_fps=120, video_mode=True)
        
        self.env = GeometryDashMemoryEnv()
        
        # Start high-frequency input monitoring.
        self.input_mon = InputMonitor(self.env)
        
        if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)
        self.reset_buffer()
        self.last_x = 0

    def reset_buffer(self):
        self.buffer_imgs = []
        self.buffer_actions = []  # Precise actions.
        self.buffer_states = [] 
        self.buffer_rewards = []  # Reserved for optional rewards.

    def save_episode(self):
        if len(self.buffer_imgs) < 30: return
        ep_idx = len(os.listdir(OUTPUT_DIR))
        # Save in a Dreamer-friendly format.
        filename = os.path.join(OUTPUT_DIR, f"rec_{ep_idx:04d}.npz")
        
        print(f"\n[Save] Saving {len(self.buffer_imgs)} frames...")
        
        # Convert actions to float32 for Dreamer.
        actions = np.array(self.buffer_actions, dtype=np.float32)
        
        np.savez_compressed(filename, 
            images=np.array(self.buffer_imgs, dtype=np.uint8), 
            actions=actions, 
            states=np.array(self.buffer_states, dtype=np.float32),
            # Reward/done can be computed later (see train_dreamer.py).
        )
            
        print(f"[Save] Done. File: {filename}")

    def loop(self):
        print(">>> Waiting to enter level (X > 0)...")
        while True:
            s = self.env.get_state()
            if s and s['x'] > 0: break
            time.sleep(0.1)

        print(">>> Start recording (start your macro)...")
        self.last_x = self.env.get_state()['x']
        
        frame_duration = 1.0 / RECORD_FPS
        next_frame_time = time.perf_counter()

        try:
            while True:
                # Busy-wait to align frame timing.
                while time.perf_counter() < next_frame_time:
                    pass
                next_frame_time += frame_duration
                
                # Capture state and frame.
                state = self.env.get_state()
                img = self.cam.get_latest_frame()
                
                # Get whether any click occurred within this frame.
                has_clicked = self.input_mon.get_and_reset()
                final_action = 1 if has_clicked else 0

                if state is None or img is None: continue

                curr_x = state['x']
                
                # Detect level restart.
                if curr_x < self.last_x - 50: 
                    if len(self.buffer_imgs) > 60: self.save_episode()
                    self.reset_buffer()
                    self.last_x = curr_x
                    next_frame_time = time.perf_counter() + frame_duration
                    print("\n[Reset] Detected restart")
                    continue

                # Record only forward progress.
                if curr_x > self.last_x:
                    self.buffer_imgs.append(img) 
                    self.buffer_states.append([curr_x, state['y'], 0])  # Placeholder value.
                    self.buffer_actions.append(final_action)  # Store precise action.
                    
                    if len(self.buffer_imgs) % 600 == 0: 
                        print(f"\r[Rec] Frames: {len(self.buffer_imgs)} | Action: {final_action}", end="")

                self.last_x = curr_x
        except KeyboardInterrupt:
            print("\n>>> Stop recording")
            if len(self.buffer_imgs) > 60: self.save_episode()
        finally:
            self.input_mon.stop()
            self.cam.stop()

if __name__ == "__main__":
    rec = PrecisionRecorder()
    rec.loop()
    
    
    
