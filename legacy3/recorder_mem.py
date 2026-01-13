import time
import os
import cv2
import numpy as np
import keyboard
import multiprocessing
from multiprocessing import Process, Value

try:
    import dxcam
except ImportError:
    print("Please install dxcam: pip install dxcam")

from legacy3.env_mem import GeometryDashMemoryEnv

# Configuration
OUTPUT_DIR = "demos_v2"      
RECORD_FPS = 60              
IS_BOT_MODE = True

def run_monitor_process(shared_latch, running_flag):
    """
    Hybrid logic monitor.
    Channel A (-0x107): true if >0.
    Channel B (-0xf4): true if ==0 (inverted).
    """
    print(f"[Process] Hybrid monitor started (PID: {os.getpid()})")
    print("[Process] Policy: (A > 0) OR (B == 0)")
    
    try:
        env = GeometryDashMemoryEnv()
    except:
        print("[Process] Memory connection failed.")
        return

    addr_1, addr_2 = 0, 0
    
    while running_flag.value:
        # Resolve addresses.
        if addr_1 == 0 or addr_2 == 0:
            addr_1, addr_2 = env.get_dual_input_addresses()
            if addr_1 == 0:
                time.sleep(0.1)
                continue
            else:
                print(f"[Process] Locked dual addresses: {hex(addr_1)} (Std) | {hex(addr_2)} (Inv)")

        # Fast read and combine signals.
        try:
            # Read A (-0x107): idle 0, pressed 1.
            val_1 = env.pm.read_bytes(addr_1, 1)[0]
            
            # Read B (-0xf4): idle 1, pressed 0 (inverted).
            val_2 = env.pm.read_bytes(addr_2, 1)[0]
            
            # Combined trigger.
            if val_1 > 0 or val_2 == 0:
                shared_latch.value = 1
                
        except:
            addr_1, addr_2 = 0, 0
            
    print("[Process] Monitoring stopped")

class DataRecorder:
    def __init__(self):
        print(">>> Initializing recorder (rollback multi-process latch)...")
        print(">>> Policy: Latch (signal never expires)")
        
        self.cam = dxcam.create(output_idx=0, output_color="BGR")
        self.cam.start(target_fps=RECORD_FPS, video_mode=True)
        
        self.env_main = GeometryDashMemoryEnv()
        
        if not os.path.exists(OUTPUT_DIR):
            os.makedirs(OUTPUT_DIR)
            
        self.reset_buffer()
        self.last_x = 0
        
        # Start a dedicated monitor process.
        # shared_latch: integer (0 or 1).
        self.mp_latch = Value('i', 0)
        self.mp_running = Value('b', 1)
        
        self.p_monitor = Process(target=run_monitor_process, args=(self.mp_latch, self.mp_running))
        self.p_monitor.daemon = True
        self.p_monitor.start()

    def reset_buffer(self):
        self.buffer_imgs = []
        self.buffer_audio = []
        self.buffer_actions = []
        self.buffer_states = []

    def save_episode(self, success=False):
        if len(self.buffer_imgs) < 30: return
        ep_idx = len(os.listdir(OUTPUT_DIR))
        filename = os.path.join(OUTPUT_DIR, f"ep_{ep_idx:04d}_{'win' if success else 'fail'}.npz")
        
        np.savez_compressed(filename, 
            images=np.array(self.buffer_imgs, dtype=np.uint8), 
            actions=np.array(self.buffer_actions, dtype=np.uint8), 
            states=np.array(self.buffer_states, dtype=np.float32), 
            audio=np.array(self.buffer_audio, dtype=np.object_))
        print(f"[Save] Saved: {filename} ({len(self.buffer_imgs)} frames)")

    def loop(self):
        print(">>> Waiting for game data...")
        while True:
            s = self.env_main.get_state()
            if s and s['x'] >= 0: break
            time.sleep(0.5)

        print(">>> Start recording monitor")
        state = self.env_main.get_state()
        self.last_x = state['x'] if state else 0
        
        target_time = time.perf_counter()

        while True:
            target_time += (1.0 / RECORD_FPS)
            
            # Capture data.
            state = self.env_main.get_state()
            img = self.cam.get_latest_frame()
            audio = self.env_main.get_audio_data()

            if state is None or img is None:
                continue

            # Read/reset latch and combine with instant input.
            monitor_signal = self.mp_latch.value
            
            if monitor_signal == 1:
                self.mp_latch.value = 0
            
            instant_action = 1 if state['is_holding'] > 0 else 0
            final_action = 1 if (monitor_signal == 1 or instant_action == 1) else 0

            curr_x = state['x']
            delta_x = curr_x - self.last_x

            # Detect restart.
            if curr_x < self.last_x - 50: 
                if len(self.buffer_imgs) > 30: self.save_episode(IS_BOT_MODE)
                self.reset_buffer()
                self.last_x = curr_x
                # Clear latch to avoid carry-over from the previous run.
                self.mp_latch.value = 0
                target_time = time.perf_counter()
                continue

            should_record = False
            if len(self.buffer_imgs) > 0 or (delta_x > 0.01 and curr_x < 300):
                if abs(delta_x) > 0.1: should_record = True

            if should_record:
                img_small = cv2.resize(img, (384, 216))
                
                self.buffer_imgs.append(img_small)
                self.buffer_actions.append(final_action)
                self.buffer_states.append([curr_x, state['y']])
                self.buffer_audio.append(audio)
                
                if len(self.buffer_imgs) % 600 == 0: 
                    print(f"\r[Rec] {len(self.buffer_imgs)} frames | Act: {final_action}", end="")

            self.last_x = curr_x
            
            if keyboard.is_pressed('q'):
                print("\n>>> Stop recording")
                if len(self.buffer_imgs) > 60: self.save_episode(IS_BOT_MODE)
                break
            
            elapsed = time.perf_counter() - (target_time - 1.0/RECORD_FPS)
            wait = (1.0/RECORD_FPS) - elapsed
            if wait > 0: time.sleep(wait)

        self.mp_running.value = 0
        self.p_monitor.join()
        self.cam.stop()

if __name__ == "__main__":
    multiprocessing.freeze_support()
    rec = DataRecorder()
    rec.loop()
    
    
    
    
