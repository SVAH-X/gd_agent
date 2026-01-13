import json
import numpy as np
import os
import glob
import sys

# Configuration
DATA_DIR = "demos_v2"
MACRO_DIR = "macros"          
RECORD_FPS = 60.0             
DEFAULT_MACRO_FPS = 240.0     

class MacroParser:
    @staticmethod
    def parse(path):
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception as e:
            print(f"Failed to read: {e}")
            return None, None

        # 1) MegaHack
        if 'events' in data and 'meta' in data:
            print(f"Format: MegaHack (.mhr.json)")
            return MacroParser._parse_mhr(data)

        # 2) GDR / Geode / Bot
        elif 'inputs' in data or 'bot' in data:
            print(f"Format: GDR / Bot JSON")
            return MacroParser._parse_gdr(data)
            
        # 3) Plain list
        elif isinstance(data, list) and len(data) > 0 and 'frame' in data[0]:
            print(f"Format: plain list")
            return MacroParser._parse_simple(data)
            
        else:
            print("Unknown format")
            return None, None

    @staticmethod
    def _parse_mhr(data):
        fps = data['meta'].get('fps', DEFAULT_MACRO_FPS)
        actions = []
        current_press = -1
        
        for ev in data['events']:
            if ev.get('p2', False): continue
            frame = ev['frame']
            if ev['down']:
                if current_press == -1: current_press = frame
            else:
                if current_press != -1:
                    actions.append((current_press, frame))
                    current_press = -1
        if current_press != -1: actions.append((current_press, 9999999))
        return fps, actions

    @staticmethod
    def _parse_gdr(data):
        # Get FPS.
        fps = DEFAULT_MACRO_FPS
        if 'meta' in data and 'fps' in data['meta']:
            fps = data['meta']['fps']
        elif 'fps' in data:
            fps = data['fps']
            
        raw_inputs = data.get('inputs', [])
        actions = []
        
        # Detect delta vs absolute frames by checking for decreases.
        
        is_delta_mode = False  # Assume absolute frames initially.
        
        prev_val = -1
        check_count = 0
        for inp in raw_inputs:
            val = inp.get('frame', 0)
            if 'dt' in inp: val = inp['dt']
            
            if val < prev_val:
                is_delta_mode = True  # Next < current implies delta mode.
                break
            prev_val = val
            check_count += 1
            if check_count > 100: break  # Check only the first 100.
            
        # Small, strictly increasing values are still treated as absolute frames.
        
        mode_str = "Delta frames" if is_delta_mode else "Absolute frames"
        print(f"   -> Data mode: {mode_str}")

        current_abs_frame = 0
        current_press = -1
        
        for inp in raw_inputs:
            val = inp.get('frame', 0)
            if 'dt' in inp: val = inp['dt']
            
            if is_delta_mode:
                current_abs_frame += val
            else:
                current_abs_frame = val
            
            # Extract button (handles variants).
            btn = inp.get('btn', inp.get('button', 1))
            if btn != 1: continue  # Only P1 jump.
            
            is_down = inp.get('down', False)
            if isinstance(is_down, int): is_down = (is_down == 1)
            
            if is_down:
                if current_press == -1: current_press = current_abs_frame
            else:
                if current_press != -1:
                    actions.append((current_press, current_abs_frame))
                    current_press = -1
                    
        if current_press != -1: actions.append((current_press, 9999999))
        return fps, actions

    @staticmethod
    def _parse_simple(data):
        # Plain list usually uses absolute frames.
        return DEFAULT_MACRO_FPS, []  # Omitted; same logic as above.

def inject_auto():
    print(">>> AI data injection tool (v3 smart fix) <<<")
    
    # Find latest video.
    npz_files = glob.glob(os.path.join(DATA_DIR, '*.npz'))
    npz_files = [f for f in npz_files if "_injected" not in f]
    if not npz_files:
        print("No .npz found.")
        return
    latest_video = max(npz_files, key=os.path.getctime)
    
    # Find latest macro.
    json_files = glob.glob(os.path.join(MACRO_DIR, '*.json'))
    if not json_files:
        print("No .json found.")
        return
    latest_macro = max(json_files, key=os.path.getctime)
    
    print(f"Video: {os.path.basename(latest_video)}")
    print(f"Macro: {os.path.basename(latest_macro)}")
    
    # Parse macro.
    macro_fps, intervals = MacroParser.parse(latest_macro)
    if intervals is None: return

    # Align timing.
    ratio = macro_fps / RECORD_FPS
    print(f"Alignment: macro FPS={macro_fps} | video FPS={RECORD_FPS} | ratio={ratio:.2f}")
    
    # Inject actions.
    data = np.load(latest_video, allow_pickle=True)
    images = data['images']
    states = data['states']
    total_frames = len(images)
    new_actions = np.zeros(total_frames, dtype=np.uint8)
    
    hit_count = 0
    for vid_i in range(total_frames):
        macro_start = int(vid_i * ratio)
        macro_end = int((vid_i + 1) * ratio)
        
        is_active = 0
        for start, end in intervals:
            # Interval overlap check.
            if not (end < macro_start or start > macro_end):
                is_active = 1
                break
        new_actions[vid_i] = is_active
        if is_active: hit_count += 1
        
    print(f"Injection complete: {hit_count} frames marked")
    
    save_path = latest_video.replace(".npz", "_injected.npz")
    np.savez_compressed(save_path, images=images, actions=new_actions, states=states, audio=data['audio'])
    print(f"Saved to: {save_path}")

if __name__ == "__main__":
    inject_auto()
    
    
    
