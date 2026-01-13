import numpy as np
import os
import glob
import gc  # Garbage collection for large arrays.
from tqdm import tqdm

# Configuration
INPUT_DIR = "demos_v2_trimmed"   # Input: trimmed raw data.
OUTPUT_DIR = "dataset_v1_final"  # Output: final dataset.
TARGET_DT = 1.0 / 60.0           # Target 60FPS timestep (16.66ms).

# Physics threshold (validated on Wave/Ship logic).
ACC_THRESHOLD = 0.05  

# Auto level keywords.
AUTO_KEYWORDS = ["auto", "automatic"] 

def reconstruct_actions_final(states):
    """
    V4.1 Final Audited Logic:
    Hybrid rule (velocity direction OR acceleration) with NaN guards.
    """
    ys = states[:, 1]
    ts = states[:, 2]
    
    # Compute true time deltas (handles stalls/dropped frames).
    dts = np.diff(ts, prepend=ts[0] - TARGET_DT)
    dts = np.maximum(dts, 1e-4)  # Safety clamp.
    
    scales = dts / TARGET_DT
    
    # Normalize physics to 60FPS baseline.
    dys = np.diff(ys, prepend=ys[0])
    vs_norm = dys / scales  # Normalized velocity.
    
    # Second diff for acceleration.
    accs = np.diff(vs_norm, prepend=vs_norm[0])
    accs_norm = accs / scales  # Normalized acceleration.
    
    # Guard against NaN/Inf.
    vs_norm = np.nan_to_num(vs_norm, nan=0.0, posinf=0.0, neginf=0.0)
    accs_norm = np.nan_to_num(accs_norm, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Hybrid decision logic.
    is_moving_up = vs_norm > 0
    is_gaining_momentum = accs_norm > ACC_THRESHOLD
    
    # Trigger if either condition is true.
    actions = (is_moving_up | is_gaining_momentum).astype(np.uint8)
    
    return actions

def process_single_file(f_path):
    """
    Process a single file (worker function).
    Large arrays are released when the function returns.
    """
    try:
        # This can briefly allocate ~30GB.
        with np.load(f_path, allow_pickle=True) as data:
            images = data['images']
            states = data['states']
            audio = data['audio']
            
            # Sanity check.
            if states.shape[1] < 3:
                return ("skip", 0, 0, 0, f"skip bad file {os.path.basename(f_path)}: insufficient states columns")
                
            # Core algorithm.
            actions = reconstruct_actions_final(states)
            
            # Auto level guard.
            filename = os.path.basename(f_path).lower()
            is_auto = any(k in filename for k in AUTO_KEYWORDS)
            
            msg = ""
            if is_auto:
                click_rate = np.mean(actions)
                if click_rate > 0.01:
                    msg = f"   [Auto clean] {filename}: removed {click_rate:.1%} false clicks (pad/orb)"
                actions[:] = 0  # Force all zeros.
            
            # Save output.
            save_path = os.path.join(OUTPUT_DIR, os.path.basename(f_path))
            np.savez_compressed(
                save_path,
                images=images,
                states=states,
                actions=actions,
                audio=audio
            )
            
            return ("ok", len(actions), int(np.sum(actions)), 1 if is_auto else 0, msg)
    except Exception as e:
        return ("error", 0, 0, 0, f"Failed to process {f_path}: {e}")

def main():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    files = sorted(glob.glob(os.path.join(INPUT_DIR, "*.npz")))
    if len(files) == 0:
        print(f"Error: no .npz files found in {INPUT_DIR}. Check the path.")
        return

    print(f"Starting final data build (Audit v4.1 single-core safe mode)...")
    print(f"Rule: V_up > 0 OR Acc_up > {ACC_THRESHOLD}")

    total_frames = 0
    total_clicks = 0
    auto_files_count = 0

    for f_path in tqdm(files):
        status, frames, clicks, is_auto, msg = process_single_file(f_path)
        
        if msg: print(msg)
        
        if status == "ok":
            total_frames += frames
            total_clicks += clicks
            if is_auto:
                auto_files_count += 1
        
        # Force cleanup for large arrays between iterations.
        gc.collect() 

    print("\n" + "="*50)
    print(f"Task complete (success).")
    print(f"Output directory: {os.path.abspath(OUTPUT_DIR)}")
    print(f"Stats:")
    print(f"   - Total frames: {total_frames}")
    print(f"   - Detected auto levels: {auto_files_count}")
    if total_frames > 0:
        print(f"   - Global click density: {total_clicks / total_frames:.1%}")
    print("="*50)

if __name__ == "__main__":
    main()
    
    
    
