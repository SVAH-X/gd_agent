import numpy as np
import os
import glob
from tqdm import tqdm  # Install via pip if missing.

# Configuration
INPUT_DIR = "demos_v2"           # Source data folder.
OUTPUT_DIR = "demos_v2_trimmed"  # Output folder (auto-created).
TRIM_COUNT = 10                  # Frames to trim from the start.

def trim_dataset():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    # Collect all .npz files.
    files = sorted(glob.glob(os.path.join(INPUT_DIR, "*.npz")))
    print(f"Found {len(files)} files, trimming first {TRIM_COUNT} frames...")

    for f_path in tqdm(files):
        try:
            # Load data.
            data = np.load(f_path, allow_pickle=True)
            
            imgs = data['images']
            states = data['states']
            audio = data['audio']
            actions = data['actions']  # Keep actions for downstream use.
            
            total_frames = len(imgs)

            # Safety check.
            if total_frames <= TRIM_COUNT:
                print(f"Skipping short file: {os.path.basename(f_path)} (only {total_frames} frames)")
                continue

            # Trim frames; assumes audio aligns with images by frame.
            
            new_imgs = imgs[TRIM_COUNT:]
            new_states = states[TRIM_COUNT:]
            new_actions = actions[TRIM_COUNT:]
            new_audio = audio[TRIM_COUNT:]

            # Save to output folder.
            base_name = os.path.basename(f_path)
            save_path = os.path.join(OUTPUT_DIR, base_name)

            np.savez_compressed(
                save_path, 
                images=new_imgs, 
                actions=new_actions, 
                states=new_states, 
                audio=new_audio
            )
            
        except Exception as e:
            print(f"Failed to process {os.path.basename(f_path)}: {e}")

    print("\nAll files processed.")
    print(f"Check output folder: {OUTPUT_DIR}")
    print("If everything looks good, delete old demos_v2 and rename demos_v2_trimmed.")

if __name__ == "__main__":
    trim_dataset()
    
    
    
