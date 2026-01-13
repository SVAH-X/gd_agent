import numpy as np
import os
import glob
import cv2
import gc
from tqdm import tqdm

# Configuration
INPUT_DIR = "dataset_v1_final"   # Source .npz (can be ~30GB each).
OUTPUT_DIR = "dataset_v1_fast"   # Output .npy (~200MB each).
IMG_SIZE = 128

def main():
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)
    
    files = sorted(glob.glob(os.path.join(INPUT_DIR, "*.npz")))
    if not files:
        print(f"Error: no .npz files found in {INPUT_DIR}.")
        return

    print(f"Starting fast preprocessing of {len(files)} files -> 128x128 .npy.")
    
    for f_path in tqdm(files):
        try:
            # 1. Load data (.npz does not support mmap_mode)
            with np.load(f_path, allow_pickle=True) as data:
                images_raw = data['images']  # May load ~30GB into memory.
                actions_raw = data['actions']
                len_img = images_raw.shape[0]
                len_act = actions_raw.shape[0]

                n_frames = min(len_img, len_act)
                diff = abs(len_img - len_act)

                if diff > 2:
                    tqdm.write(f"[Warning] {os.path.basename(f_path)} length mismatch Img: {len_img}, Act: {len_act}, truncating to {n_frames}")

                if n_frames == 0:
                    print(f"Skipping empty file {f_path}")
                    continue

                # Preallocate to avoid list growth overhead (~200MB for uint8 frames).
                images_np = np.zeros((n_frames, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
                
                # Process frames directly into the preallocated array.
                for i in range(n_frames):
                    img = images_raw[i]
                    # BGR -> RGB and resize.
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                    images_np[i] = img
                
                # Flatten actions to 1D to avoid BCE shape errors.
                actions_np = np.array(actions_raw[:n_frames], dtype=np.uint8).flatten()

            # Explicitly release large arrays.
            del images_raw, actions_raw
            gc.collect()
            
            # Save outputs.
            base_name = os.path.splitext(os.path.basename(f_path))[0]
            save_path_img = os.path.join(OUTPUT_DIR, f"{base_name}_imgs.npy")
            save_path_act = os.path.join(OUTPUT_DIR, f"{base_name}_acts.npy")
            
            np.save(save_path_img, images_np)
            np.save(save_path_act, actions_np)
            
        except Exception as e:
            print(f"Error processing {f_path}: {e}")

    print(f"Preprocessing complete. Data saved to: {OUTPUT_DIR}.")

if __name__ == "__main__":
    main()
    
    
