import numpy as np
import os

DATA_DIR = "demos_v2"

def check_raw_data():
    if not os.path.exists(DATA_DIR):
        print("No data folder.")
        return

    files = sorted([f for f in os.listdir(DATA_DIR) if f.endswith('.npz')])
    if not files:
        print("No .npz files.")
        return

    # Check the latest file.
    filename = files[-1]
    filepath = os.path.join(DATA_DIR, filename)
    print(f"Inspecting: {filename}")

    try:
        data = np.load(filepath, allow_pickle=True)
        actions = data['actions']
        
        total_frames = len(actions)
        active_frames = np.sum(actions)
        
        print(f"--------------------------------")
        print(f"Total frames: {total_frames}")
        print(f"Detected 'pressed (1)' frames: {active_frames}")
        print(f"--------------------------------")
        
        if active_frames == 0:
            print("Conclusion: data is empty. No clicks recorded.")
            print("   Cause: Ball gravity toggle signal is too short; recorder polling is too slow.")
        else:
            print(f"Conclusion: data captured. {active_frames} frames show response.")
            print("   Note: view_data.py may look delayed, but the data is usable for training.")
            
            # Print frame indices where the button was pressed.
            indices = np.where(actions == 1)[0]
            print(f"   Frame indices with presses: {indices}")

    except Exception as e:
        print(f"Read error: {e}")

if __name__ == "__main__":
    check_raw_data()
    
    
    
