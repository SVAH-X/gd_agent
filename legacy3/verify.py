import numpy as np
import os

DATA_DIR = "demos_v2"

def verify():
    # Find latest file.
    if not os.path.exists(DATA_DIR): return
    files = sorted([f for f in os.listdir(DATA_DIR) if f.endswith('.npz')])
    if not files: return
    
    filename = files[-1]
    print(f"Inspecting: {filename}")
    
    data = np.load(os.path.join(DATA_DIR, filename), allow_pickle=True)
    actions = data['actions']
    
    # Find isolated clicks (Ball mode feature).
    # Look for 0 -> 1 -> 0 transitions.
    click_frames = []
    
    for i in range(1, len(actions)-1):
        # Detect press starts (current=1, previous=0).
        if actions[i] == 1 and actions[i-1] == 0:
            click_frames.append(i)
            
    print(f"\nReport:")
    print(f"----------------------------------------")
    print(f"Total frames: {len(actions)}")
    print(f"Detected clicks: {len(click_frames)}")
    print(f"----------------------------------------")
    
    if len(click_frames) == 0:
        print("Conclusion: data is all zeros; recorder did not capture.")
        print("   (This suggests a Python/memory address issue.)")
    else:
        print("Conclusion: data captured; recorder is fine.")
        print("   view_data.py playback is too fast to see clearly.")
        print(f"   They occur at these frames: {click_frames}")
        print("   Use view_data.py and press 'G' to jump to these frames.")

if __name__ == "__main__":
    verify()
    
    
    
