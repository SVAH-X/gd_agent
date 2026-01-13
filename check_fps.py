import numpy as np
import os
import glob
import matplotlib.pyplot as plt

DATA_DIR = "demos_v2"

def analyze_fps():
    print(">>> Recording FPS diagnostic tool (FPS Analyzer) <<<")
    
    files = sorted(glob.glob(os.path.join(DATA_DIR, '*.npz')))
    if not files:
        print(f"No data found in {DATA_DIR}.")
        return

    # Show only the most recent files to keep the menu short.
    recent_files = files[-5:]
    
    print(f"\nFound {len(files)} files (showing latest {len(recent_files)}):")
    for i, f in enumerate(recent_files):
        print(f"  [{i}] {os.path.basename(f)}")
    
    sel = input("\nEnter index (default latest): ").strip()
    
    target_file = recent_files[-1]  # Default to the newest file.
    
    if sel.isdigit():
        idx = int(sel)
        if 0 <= idx < len(recent_files):
            target_file = recent_files[idx]
        else:
            print("Invalid index, defaulting to latest file.")
            
    print(f"Analyzing: {os.path.basename(target_file)}")
    
    try:
        data = np.load(target_file, allow_pickle=True)
        states = data['states']
    except Exception as e:
        print(f"Read failed: {e}")
        return

    if states.shape[1] < 3:
        print("Warning: data has no timestamps (V1 format?)")
        print("Cannot perform precise FPS analysis.")
        return

    timestamps = states[:, 2]
    total_frames = len(timestamps)
    
    if total_frames < 2:
        print("Data too short to analyze.")
        return

    dts = np.diff(timestamps)
    
    # Filter out long gaps (pause/loading) so they don't skew average FPS.
    valid_dts = dts[dts < 0.5]
    
    if len(valid_dts) == 0:
        print("Data abnormal: all frame intervals are too large.")
        return

    avg_dt = np.mean(valid_dts)
    avg_fps = 1.0 / avg_dt if avg_dt > 0 else 0
    
    min_dt = np.min(valid_dts)
    max_dt = np.max(valid_dts)
    
    # Treat frames slower than 25ms as dropped (<40 FPS).
    slow_frames = np.sum(valid_dts > 0.025)
    slow_ratio = (slow_frames / len(valid_dts)) * 100

    print("-" * 40)
    print(f"Diagnostic report")
    print("-" * 40)
    print(f"Total frames : {total_frames}")
    print(f"Valid time   : {np.sum(valid_dts):.2f} s")
    print(f"Average FPS  : {avg_fps:.2f} (target: 60.00)")
    print(f"Avg interval : {avg_dt*1000:.2f} ms (target: 16.67 ms)")
    print("-" * 40)
    print(f"Fastest frame: {min_dt*1000:.2f} ms")
    print(f"Slowest frame: {max_dt*1000:.2f} ms")
    print(f"Dropped frames: {slow_frames} (>25ms)")
    print(f"Drop rate    : {slow_ratio:.2f}%")
    print("-" * 40)

    print("Conclusion:")
    if avg_fps > 58:
        print("Recording is excellent. FPS is stable.")
        print("   -> If playback feels slow, view_data.py rendering is the bottleneck; data is fine.")
    elif avg_fps > 50:
        print("Minor drops (50-58 FPS).")
        print("   -> No impact on training; reconstruct_v2 auto-fixes.")
    else:
        print("Severe drops (< 50 FPS).")
        print("   -> Consider checking system load.")

    # Plot frame interval distribution.
    try:
        plt.figure(figsize=(10, 4))
        plt.plot(valid_dts * 1000, alpha=0.7)
        plt.axhline(y=16.66, color='r', linestyle='--', label="Target (16.6ms)")
        plt.title("Frame Interval Analysis")
        plt.xlabel("Frame Index")
        plt.ylabel("Interval (ms)")
        plt.legend()
        plt.show()
    except:
        pass

if __name__ == "__main__":
    analyze_fps()
    
    
    
