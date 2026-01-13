import numpy as np
import cv2
import os
import time

DATA_DIR = "dataset_v1_final"

def view_episode():
    # Load available files.
    if not os.path.exists(DATA_DIR):
        print(f"Folder {DATA_DIR} does not exist.")
        return

    files = sorted([f for f in os.listdir(DATA_DIR) if f.endswith('.npz')])
    if not files:
        print(f"No .npz files found in {DATA_DIR}.")
        return

    # Interactive menu.
    print(f"\nFound {len(files)} data files:")
    for i, f in enumerate(files):
        print(f"  [{i}] {f}")

    print("\n------------------------------------------------")
    user_input = input(f"Enter index (0-{len(files)-1}) [press Enter for latest]: ").strip()
    
    target_filename = ""
    if user_input == "":
        target_filename = files[-1]
    elif user_input.isdigit():
        idx = int(user_input)
        if 0 <= idx < len(files):
            target_filename = files[idx]
        else:
            print("Index out of range.")
            return
    else:
        if user_input.endswith(".npz") and user_input in files:
            target_filename = user_input
        else:
            print("Invalid input.")
            return

    filepath = os.path.join(DATA_DIR, target_filename)
    print(f"\nLoading data: {target_filename} ...")

    try:
        data = np.load(filepath, allow_pickle=True)
        images = data['images']
        actions = data['actions']
        states = data['states']
    except Exception as e:
        print(f"Failed to read file: {e}")
        return
    
    total_frames = len(images)
    print(f"Load complete. Total frames: {total_frames}")
    print(">>> Controls: [G] jump frame | [Q] quit | [Space] pause/resume <<<")
    
    cv2.namedWindow("Data Viewer", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Data Viewer", 960, 540)
    
    i = 0
    paused = False
    
    # Track click count for display.
    click_count = 0
    current_clicks = 0
    prev_action_val = 0

    while i < total_frames:
        img = images[i].copy()
        action = actions[i]
        
        # Handle states with or without timestamps.
        state_vec = states[i]
        x = state_vec[0]
        y = state_vec[1]
        timestamp = 0.0
        if len(state_vec) > 2:
            timestamp = state_vec[2]

        # Rising edge detection for presses.
        is_pressed = (action > 0)
        is_just_pressed = (is_pressed and prev_action_val == 0)
        
        # Increment on a new press for a simple live count.
        if is_just_pressed:
            current_clicks += 1
        
        if is_pressed:
            # Filled red indicator.
            cv2.circle(img, (30, 30), 15, (0, 0, 255), -1) 
            cv2.putText(img, "INPUT", (55, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            # Red bar at bottom.
            cv2.rectangle(img, (0, img.shape[0]-20), (img.shape[1], img.shape[0]), (0, 0, 255), -1)
        else:
            # Hollow circle.
            cv2.circle(img, (30, 30), 15, (0, 0, 255), 2)

        prev_action_val = 1 if is_pressed else 0

        # Display info.
        ts_str = f"{timestamp:.3f}" if timestamp > 0 else "N/A"
        info_text = f"Frame: {i}/{total_frames} | X: {x:.0f} Y: {y:.0f} | Time: {ts_str}"
        
        cv2.putText(img, info_text, (10, img.shape[0] - 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.imshow("Data Viewer", img)

        # Keyboard control.
        key = cv2.waitKey(0 if paused else 16) & 0xFF

        if key == ord('q'):
            break
        elif key == ord(' '):  # Space toggles pause.
            paused = not paused
        elif key == ord('g'):  # Jump to frame.
            print("\nPaused.")
            try:
                target = input(f"Enter target frame (0-{total_frames-1}): ")
                if target.isdigit():
                    target_i = int(target)
                    if 0 <= target_i < total_frames:
                        i = target_i
                        print(f"Jumped to frame {i}")
                        paused = True 
                        # Reset action state after jump.
                        prev_action_val = 0 
                    else:
                        print("Out of range.")
                else:
                    print("Jump canceled.")
            except:
                pass
            continue 

        if not paused:
            i += 1

    cv2.destroyAllWindows()
    print("Playback finished.")

if __name__ == "__main__":
    view_episode()
    
    
    
    
