from env import GeometryDashEnv
import cv2
import time
import numpy as np

def main():
    print(">>> Starting environment test...")
    env = GeometryDashEnv()
    obs, _ = env.reset()
    
    print("\nEnvironment started.")
    print("Press 'SPACE' to toggle AI action (jump/no jump).")
    print("Press 'Q' to quit test.")
    print("-" * 50)
    
    t_start = time.time()
    frames = 0
    action = 0  # 0: release, 1: press
    
    try:
        while True:
            # Step the environment.
            obs, reward, done, _, info = env.step(action)
            
            # Convert RGB to BGR for cv2 display.
            show_img = cv2.cvtColor(obs, cv2.COLOR_RGB2BGR)
            # Scale up for visibility.
            show_img = cv2.resize(show_img, (256, 256), interpolation=cv2.INTER_NEAREST)
            
            # Overlay status text.
            status = "Alive"
            if info['is_dead']: status = "DEAD"
            if info['is_win']: status = "WIN!"
            
            color = (0, 255, 0) if info['valid'] else (0, 0, 255)
            cv2.putText(show_img, f"X: {info['x']:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.putText(show_img, f"Status: {status}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(show_img, f"Action: {action}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            cv2.imshow("Env View (RGB Checked)", show_img)
            
            # Manual control.
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'): break
            elif key == ord(' '): 
                action = 1 - action  # Toggle action.
                print(f"Toggled action: {action}")
            
            # FPS tracking.
            frames += 1
            if time.time() - t_start >= 1.0:
                fps = frames / (time.time() - t_start)
                print(f"\rFPS: {fps:.2f} | Reward: {reward:.2f} | X: {info['x']:.1f} | Win: {info['is_win']}", end="")
                frames = 0
                t_start = time.time()
                
            if done:
                print("\nEpisode finished (dead/win/menu), resetting...")
                env.reset()
                time.sleep(0.5)  # Short pause for visibility.

    except KeyboardInterrupt:
        pass
    finally:
        env.close()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
    
    
    
