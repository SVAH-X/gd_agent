import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.patches as patches  # For drawing hitboxes.
from legacy.env import GDAdvancedEnv
from legacy.train_ppo import ActorCritic
import time

def run_visual_game(model_path="ppo_gd_advanced.pt"):
    device = torch.device("cpu")
    
    # Initialize environment.
    env = GDAdvancedEnv()
    obs = env.reset()
    obs_dim = obs.shape[0]
    act_dim = 2
    
    # Load model.
    model = ActorCritic(obs_dim, act_dim).to(device)
    try:
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict)
        print(f">>> Model loaded: {model_path}")
    except FileNotFoundError:
        print(f">>> Warning: model not found {model_path}, using random weights.")
    
    model.eval()
    
    # Plot setup.
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_title(f"GD AI Debugger - Watching: {model_path}")
    ax.set_xlim(-5, 25)
    ax.set_ylim(-2, 14)  # Expand view to catch out-of-bounds.
    ax.set_aspect('equal')
    
    # Guide lines.
    ax.axhline(0, color='black', linewidth=2)  # Ground.
    ax.axhline(12, color='gray', linestyle='--', linewidth=1)  # Ceiling.
    ax.axhline(-0.5, color='red', linestyle=':', alpha=0.5)  # Lower death bound.
    ax.axhline(12.5, color='red', linestyle=':', alpha=0.5)  # Upper death bound.
    
    # Dynamic elements.
    player_dot, = ax.plot([], [], 'ro', markersize=8, label='Player Center')
    # Player hitbox (0.6x0.8).
    player_box = patches.Rectangle((0,0), 0.6, 0.8, linewidth=1, edgecolor='r', facecolor='none')
    ax.add_patch(player_box)
    
    # Obstacle patches (list for simplicity while debugging).
    obstacle_patches = []
    
    info_text = ax.text(0.02, 0.92, '', transform=ax.transAxes, fontsize=10, 
                        bbox=dict(facecolor='white', alpha=0.8))
    
    # Globals.
    global global_obs, global_done
    global_obs = obs
    global_done = False

    def init():
        return player_dot, player_box, info_text

    def update(frame):
        global global_obs, global_done
        
        # Pause after episode end to inspect the scene.
        if global_done:
            time.sleep(1.0)  # Pause 1 second.
            print("--- Resetting Environment ---")
            global_obs = env.reset()
            global_done = False
            
        # AI decision.
        obs_tensor = torch.as_tensor(global_obs, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            dist = model.pi(obs_tensor)
            action = torch.argmax(dist.probs, dim=-1).item()
            
        # Env step.
        next_obs, reward, done, _ = env.step(action)
        
        # Diagnostics.
        if done:
            reason = "UNKNOWN"
            if reward <= -100: reason = "DEAD (Collision/Fall)"
            elif reward >= 200: reason = "VICTORY (Level Complete)"
            elif env.step_count >= env.max_steps: reason = "TIMEOUT (Max Steps)"
            
            print(f"!!! EPISODE ENDED !!!")
            print(f"Reason: {reason} | Pos: x={env.x:.1f}, y={env.y:.1f} | Step: {env.step_count}")
            
            # Update title on death.
            ax.set_title(f"GAME OVER: {reason} at X={env.x:.1f}")
            
        global_obs = next_obs
        global_done = done
        
        # Update frame.
        # Camera follow.
        cam_x = env.x
        ax.set_xlim(cam_x - 10, cam_x + 20)
        
        # Update player.
        player_dot.set_data([env.x], [env.y])
        # Update player hitbox (center x,y; width 0.6, height 0.8).
        player_box.set_xy((env.x - 0.3, env.y))
        
        # Redraw obstacles (clear and re-add).
        # Inefficient but clear; for debugging.
        for p in obstacle_patches:
            p.remove()
        obstacle_patches.clear()
        
        # Draw only nearby obstacles.
        for obj in env.objects:
            if cam_x - 10 < obj[1] < cam_x + 25:
                if obj[0] == 0: # Spike/Wall
                    # obj = (type, x, y, h, ...)
                    h = obj[3] if len(obj) > 3 else 1.0
                    # Draw true hitbox (width 0.8).
                    rect = patches.Rectangle((obj[1]-0.4, obj[2]), 0.8, h, 
                                             linewidth=1, edgecolor='blue', facecolor='cyan', alpha=0.5)
                    ax.add_patch(rect)
                    obstacle_patches.append(rect)
                    
                elif obj[0] == 2: # Portal
                    rect = patches.Rectangle((obj[1]-0.5, 0), 1.0, 12, 
                                             linewidth=1, edgecolor='green', facecolor='lime', alpha=0.2)
                    ax.add_patch(rect)
                    obstacle_patches.append(rect)
                    # Label gravity portal type.
                    ax.text(obj[1], 13, obj[4], ha='center', color='green', fontsize=8)

        # Update text.
        info_text.set_text(
            f"Mode: {env.current_mode.upper()}\n"
            f"X: {env.x:.1f} | Y: {env.y:.1f}\n"
            f"Vy: {env.vy:.1f}\n"
            f"Grav: {env.gravity_sign}\n"
            f"Action: {'CLICK' if action else '---'}"
        )

        return player_dot, player_box, info_text

    ani = animation.FuncAnimation(fig, update, init_func=init, frames=None, interval=20, blit=False)
    plt.show()

if __name__ == "__main__":
    run_visual_game()
