import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.patches as patches
from legacy.spider_train import SpiderPracticeEnv
from legacy.train_demon import ActorCritic

def debug_spider_physics(model_path="ppo_spider_expert.pt"):
    # Initialize environment.
    env = SpiderPracticeEnv()
    obs = env.reset()
    
    # Fix: detect obs_dim dynamically (should be 18).
    obs_dim = obs.shape[0]
    print(f">>> Detected Env Observation Dim: {obs_dim}")
    
    # Load model.
    device = torch.device("cpu")
    # Initialize network with detected obs_dim.
    model = ActorCritic(obs_dim, 2, hidden_dim=256).to(device)
    
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f">>> Loaded Spider Model: {model_path}")
    except:
        print(">>> No model found or shape mismatch.")
        print(">>> Showing RANDOM actions to test physics.")
        print(">>> (Look at the red dot: does it teleport instantly?)")

    model.eval()

    # Plotting.
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_title("Spider Physics Debugger")
    ax.set_ylim(-2, 14)
    ax.set_xlim(0, 40)
    ax.set_aspect('equal')
    
    player_dot, = ax.plot([], [], 'ro', markersize=8, zorder=10)
    # Spider hitbox.
    player_box = patches.Rectangle((0,0), 0.5, 0.8, linewidth=1, edgecolor='red', facecolor='none')
    ax.add_patch(player_box)
    
    active_patches = []
    global global_obs
    global_obs = obs

    def update(frame):
        global global_obs
        
        # Clear previous patches.
        for p in active_patches: p.remove()
        active_patches.clear()
        
        # AI decision.
        obs_tensor = torch.as_tensor(global_obs, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            dist = model.pi(obs_tensor)
            action = torch.argmax(dist.probs, dim=-1).item()
            
            # Manual physics test (no model).
            # If load fails, jump every 0.5s to test.
            # if frame % 30 == 0: action = 1 
            # else: action = 0
        
        obs, reward, done, _ = env.step(action)
        
        # Update camera.
        cam_x = env.x
        ax.set_xlim(cam_x - 5, cam_x + 25)
        
        # Update player.
        player_dot.set_data([env.x], [env.y])
        player_box.set_xy((env.x - 0.25, env.y))
        
        # Draw obstacles (blue).
        for obj in env.objects:
            if cam_x - 10 < obj[1] < cam_x + 30:
                if obj[0] == 0: # Wall
                    h = obj[3] if len(obj)>3 else 1.0
                    rect = patches.Rectangle((obj[1]-0.15, obj[2]), 0.3, h, 
                                             linewidth=1, edgecolor='blue', facecolor='cyan', alpha=0.6)
                    ax.add_patch(rect)
                    active_patches.append(rect)
        
        # Debug info.
        ax.set_title(f"Spider Mode | Grav: {env.gravity_sign} | Y: {env.y:.1f} | Action: {action}")
        
        if done:
            global_obs = env.reset()
        else:
            global_obs = obs

    ani = animation.FuncAnimation(fig, update, interval=30, cache_frame_data=False)
    plt.show()

if __name__ == "__main__":
    debug_spider_physics()



