import torch
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.patches as patches
import numpy as np
from legacy.train_ball_specialist import BallPracticeEnv 
from legacy.train_ppo import ActorCritic

def debug_spawn_loop():
    # Initialize training environment.
    env = BallPracticeEnv()
    obs = env.reset()
    
    # Load model.
    device = torch.device("cpu")
    # Note: obs_dim is 7 to match the latest env.py.
    model = ActorCritic(7, 2).to(device)
    
    try:
        model.load_state_dict(torch.load("ppo_gd_ball_expert.pt", map_location=device))
        print(">>> Loaded Expert Model (Ball Specialist)")
    except:
        try:
            model.load_state_dict(torch.load("ppo_gd_advanced.pt", map_location=device))
            print(">>> Loaded Advanced Model (Base)")
        except:
            print(">>> No model found, using Random Weights.")

    model.eval()

    # Plot settings.
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.set_ylim(-2, 14)
    # Lock view near spawn to see instant deaths.
    ax.set_xlim(env.START_X - 10, env.START_X + 40) 
    
    player_dot, = ax.plot([], [], 'ro', markersize=8, label='Player')
    
    # Draw a visible spawn line.
    ax.axvline(env.START_X, color='green', linestyle='--', alpha=0.5, label='Spawn X')
    
    info_text = ax.text(0.05, 0.9, '', transform=ax.transAxes)
    
    global global_obs, active_patches
    global_obs = obs
    active_patches = []  # Track patches to remove next frame.

    def update(frame):
        global global_obs, active_patches
        
        # Clear previous obstacles.
        for p in active_patches:
            p.remove()
        active_patches.clear()
        
        # AI decision.
        obs_tensor = torch.as_tensor(global_obs, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            dist = model.pi(obs_tensor)
            # Use sample() for stochastic actions.
            action = torch.argmax(dist.probs, dim=-1).item()
            
        obs, reward, done, _ = env.step(action)
        
        # Update view.
        player_dot.set_data([env.x], [env.y])
        
        # Redraw nearby obstacles.
        for obj in env.objects:
            # Draw only nearby objects to reduce work.
            if env.START_X - 10 < obj[1] < env.START_X + 50:
                # obj format: (type, x, y, h, ...)
                h = obj[3] if len(obj) > 3 else 1.0
                
                # Draw obstacles (blue, semi-transparent).
                # x-0.15 because the hitbox width is 0.3.
                rect = patches.Rectangle((obj[1]-0.15, obj[2]), 0.3, h, 
                                         linewidth=1, edgecolor='blue', facecolor='cyan', alpha=0.5)
                ax.add_patch(rect)
                active_patches.append(rect)  # Track for removal next frame.
                
                # If portal, draw green.
                if obj[0] == 2:
                    p_rect = patches.Rectangle((obj[1]-0.5, 0), 1.0, 12, 
                                               color='green', alpha=0.1)
                    ax.add_patch(p_rect)
                    active_patches.append(p_rect)

        info_text.set_text(
            f"X: {env.x:.1f}\n"
            f"Y: {env.y:.1f}\n"
            f"Grav: {env.gravity_sign}\n"
            f"Rew: {reward:.1f}"
        )
        
        # Death detection.
        if done:
            print(f"DEAD at X={env.x:.1f} Y={env.y:.1f} | Reward: {reward}")
            global_obs = env.reset()
            # Brief pause to see where it died.
            # import time; time.sleep(0.5) 
        else:
            global_obs = obs
            
        return player_dot, info_text

    # cache_frame_data=False avoids that warning.
    ani = animation.FuncAnimation(fig, update, interval=50, cache_frame_data=False)
    plt.show()

if __name__ == "__main__":
    debug_spawn_loop()

    
