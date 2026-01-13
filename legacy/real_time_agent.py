import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.patches as patches
from torch.distributions import Categorical

from legacy.env_random import GDRandomEnv
from legacy.gd_constants import SPEED_MAP

# ==========================================
# Recurrent Actor-Critic (keep consistent with training).
# ==========================================

class RecurrentActorCritic(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dim: int = 512,
        lstm_hidden_dim: int = 512,
        lstm_layers: int = 2,
    ):
        super().__init__()
        # Shared feature extractor (body).
        self.body = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        # LSTM layer (batch-first).
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=lstm_hidden_dim,
            num_layers=lstm_layers,
            batch_first=True, 
        )
        # Heads
        self.policy_head = nn.Linear(lstm_hidden_dim, act_dim)
        self.value_head = nn.Linear(lstm_hidden_dim, 1)

    def get_states(self, obs, lstm_states):
        """Inference-only forward."""
        # obs: (1, obs_dim)
        x = self.body(obs)  # (1, hidden)
        x = x.unsqueeze(1)  # (1, 1, hidden) -> (Batch, Seq, Feat)
        
        out, new_lstm_states = self.lstm(x, lstm_states)
        out = out.squeeze(1) # (1, lstm_hidden)
        
        logits = self.policy_head(out)
        value = self.value_head(out).squeeze(-1)
        
        return logits, value, new_lstm_states

# ==========================================
# Extreme Demon visualization loop.
# ==========================================

def run_extreme_showcase(model_path: str = "ppo_demon_mastery_v2.pt"):
    device = torch.device("cpu")

    print("Initializing EXTREME Environment for Visualization...")
    # Switch to 'hard' or 'medium' for easier demos.
    env = GDRandomEnv(difficulty="extreme")

    obs = env.reset()
    obs_dim = obs.shape[0]
    act_dim = 2

    # Initialize model.
    model = RecurrentActorCritic(obs_dim, act_dim, hidden_dim=512, lstm_hidden_dim=512, lstm_layers=2).to(device)

    # Load weights.
    try:
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict)
        print(f">>> Loaded LSTM Demon Model: {model_path}")
    except FileNotFoundError:
        print(f">>> Error: Model {model_path} not found.")
        print(">>> Playing with RANDOM weights (expect chaos).")
        # return  # Uncomment to force exit.
    except RuntimeError as exc:
        print(f">>> Incompatible checkpoint for current architecture/obs dim. Using random weights. Reason: {exc}")

    model.eval()

    # Initialize LSTM hidden state.
    lstm_h = torch.zeros(2, 1, 512).to(device)
    lstm_c = torch.zeros(2, 1, 512).to(device)
    
    global_obs = obs

    # Plot setup.
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_title("Geometry Dash AI: EXTREME DEMON (LSTM VISUALIZER)")
    ax.set_ylim(-2, 14)
    ax.set_xlim(0, 30)
    ax.set_aspect("equal")

    # Guide lines.
    ax.axhline(0, color="black", linewidth=2)  # Ground.
    ax.axhline(12, color="gray", linestyle="--", alpha=0.5)  # Ceiling.

    # Player.
    player_dot, = ax.plot([], [], "ro", markersize=6, zorder=10)
    player_box = patches.Rectangle((0, 0), 0.5, 0.8, linewidth=1, edgecolor="red", facecolor="none", zorder=10)
    ax.add_patch(player_box)

    # Info panel.
    text_info = ax.text(0.02, 0.95, "", transform=ax.transAxes, fontsize=10, 
                        verticalalignment="top", bbox=dict(facecolor="white", alpha=0.8))

    # Dynamic objects.
    active_patches = []

    def update(frame_idx):
        nonlocal global_obs, lstm_h, lstm_c
        
        # Clear previous frame objects.
        for p in active_patches: 
            p.remove()
        active_patches.clear()

        # AI decision.
        obs_tensor = torch.as_tensor(global_obs, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            # Use get_states to match training.
            logits, value, (lstm_h, lstm_c) = model.get_states(obs_tensor, (lstm_h, lstm_c))
            dist = Categorical(logits=logits)
            # Use argmax for best action or sample for diversity.
            action = torch.argmax(dist.probs, dim=-1).item()

        # Env step.
        next_obs, reward, done, info = env.step(int(action))

        # Update frame.
        state = getattr(env, "engine", env)  # Compat with split/older versions.
        cam_x = state.x
        ax.set_xlim(cam_x - 5, cam_x + 25)  # Camera follow; player at left 1/6.

        player_dot.set_data([state.x], [state.y])
        
        current_size = 0.4 if state.is_mini > 0.5 else 0.8
        p_half = current_size / 2.0
        player_box.set_xy((state.x - p_half, state.y)) 
        player_box.set_width(current_size)
        player_box.set_height(current_size)

        view_min, view_max = cam_x - 5, cam_x + 30
        
        for obj in state.objects:
            otype, ox, oy = obj[0], obj[1], obj[2]
            if not (view_min < ox < view_max): continue

            # Type 0: Spike (Lethal)
            if otype == 0: 
                h = obj[3] if len(obj) > 3 else 1.0
                # Draw as purple blocks (spikes).
                rect = patches.Rectangle((ox - 0.15, oy), 0.3, h, linewidth=1, edgecolor="purple", facecolor="purple", alpha=0.7)
                ax.add_patch(rect); active_patches.append(rect)
            
            # Type 1: Block (Solid)
            elif otype == 1: 
                h = obj[3] if len(obj) > 3 else 1.0
                # Draw as gray blocks (walls/platforms).
                rect = patches.Rectangle((ox - 0.45, oy), 0.9, h, linewidth=1, edgecolor="black", facecolor="gray", alpha=0.5)
                ax.add_patch(rect); active_patches.append(rect)
            
            # Portals (2-6, 9)
            elif otype in (OBJ_PORTAL_MODE, OBJ_PORTAL_SPEED, OBJ_PORTAL_GRAVITY, OBJ_PORTAL_MIRROR, OBJ_PORTAL_SIZE, OBJ_PORTAL_TELEPORT): 
                colors = {OBJ_PORTAL_MODE:"lime", OBJ_PORTAL_SPEED:"orange", OBJ_PORTAL_GRAVITY:"blue", OBJ_PORTAL_MIRROR:"cyan", OBJ_PORTAL_SIZE:"magenta", OBJ_PORTAL_TELEPORT:"brown"}
                # Draw as circles.
                circ = patches.Circle((ox, oy + 1.5), radius=0.6, linewidth=2, edgecolor=colors.get(otype, "black"), facecolor="none", linestyle="-")
                ax.add_patch(circ); active_patches.append(circ)
                
                # Label text.
                label = ""
                if otype == OBJ_PORTAL_MODE: label = str(obj[4]).upper()[:3] # Mode
                elif otype == OBJ_PORTAL_SPEED: label = f"x{SPEED_MAP.get(int(obj[3]), 1.0)}" # Speed
                elif otype == OBJ_PORTAL_GRAVITY: label = "G" # Gravity
                elif otype == OBJ_PORTAL_SIZE: label = "M" if obj[3]>0 else "B" # Mini/Big
                elif otype == OBJ_PORTAL_TELEPORT: label = f"T{int(obj[3])}"
                
                if label:
                    t = ax.text(ox, oy + 2.5, label, ha='center', fontsize=7, color=colors.get(otype, "black"), weight='bold')
                    active_patches.append(t)

            # Type 7: Pad.
            elif otype == 7:
                # Draw as a flat bottom pad.
                colors = {0:'yellow', 1:'pink', 2:'red', 3:'blue'}
                c = colors.get(int(obj[3]), 'yellow')
                rect = patches.Rectangle((ox - 0.4, oy), 0.8, 0.2, color=c, alpha=0.8)
                ax.add_patch(rect); active_patches.append(rect)

            # Type 8: Orb.
            elif otype == 8:
                # Draw as solid orb.
                colors = {0:'yellow', 1:'pink', 2:'red', 3:'blue', 4:'green', 5:'black', 6:'lime', 7:'magenta'}
                c = colors.get(int(obj[3]), 'yellow')
                circ = patches.Circle((ox, oy), radius=0.4, color=c, alpha=0.8)
                ax.add_patch(circ); active_patches.append(circ)

        # Update info panel.
        mode = state.current_mode
        speed_mult = SPEED_MAP[state.current_speed_idx]
        size_str = "MINI" if state.is_mini > 0.5 else "BIG"
        grav_str = "DOWN" if state.gravity_sign > 0 else "UP"
        
        text_info.set_text(
            f"Dist: {state.x:.1f}m\n"
            f"Mode: {mode.upper()} ({size_str})\n"
            f"Speed: {speed_mult:.2f}x\n"
            f"Grav: {grav_str}\n"
            f"Action: {'JUMP' if action else '.'}"
        )

        if done:
            print(f"💀 DEAD at {state.x:.1f}m | Mode: {mode}")  # Log death to console.
            ax.set_title(f"GAME OVER at {state.x:.1f}m")
            
            global_obs = env.reset()
            
            # Reset LSTM.
            lstm_h = torch.zeros(2, 1, 512).to(device)
            lstm_c = torch.zeros(2, 1, 512).to(device)
        else:
            global_obs = next_obs

    # Start animation.
    # interval=16 approximates 60 FPS but may run slower in matplotlib.
    ani = animation.FuncAnimation(fig, update, interval=20, cache_frame_data=False)
    plt.show()

if __name__ == "__main__":
    # Default filename; adjust as needed.
    run_extreme_showcase("ppo_demon_lstm.pt")



    
