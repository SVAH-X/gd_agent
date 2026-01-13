import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from legacy.env_random import GDRandomEnv
from legacy.train_demon import ActorCritic


def load_trained_model(model_path: str, device, obs_dim: int, act_dim: int, hidden_dim: int = 256):
    model = ActorCritic(obs_dim, act_dim, hidden_dim=hidden_dim).to(device)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def run_extreme_showcase(model_path: str = "ppo_demon_step_8003584.pt",
                         difficulty: str = "extreme",
                         episodes: int = 3):
    """
    Visualize the trained agent on a hardcore random level.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Initialize env to get obs_dim
    env = GDRandomEnv(difficulty=difficulty)
    obs = env.reset()
    obs_dim = obs.shape[0]
    act_dim = 2

    print(f"Loaded environment with obs_dim = {obs_dim}")
    print(f"Loading model from: {model_path}")

    model = load_trained_model(model_path, device, obs_dim, act_dim, hidden_dim=256)

    # Matplotlib setup
    plt.ion()
    fig, ax = plt.subplots(figsize=(10, 3))

    # Shared state for animation
    state = {
        "env": env,
        "obs": obs,
        "model": model,
        "device": device,
        "objects": sorted(env.objects, key=lambda o: o[1]),
        "obj_idx": 0,
        "t": 0,
    }

    def render_step():
        """Render one frame and advance environment by one step."""
        env = state["env"]
        obs = state["obs"]
        model = state["model"]
        device = state["device"]
        objects = state["objects"]
        obj_idx = state["obj_idx"]

        # Choose greedy action (argmax) to reduce randomness
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            dist = model.pi(obs_tensor)
            action = dist.probs.argmax(dim=-1)

        next_obs, reward, done, _ = env.step(int(action.item()))
        state["obs"] = next_obs
        state["t"] += 1

        # Camera window around player
        view_center = env.x
        view_width = 80.0
        x_min = view_center - 20.0
        x_max = view_center + 60.0

        ax.clear()
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(-1.0, env.world_height + 1.0)
        ax.set_title(
            f"Demon Agent Showcase — {difficulty} | step {state['t']} | "
            f"x={env.x:.1f} | mode={env.current_mode}, mini={env.is_mini:.0f}"
        )

        # Ground/ceiling guides
        ax.axhline(0.0, linestyle="--", linewidth=0.5)
        ax.axhline(env.world_height, linestyle="--", linewidth=0.5)

        # Fast-forward object index for those far left of view
        while obj_idx < len(objects) and objects[obj_idx][1] < x_min - 1.0:
            obj_idx += 1
        state["obj_idx"] = obj_idx

        # Draw obstacles & portals in current view
        for j in range(obj_idx, len(objects)):
            o = objects[j]
            ox = o[1]
            if ox > x_max + 1.0:
                break

            otype = o[0]
            oy = o[2]
            h = o[3] if len(o) > 3 else 1.0

            if otype in (0, 1):
                # Spike vs block
                width = 0.3 if otype == 0 else 1.0
                rect = Rectangle(
                    (ox - width / 2.0, oy),
                    width,
                    h,
                    fill=True,
                    alpha=0.9 if otype == 0 else 0.6,
                )
                ax.add_patch(rect)

            elif otype in (2, 3, 4, 5, 6):
                # Portals as colored vertical bars
                portal_color = {
                    2: "C2",  # mode
                    3: "C3",  # speed
                    4: "C4",  # gravity
                    5: "C5",  # mirror
                    6: "C6",  # size (mini/big)
                }.get(otype, "C7")

                rect = Rectangle(
                    (ox - 0.3, oy - 1.5),
                    0.6,
                    3.0,
                    fill=False,
                    linewidth=2.0,
                )
                rect.set_edgecolor(portal_color)
                ax.add_patch(rect)

        # Draw player (size synced with env.is_mini)
        px = env.x
        py = env.y
        player_size = 0.4 if env.is_mini > 0.5 else 0.8
        player = Rectangle(
            (px - player_size / 2.0, py),
            player_size,
            player_size,
            color="black",
        )
        ax.add_patch(player)

        plt.pause(0.001)

        if done:
            print(
                f"Episode finished at step {state['t']} "
                f"with reward={reward:.1f}, x={env.x:.1f}"
            )
            return False
        return True

    # Run multiple episodes sequentially
    for ep in range(episodes):
        print(f"=== Extreme Episode {ep + 1}/{episodes} ===")
        env = GDRandomEnv(difficulty=difficulty)
        obs = env.reset()
        state["env"] = env
        state["obs"] = obs
        state["objects"] = sorted(env.objects, key=lambda o: o[1])
        state["obj_idx"] = 0
        state["t"] = 0

        done = False
        while not done:
            done = not render_step()

    plt.ioff()
    plt.show()


if __name__ == "__main__":
    run_extreme_showcase()

