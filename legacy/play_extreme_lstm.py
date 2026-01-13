# play_extreme_lstm.py
import argparse
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.patches as patches
from torch.distributions import Categorical

from legacy.gd_constants import *
from legacy.env_random import GDRandomEnv
from legacy.env_hf_dataset import GDHFEnv
from legacy.hf_levels import load_hf_indexed_splits

# Dataset directory created by save_to_disk (load_from_disk readable).
SAVED_DATASET_DIR = r"D:\datasets\gd\gd_dataset"

# Optional index cache directory (hf_levels.py writes .hf_idx_cache here).
IDX_CACHE_DIR = r"D:\datasets\gd"

# visualization-only constant
VIEWPORT_W = 40.0


class RecurrentActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_dim=512, lstm_hidden_dim=512, lstm_layers=2):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
        )
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=lstm_hidden_dim,
            num_layers=lstm_layers,
            batch_first=True,
        )
        self.policy_head = nn.Linear(lstm_hidden_dim, act_dim)
        self.value_head = nn.Linear(lstm_hidden_dim, 1)

    def forward(self, obs, lstm_states):
        x = self.body(obs).unsqueeze(1)
        out, new_states = self.lstm(x, lstm_states)
        out = out.squeeze(1)
        logits = self.policy_head(out)
        value = self.value_head(out).squeeze(-1)
        return logits, value, new_states


def run_showcase(
    model_path: str = "ppo_demon_mastery_v3.pt",
    use_hf: bool = True,
    hf_diff: str = "extreme",
):
    device = torch.device("cpu")

    if use_hf:
        import os

        # Force offline to avoid downloads.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        try:
            from datasets.utils.logging import disable_progress_bar
            disable_progress_bar()
        except Exception:
            pass

        print(f"Initializing HF-based {hf_diff.upper()} VAL environment for Visualization...")

        # Load from local save_to_disk gd_dataset.
        train_ds, val_ds, train_idx_by_diff, val_idx_by_diff = load_hf_indexed_splits(
            dataset_path=r"D:\datasets\gd\gd_dataset",   # Exported dataset.
            cache_dir=r"D:\datasets\gd",                 # Index cache only.
            local_files_only=True,

            train_frac=0.9,
            seed=42,
            demon_only=False,
            exclude_auto=True,

            buckets=[hf_diff],       # Only scan one bucket.
            only_split="val",        # Build val index only.
            max_per_bucket_val=3000, # Enough for evaluation.
            max_probe=200000,        # Random probe, avoid full scan.
        )


        bucket = hf_diff
        if not val_idx_by_diff.get(bucket):
            fallback = next((d for d, idxs in val_idx_by_diff.items() if idxs), None)
            if fallback:
                bucket = fallback

        env = GDHFEnv(
            split="val",
            train_ds=train_ds,
            val_ds=val_ds,
            train_idx_by_diff=train_idx_by_diff,
            val_idx_by_diff=val_idx_by_diff,
            bucket=bucket,
            seed=999,
            use_hf_geometry=True,
        )
        print(f"[PLAY] HF geometry enabled? {env.use_hf_geometry}")

    else:
        print("Initializing RANDOM EXTREME Environment for Visualization...")
        env = GDRandomEnv(difficulty="extreme", seed=999)

    obs = env.reset()
    obs_dim = obs.shape[0]
    act_dim = 2

    model = RecurrentActorCritic(
        obs_dim, act_dim,
        hidden_dim=512,
        lstm_hidden_dim=512,
        lstm_layers=2,
    ).to(device)

    try:
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict, strict=True)
        print(f">>> Loaded LSTM Demon Model: {model_path}")
    except FileNotFoundError:
        print(f">>> Error: Model {model_path} not found, using random weights.")
    except RuntimeError as exc:
        print(f">>> Incompatible checkpoint for current architecture/obs dim. Using random weights. Reason: {exc}")

    model.eval()

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.set_xlim(0, VIEWPORT_W)
    ax.set_ylim(-2, 10)
    ax.set_aspect("equal")
    ax.set_title("GD Agent Showcase")

    player_patch = patches.Rectangle((0, 0), 1, 1, facecolor="orange", edgecolor="black")
    ax.add_patch(player_patch)

    active_patches = []

    lstm_states = (
        torch.zeros(model.lstm.num_layers, 1, model.lstm.hidden_size, device=device),
        torch.zeros(model.lstm.num_layers, 1, model.lstm.hidden_size, device=device),
    )

    def clear_level_patches():
        nonlocal active_patches
        for p in active_patches:
            try:
                p.remove()
            except Exception:
                pass
        active_patches = []

    def draw_objects(state):
        clear_level_patches()
        if state is None or state.objects is None:
            return

        for obj in state.objects:
            otype = obj[0]
            ox = obj[1]
            oy = obj[2]

            if otype == OBJ_SPIKE:
                tri = patches.Polygon(
                    [[ox - 0.5, oy], [ox + 0.5, oy], [ox, oy + 1.0]],
                    closed=True,
                    facecolor="red",
                    edgecolor="black",
                    alpha=0.8,
                )
                ax.add_patch(tri)
                active_patches.append(tri)

            elif otype == OBJ_GROUND:
                rect = patches.Rectangle(
                    (ox - 0.5, oy),
                    1.0,
                    0.5,
                    linewidth=1,
                    edgecolor="black",
                    facecolor="sienna",
                    alpha=0.5,
                )
                ax.add_patch(rect)
                active_patches.append(rect)

            elif otype == OBJ_BLOCK:
                h = obj[3] if len(obj) > 3 else 1.0
                rect = patches.Rectangle(
                    (ox - 0.45, oy),
                    0.9,
                    h,
                    linewidth=1,
                    edgecolor="black",
                    facecolor="gray",
                    alpha=0.5,
                )
                ax.add_patch(rect)
                active_patches.append(rect)

            elif otype == OBJ_ORB:
                colors = {
                    1: "pink",
                    2: "red",
                    3: "blue",
                    4: "green",
                    5: "black",
                    6: "lime",
                    7: "magenta",
                }
                c = colors.get(int(obj[3]), "yellow")
                circ = patches.Circle((ox, oy), radius=0.4, color=c, alpha=0.8)
                ax.add_patch(circ)
                active_patches.append(circ)

    def update(_frame_idx):
        nonlocal obs, lstm_states

        obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            logits, _, lstm_states = model(obs_t, lstm_states)
            dist = Categorical(logits=logits)
            action = dist.sample().item()

        obs, _, done, _info = env.step(action)

        engine = getattr(env, "engine", None)
        if engine is None:
            engine = getattr(env, "state", None)
        if engine is not None:
            px = getattr(engine, "x", None)
            py = getattr(engine, "y", None)
            if px is not None and py is not None:
                psize = 0.4 if getattr(engine, "is_mini", 0.0) > 0.5 else 0.8
                player_patch.set_width(psize)
                player_patch.set_height(psize)
                player_patch.set_xy((px - psize / 2.0, py - psize / 2.0))

                ax.set_xlim(px - VIEWPORT_W * 0.15, px + VIEWPORT_W * 0.85)

                draw_objects(engine)

                mode = getattr(engine, "current_mode", "?")
                speed_mult = SPEED_MAP.get(getattr(engine, "current_speed_idx", 1), 1.0)
                size_str = "MINI" if getattr(engine, "is_mini", 0.0) > 0.5 else "BIG"
                ax.set_title(f"Mode={mode}  Speed={speed_mult:.2f}  Size={size_str}  Action={action}")
        if done:
            obs = env.reset()
            lstm_states = (
                torch.zeros(model.lstm.num_layers, 1, model.lstm.hidden_size, device=device),
                torch.zeros(model.lstm.num_layers, 1, model.lstm.hidden_size, device=device),
            )

        return [player_patch] + active_patches

    _ani = animation.FuncAnimation(fig, update, interval=30, blit=False, cache_frame_data=False)
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="ppo_demon_mastery_v3.pt")

    try:
        parser.add_argument("--use_hf", action=argparse.BooleanOptionalAction, default=True)
    except Exception:
        parser.add_argument("--use_hf", action="store_true")

    parser.add_argument("--hf_diff", type=str, default="extreme",
                        choices=["easy", "medium", "hard", "extreme"])
    args = parser.parse_args()

    run_showcase(model_path=args.model, use_hf=args.use_hf, hf_diff=args.hf_diff)
    
    
    
