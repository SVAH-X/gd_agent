import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

from legacy.env_random import GDRandomEnv

# ===============================
# Actor-Critic Network
# ===============================
class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 256):
        super().__init__()
        # Policy network
        self.policy_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, act_dim),
        )
        # Value network
        self.value_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def pi(self, obs: torch.Tensor) -> Categorical:
        logits = self.policy_net(obs)
        return Categorical(logits=logits)

    def v(self, obs: torch.Tensor) -> torch.Tensor:
        return self.value_net(obs).squeeze(-1)


# ===============================
# GAE helper
# ===============================
def compute_gae(rewards, values, dones, gamma: float = 0.99, lam: float = 0.95):
    rewards = np.asarray(rewards, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    dones = np.asarray(dones, dtype=np.bool_)

    T = len(rewards)
    # values length should be T+1 (includes bootstrap).
    
    advantages = np.zeros(T, dtype=np.float32)
    last_adv = 0.0

    for t in reversed(range(T)):
        non_terminal = 1.0 - float(dones[t])
        # values[t+1] is the next state's value.
        delta = rewards[t] + gamma * values[t + 1] * non_terminal - values[t]
        last_adv = delta + gamma * lam * non_terminal * last_adv
        advantages[t] = last_adv

    returns = advantages + values[:-1]
    return advantages, returns


# ===============================
# Main training loop
# ===============================
def train_demon_slayer_overnight():
    # ---- Global config ----
    total_timesteps = 400_000_000  # 400M steps.
    rollout_steps = 4096
    lr = 3e-4

    gamma = 0.99
    lam = 0.95
    clip_range = 0.2
    entropy_coef = 0.01
    value_coef = 0.5
    epochs = 6  # Reduce epochs to avoid overfitting.
    minibatch_size = 512

    # ---- Reproducibility ----
    base_seed = 42
    np.random.seed(base_seed)
    torch.manual_seed(base_seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 DEMON TRAINING RESTART (CLEAN SLATE) on {device}...")

    # ---- Curriculum starting point ----
    current_diff = "easy"
    env = GDRandomEnv(difficulty=current_diff, seed=base_seed)

    obs = env.reset()
    obs_dim = obs.shape[0]
    act_dim = 2

    # Force dimension check.
    print(f"Detected Observation Dim: {obs_dim}")
    if obs_dim != 19:
        print(f"⚠️ WARNING: Expected 19 dimensions (with is_mini), but got {obs_dim}!")
        print("⚠️ Make sure env_random.py is the latest version!")
    else:
        print("✅ Dimensions verified (19). Ready to train.")

    model = ActorCritic(obs_dim, act_dim, hidden_dim=256).to(device)

    # Force a fresh start.
    # Avoid old weights due to mismatched dims or logic drift.
    print(">>> STARTING FROM SCRATCH (Fresh Brain) <<<")

    optimizer = optim.Adam(model.parameters(), lr=lr)

    global_step = 0
    episode_returns = []
    episode_lengths = []
    recent_window_returns = []

    last_saved_k = -1 

    while global_step < total_timesteps:
        # Rollout buffers
        buffer_obs = []
        buffer_act = []
        buffer_logprob = []
        buffer_rew = []
        buffer_done = []
        buffer_val = []

        ep_return = 0.0
        ep_len = 0

        # -------------
        # 1. Collect data
        # -------------
        for _ in range(rollout_steps):
            obs_tensor = torch.as_tensor(
                obs, dtype=torch.float32, device=device
            ).unsqueeze(0)
            
            with torch.no_grad():
                dist = model.pi(obs_tensor)
                value = model.v(obs_tensor)
                action = dist.sample()
                log_prob = dist.log_prob(action)

            next_obs, reward, done, _ = env.step(action.item())

            buffer_obs.append(obs)
            buffer_act.append(action.item())
            buffer_logprob.append(log_prob.item())
            buffer_rew.append(reward)
            buffer_done.append(done)
            buffer_val.append(value.item())

            ep_return += reward
            ep_len += 1
            global_step += 1

            obs = next_obs

            if done:
                episode_returns.append(ep_return)
                episode_lengths.append(ep_len)
                ep_return = 0.0
                ep_len = 0
                obs = env.reset()

        # Bootstrap value (for the last step)
        obs_tensor = torch.as_tensor(
            obs, dtype=torch.float32, device=device
        ).unsqueeze(0)
        with torch.no_grad():
            last_value = model.v(obs_tensor).item()

        # Convert buffers to numpy arrays for GAE
        rewards = np.asarray(buffer_rew, dtype=np.float32)
        dones = np.asarray(buffer_done, dtype=np.bool_)
        values = np.asarray(buffer_val + [last_value], dtype=np.float32)

        advantages, returns = compute_gae(
            rewards, values, dones, gamma=gamma, lam=lam
        )

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # To Tensor
        obs_batch = torch.as_tensor(np.asarray(buffer_obs), dtype=torch.float32, device=device)
        act_batch = torch.as_tensor(np.asarray(buffer_act), dtype=torch.long, device=device)
        old_logprob_batch = torch.as_tensor(np.asarray(buffer_logprob), dtype=torch.float32, device=device)
        adv_batch = torch.as_tensor(advantages, dtype=torch.float32, device=device)
        ret_batch = torch.as_tensor(returns, dtype=torch.float32, device=device)

        batch_size = obs_batch.shape[0]

        # -------------
        # 2. PPO updates
        # -------------
        for _ in range(epochs):
            idx = np.arange(batch_size)
            np.random.shuffle(idx)
            for start in range(0, batch_size, minibatch_size):
                end = start + minibatch_size
                mb_idx = idx[start:end]

                mb_obs = obs_batch[mb_idx]
                mb_act = act_batch[mb_idx]
                mb_old_logprob = old_logprob_batch[mb_idx]
                mb_adv = adv_batch[mb_idx]
                mb_ret = ret_batch[mb_idx]

                dist = model.pi(mb_obs)
                value = model.v(mb_obs)
                log_prob = dist.log_prob(mb_act)

                ratio = torch.exp(log_prob - mb_old_logprob)
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range) * mb_adv
                policy_loss = -torch.min(surr1, surr2).mean()

                value_loss = (value - mb_ret).pow(2).mean()
                entropy = dist.entropy().mean()

                loss = policy_loss + value_coef * value_loss - entropy_coef * entropy

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
                optimizer.step()

        # -------------
        # Logging & curriculum.
        # -------------
        step_mean_reward = float(rewards.mean())
        if episode_returns:
            recent_ep_returns = episode_returns[-20:]
            avg_ep_return = float(np.mean(recent_ep_returns))
            avg_ep_len = float(np.mean(episode_lengths[-20:]))
        else:
            avg_ep_return = 0.0
            avg_ep_len = 0.0

        recent_window_returns.append(avg_ep_return)
        if len(recent_window_returns) > 20:  # Larger sample to reduce variance.
            recent_window_returns.pop(0)
        
        curriculum_score = float(np.mean(recent_window_returns)) if recent_window_returns else 0.0

        print(
            f"Step {global_step} | Diff: {current_diff.upper()} | "
            f"Batch Reward: {step_mean_reward:.2f} | "
            f"Ep Avg Return: {avg_ep_return:.1f} | "
            f"Score: {curriculum_score:.1f}"
        )

        # Stage advancement logic (with reset memory).
        new_diff = None
        # Raise threshold slightly to ensure mastery.
        if current_diff == "easy" and curriculum_score > 300:
            new_diff = "medium"
        elif current_diff == "medium" and curriculum_score > 400:
            new_diff = "hard"
        elif current_diff == "hard" and curriculum_score > 500:
            new_diff = "extreme"
            
        if new_diff:
            print(f"\n>>> 🚀 PROMOTION! Upgrading to {new_diff.upper()}! Resetting scores... <<<\n")
            current_diff = new_diff
            env.set_difficulty(new_diff)
            # Clear history so it re-proves itself at new difficulty.
            recent_window_returns = [] 
            curriculum_score = 0.0
            # Force a milestone save.
            torch.save(model.state_dict(), f"ppo_demon_promoted_to_{new_diff}.pt")

        # -------------
        # 4. Checkpoints
        # -------------
        # Save every 1M steps.
        k = global_step // 1_000_000
        if k > last_saved_k:
            last_saved_k = k
            ckpt_name = f"ppo_demon_step_{global_step}.pt"
            torch.save(model.state_dict(), ckpt_name)
            print(f">>> Saved checkpoint: {ckpt_name}")

    # Final save
    torch.save(model.state_dict(), "ppo_demon_final.pt")
    print("Training finished.")

if __name__ == "__main__":
    train_demon_slayer_overnight()





    
