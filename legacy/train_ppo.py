import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from legacy.env import GDAdvancedEnv  # Import new environment.

# Set random seed.
BASE_SEED = 123456789
np.random.seed(BASE_SEED)
torch.manual_seed(BASE_SEED)

class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden_dim=128):
        super().__init__()
        # Policy Network
        self.policy_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, act_dim),
        )
        # Value Network
        self.value_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def pi(self, obs):
        logits = self.policy_net(obs)
        return Categorical(logits=logits)

    def v(self, obs):
        return self.value_net(obs).squeeze(-1)

def compute_gae(rewards, values, dones, gamma=0.99, lam=0.95):
    T = len(rewards)
    advantages = np.zeros(T, dtype=np.float32)
    last_adv = 0.0
    
    # GAE computation.
    for t in reversed(range(T)):
        if t == T - 1:
            next_non_terminal = 1.0 - dones[t]
            next_val = 0.0  # Simplified: last step value is 0 or bootstrap.
        else:
            next_non_terminal = 1.0 - dones[t]
            next_val = values[t+1]
            
        delta = rewards[t] + gamma * next_val * next_non_terminal - values[t]
        last_adv = delta + gamma * lam * next_non_terminal * last_adv
        advantages[t] = last_adv
        
    returns = advantages + values
    return advantages, returns

def train_ppo():
    # Hyperparameters.
    total_timesteps = 2000000
    rollout_steps = 4096
    batch_size = 64
    lr = 1e-4
    epochs = 10
    clip_range = 0.2
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}")

    env = GDAdvancedEnv()
    
    # Get dimensions.
    tmp_obs = env.reset()
    obs_dim = tmp_obs.shape[0]
    act_dim = 2  # 0 or 1.
    
    model = ActorCritic(obs_dim, act_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    expert_path = "ppo_gd_ball_expert.pt" 
    
    try:
        state_dict = torch.load(expert_path, map_location=device)
        model.load_state_dict(state_dict)
        print(f">>> Merge complete. Loaded Ball expert model: {expert_path}")
        print(">>> Note: after training, it may forget how to jump as Cube; give it time to recover.")
    except FileNotFoundError:
        print(f">>> Warning: {expert_path} not found. Check the filename.")
        # Fallback to old advanced if expert not found.
        try:
            state_dict = torch.load("ppo_gd_advanced.pt", map_location=device)
            model.load_state_dict(state_dict)
            print(">>> Loaded old Advanced model.")
        except:
            pass
        
    
    global_step = 0
    obs = env.reset()
    
    while global_step < total_timesteps:
        # Collect data.
        buffer_obs, buffer_act, buffer_logprob, buffer_rew, buffer_done, buffer_val = [], [], [], [], [], []
        
        for _ in range(rollout_steps):
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
            with torch.no_grad():
                dist = model.pi(obs_t)
                action = dist.sample()
                log_prob = dist.log_prob(action)
                val = model.v(obs_t)
            
            next_obs, reward, done, _ = env.step(action.item())
            
            buffer_obs.append(obs)
            buffer_act.append(action.item())
            buffer_logprob.append(log_prob.item())
            buffer_rew.append(reward)
            buffer_done.append(done)
            buffer_val.append(val.item())
            
            obs = next_obs
            global_step += 1
            
            if done:
                obs = env.reset()
        
        # Process data.
        buffer_obs = torch.tensor(np.array(buffer_obs), dtype=torch.float32, device=device)
        buffer_act = torch.tensor(np.array(buffer_act), device=device)
        buffer_logprob = torch.tensor(np.array(buffer_logprob), dtype=torch.float32, device=device)
        buffer_val = np.array(buffer_val)
        buffer_rew = np.array(buffer_rew)
        buffer_done = np.array(buffer_done)
        
        advantages, returns = compute_gae(buffer_rew, buffer_val, buffer_done)
        advantages = torch.tensor(advantages, dtype=torch.float32, device=device)
        returns = torch.tensor(returns, dtype=torch.float32, device=device)
        
        # PPO update.
        dataset_size = buffer_obs.size(0)
        idxs = np.arange(dataset_size)
        
        for _ in range(epochs):
            np.random.shuffle(idxs)
            for start in range(0, dataset_size, batch_size):
                end = start + batch_size
                batch_idx = idxs[start:end]
                
                b_obs = buffer_obs[batch_idx]
                b_act = buffer_act[batch_idx]
                b_logprob = buffer_logprob[batch_idx]
                b_adv = advantages[batch_idx]
                b_ret = returns[batch_idx]
                
                dist = model.pi(b_obs)
                new_log_prob = dist.log_prob(b_act)
                entropy = dist.entropy().mean()
                
                ratio = torch.exp(new_log_prob - b_logprob)
                surr1 = ratio * b_adv
                surr2 = torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range) * b_adv
                
                actor_loss = -torch.min(surr1, surr2).mean()
                critic_loss = ((model.v(b_obs) - b_ret) ** 2).mean()
                
                loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        
        print(f"Step {global_step}/{total_timesteps} | Mean Reward: {np.sum(buffer_rew):.1f}")
        
        # Periodic save.
        if global_step % 100000 < rollout_steps:
            torch.save(model.state_dict(), "ppo_gd_advanced.pt")
            print("Model saved.")

    torch.save(model.state_dict(), "ppo_gd_advanced.pt")
    print("Training finished.")

if __name__ == "__main__":
    train_ppo()
