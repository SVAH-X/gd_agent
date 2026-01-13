import numpy as np
import torch
import torch.optim as optim
from legacy.env import GDAdvancedEnv
from legacy.train_ppo import ActorCritic, compute_gae

# Create a specialist training environment.
class BallPracticeEnv(GDAdvancedEnv):
    def __init__(self):
        super().__init__()
        # Ball mode starts around 450m; move to 460m for safety.
        self.START_X = 460.0 
        self.START_MODE = 'ball'

    def reset(self):
        super().reset()
        
        # Force teleport to Ball segment start.
        self.x = self.START_X
        self.current_mode = self.START_MODE
        
        # Physics guard: lift slightly to avoid spawning below ground.
        self.y = 0.1          
        self.vy = 0.0         
        self.gravity_sign = 1.0 
        
        # Let gravity settle to ground to avoid spawn physics conflicts.
        self.on_ground = False 
        
        self.last_action = 0
        return self._get_obs()

def train_ball_only():
    # Hyperparameters.
    total_timesteps = 1000000  # Train longer to master Ball.
    rollout_steps = 2048
    lr = 1e-4 
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Ball Specialist on {device}")

    # Use specialist environment.
    env = BallPracticeEnv()
    
    obs = env.reset()
    obs_dim = obs.shape[0]
    act_dim = 2
    
    model = ActorCritic(obs_dim, act_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # Load the base model (Cube/Ship) to learn Ball.
    model_path = "ppo_gd_advanced.pt"
    try:
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict)
        print(f">>> Base model loaded: {model_path}")
        print(">>> Starting Ball mode specialist training...")
    except FileNotFoundError:
        print(">>> Warning: base model not found. Training from scratch (slow).")

    global_step = 0
    
    while global_step < total_timesteps:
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
        
        # PPO Update logic
        buffer_obs = torch.tensor(np.array(buffer_obs), dtype=torch.float32, device=device)
        buffer_act = torch.tensor(np.array(buffer_act), device=device)
        buffer_logprob = torch.tensor(np.array(buffer_logprob), dtype=torch.float32, device=device)
        buffer_val = np.array(buffer_val)
        buffer_rew = np.array(buffer_rew)
        buffer_done = np.array(buffer_done)
        
        advantages, returns = compute_gae(buffer_rew, buffer_val, buffer_done)
        advantages = torch.tensor(advantages, dtype=torch.float32, device=device)
        returns = torch.tensor(returns, dtype=torch.float32, device=device)
        
        idxs = np.arange(buffer_obs.size(0))
        for _ in range(10): # epochs
            np.random.shuffle(idxs)
            for start in range(0, len(idxs), 64):
                end = start + 64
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
                surr2 = torch.clamp(ratio, 0.8, 1.2) * b_adv
                
                loss = -torch.min(surr1, surr2).mean() + 0.5 * ((model.v(b_obs) - b_ret) ** 2).mean() - 0.01 * entropy
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        mean_rew = np.sum(buffer_rew)
        print(f"Step {global_step} | Ball Sector Reward: {mean_rew:.1f}")
        
        # Save on each 20,000-step boundary.
        if global_step % 20480 == 0:  # 2048 * 10 = 20480
            torch.save(model.state_dict(), "ppo_gd_ball_expert.pt")
            print(">>> Model Saved: ppo_gd_ball_expert.pt")

    torch.save(model.state_dict(), "ppo_gd_ball_expert.pt")
    print("Specialist training finished.")

if __name__ == "__main__":
    train_ball_only()

    
