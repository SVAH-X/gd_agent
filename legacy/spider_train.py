import numpy as np
import torch
import torch.optim as optim
from legacy.env_random import GDRandomEnv 
from legacy.train_demon import ActorCritic, compute_gae

class SpiderPracticeEnv(GDRandomEnv):
    """
    Spider bootcamp (fixed)
    - Force Spider mode
    - Keep observation dimension consistent with the main model (key fix)
    """
    def __init__(self):
        super().__init__(difficulty='hard')
        self.base_speed = 10.4
        # Key fix: keep full self.modes list (do not override to ['spider']).
        # Otherwise parent reset fails and network indices mismatch.

    def reset(self):
        # Call base reset (mode becomes cube, which is fine).
        super().reset()
        
        # Force Spider state.
        self.current_mode = 'spider'
        self.gravity_sign = 1.0  # Gravity down.
        self.y = 0.0  # On ground.
        self.vy = 0.0
        self.on_ground = True
        
        # Refresh observation for Spider mode.
        return self._get_obs()

    def _generate_random_level(self):
        """
        Generate Spider-only layouts:
        Ground wall -> must switch to ceiling
        Ceiling wall -> must switch to ground
        """
        objs = []
        cx = 30.0
        
        # Place a Spider portal at the start (visual cue).
        objs.append((2, 10.0, 5, 0, 'spider'))
        
        # Generate 30 training segments (slightly longer).
        for _ in range(30):
            # Wall on ground -> must go to ceiling.
            objs.append((0, cx, 0.0, 4.0, 0))
            
            cx += 15.0 
            
            # Wall on ceiling -> must return to ground.
            # 12 - 8 = 4 (wall height).
            objs.append((0, cx, 8.0, 4.0, 0))
            
            cx += 15.0
            
        self.level_length = cx
        return sorted(objs, key=lambda o: o[1])

def train_spider_only():
    # Spider training config.
    total_timesteps = 1_000_000 
    rollout_steps = 2048
    lr = 3e-4
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🕷️ SPIDER SPECIALIST TRAINING on {device}...")

    env = SpiderPracticeEnv()
    
    # Reset fetches the correct 17-dim obs.
    obs = env.reset()
    obs_dim = obs.shape[0]
    act_dim = 2
    
    print(f"Obs Dim: {obs_dim} (Should be 17)")
    
    model = ActorCritic(obs_dim, act_dim, hidden_dim=256).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # Try loading the previous generalist model.
    try:
        # Prefer demon nightly; otherwise start from scratch.
        state_dict = torch.load("ppo_demon_nightly.pt", map_location=device)
        model.load_state_dict(state_dict)
        print(">>> Loaded existing brain (Demon Nightly). Tuning for SPIDER...")
    except:
        print(">>> No existing brain found. Training SPIDER from scratch.")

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
            if done: obs = env.reset()

        # PPO Update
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
        for _ in range(10):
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
                optimizer.zero_grad(); loss.backward(); optimizer.step()

        mean_rew = np.sum(buffer_rew)
        print(f"Step {global_step} | Spider Reward: {mean_rew:.1f}")

        if global_step % 20000 < rollout_steps:
            torch.save(model.state_dict(), "ppo_spider_expert.pt")
            print(">>> Saved: ppo_spider_expert.pt")

if __name__ == "__main__":
    train_spider_only()



    
