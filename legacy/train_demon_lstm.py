import os
import argparse
import time
from collections import deque
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from torch.utils.tensorboard import SummaryWriter

from legacy.env_random import GDRandomEnv
from legacy.env_hf_dataset import GDHFEnv
from legacy.hf_levels import load_hf_indexed_splits

SAVED_DATASET_DIR = r"D:\datasets\gd\gd_dataset"
IDX_CACHE_DIR = r"D:\datasets\gd"


class EMA:
    """Simple exponential moving average tracker."""
    def __init__(self, alpha: float = 0.1):
        self.alpha = float(alpha)
        self.value = None

    def update(self, x: float) -> float:
        x = float(x)
        if self.value is None:
            self.value = x
        else:
            self.value = self.alpha * x + (1.0 - self.alpha) * self.value
        return self.value

    def get(self, default: float = 0.0) -> float:
        return float(self.value) if self.value is not None else float(default)


class WindowStats:
    """Rolling window stats (median/p10/p90)."""
    def __init__(self, maxlen: int = 200):
        self.buf = deque(maxlen=maxlen)

    def add_many(self, xs):
        for x in xs:
            self.buf.append(float(x))

    def summary(self):
        if not self.buf:
            return {"n": 0, "mean": 0.0, "median": 0.0, "p10": 0.0, "p90": 0.0}
        arr = np.asarray(self.buf, dtype=np.float32)
        return {
            "n": int(arr.size),
            "mean": float(arr.mean()),
            "median": float(np.median(arr)),
            "p10": float(np.quantile(arr, 0.10)),
            "p90": float(np.quantile(arr, 0.90)),
        }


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

    def get_states(self, obs, lstm_states):
        x = self.body(obs).unsqueeze(1)
        out, new_lstm_states = self.lstm(x, lstm_states)
        out = out.squeeze(1)
        logits = self.policy_head(out)
        value = self.value_head(out).squeeze(-1)
        return logits, value, new_lstm_states

    def forward_sequence(self, obs_seq, lstm_states):
        x = self.body(obs_seq)
        self.lstm.flatten_parameters()
        out, final_states = self.lstm(x, lstm_states)
        logits = self.policy_head(out)
        values = self.value_head(out).squeeze(-1)
        return logits, values, final_states
    
    
    def forward_sequence_masked(self, obs_seq, done_seq, lstm_states):
        """
        obs_seq:  (B, T, obs_dim)
        done_seq: (B, T) bool, done at time t means episode ended after step t
        lstm_states: (h0, c0) with shape (L, B, H)
        """
        x = self.body(obs_seq)  # (B, T, hidden_dim)
        self.lstm.flatten_parameters()

        h, c = lstm_states
        outs = []
        B, T, _ = x.shape

        for t in range(T):
            # reset BEFORE processing step t if previous step ended episode
            if t > 0:
                m = (~done_seq[:, t-1]).float().view(1, B, 1)  # broadcast to layers
                h = h * m
                c = c * m

            out_t, (h, c) = self.lstm(x[:, t:t+1, :], (h, c))  # (B,1,H)
            outs.append(out_t)

        out = torch.cat(outs, dim=1)  # (B,T,H)
        logits = self.policy_head(out)
        values = self.value_head(out).squeeze(-1)
        return logits, values, (h, c)


def compute_gae_batch(rewards, values, dones, last_values, gamma=0.99, lam=0.95):
    T, N = rewards.shape
    advantages = np.zeros((T, N), dtype=np.float32)
    last_adv = np.zeros(N, dtype=np.float32)
    next_value = last_values.copy()
    for t in reversed(range(T)):
        mask = 1.0 - dones[t].astype(np.float32)
        delta = rewards[t] + gamma * next_value * mask - values[t]
        last_adv = delta + gamma * lam * mask * last_adv
        advantages[t] = last_adv
        next_value = values[t]
    returns = advantages + values
    return advantages, returns


def linear_decay(start, end, frac):
    return start + frac * (end - start)


def train_demon_lstm(use_hf: bool = True, log_every_rollout: int = 1):
    writer = SummaryWriter("runs/demon_mastery_parallel")

    total_timesteps = 500_000_000
    rollout_steps = 2048
    seq_len = 16
    lr_start, lr_end = 3e-4, 5e-5
    entropy_start, entropy_end = 0.02, 0.001
    clip_coef = 0.2
    n_epochs = 4
    n_envs = 16
    eval_interval = 200_000
    target_kl = 0.01
    lr_mult = 1.0
    min_lr_mult = 0.1
    lr_mult_decay = 0.5
    lr_mult_recover = 1.02

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 LSTM MASTER TRAINING on {device}...")

    difficulty_stages = ["easy", "medium", "hard", "extreme"]
    difficulty_idx = 0
    difficulty_wins = 0
    difficulty_target = 100
    
    # -----------------------------
    # Mastery-based curriculum (your requested strategy)
    # -----------------------------
    MASTERY_SET_SIZE = 200              # Fixed set size (too large makes 100% hard).
    MASTERY_PASS_SR = 1.00              # Require 100%.
    MASTERY_COOLDOWN_ROLLOUTS = 10      # Min rollouts between tests.

    # Gate: EMA_SR required to attempt fixed-set evaluation.
    gate_sr = {"easy": 0.80, "medium": 0.70, "hard": 0.60, "extreme": 0.50}
    GATE_SR_BUMP = 0.05                # Gate increment after a failed test.
    GATE_SR_MAX = 1.00

    mastery_sets = {}                  # diff -> list[row_idx]
    mastery_last_rollout = {d: -10**9 for d in difficulty_stages}
    mastery_attempts = {d: 0 for d in difficulty_stages}


    train_ds, val_ds = None, None
    train_idx_by_diff, val_idx_by_diff = {}, {}

    if use_hf:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

        print("👉 Using LOCAL saved dataset (load_from_disk) for train/val & curriculum.")
        train_ds, val_ds, train_idx_by_diff, val_idx_by_diff = load_hf_indexed_splits(
            dataset_path=SAVED_DATASET_DIR,
            cache_dir=IDX_CACHE_DIR,
            local_files_only=True,

            train_frac=0.9,
            seed=42,
            demon_only=False,
            exclude_auto=True,

            max_per_bucket_train=20000,
            max_per_bucket_val=5000,
            max_probe=600000,
        )
    if use_hf:
        rng_mastery = np.random.RandomState(123)  # Fixed seed for consistent sets.
        for d in difficulty_stages:
            idxs = train_idx_by_diff.get(d, [])
            if len(idxs) == 0:
                mastery_sets[d] = []
                continue
            k = min(MASTERY_SET_SIZE, len(idxs))
            mastery_sets[d] = rng_mastery.choice(idxs, size=k, replace=False).tolist()

    current_diff = difficulty_stages[difficulty_idx]
    if use_hf:
        envs = [
            GDHFEnv(
                split="train",
                train_ds=train_ds,
                val_ds=val_ds,
                train_idx_by_diff=train_idx_by_diff,
                val_idx_by_diff=val_idx_by_diff,
                bucket=current_diff,
                seed=42 + i,
                use_hf_geometry=True,
            )
            for i in range(n_envs)
        ]
    else:
        envs = [GDRandomEnv(difficulty=current_diff, seed=42 + i) for i in range(n_envs)]

    if use_hf:
        print(f"[TRAIN] HF geometry enabled? {getattr(envs[0], 'use_hf_geometry', False)}")
        try:
            sizes = {k: len(v) for k, v in train_idx_by_diff.items()}
            print(f"[TRAIN] bucket sizes: {sizes}")
        except Exception:
            pass

    obs = np.stack([env.reset() for env in envs], axis=0)
    obs_dim = obs.shape[1]
    act_dim = 2

    model_path = "ppo_demon_mastery_v3.pt"
    model = RecurrentActorCritic(obs_dim, act_dim, 512, 512, 2).to(device)

    if os.path.exists(model_path):
        print(f"Loading existing model from {model_path} for continued training.")
        try:
            state_dict = torch.load(model_path, map_location=device)
            model.load_state_dict(state_dict)
        except RuntimeError as exc:
            print(f"!!! Checkpoint incompatible, starting fresh. Reason: {exc}")

    optimizer = optim.Adam(model.parameters(), lr=lr_start)

    lstm_h = torch.zeros(2, n_envs, 512).to(device)
    lstm_c = torch.zeros(2, n_envs, 512).to(device)

    global_step = 0
    save_every = 100_000
    last_ckpt_step = -save_every
    success_total = 0

    # --------- logging helpers ----------
    rollout_idx = 0
    ema_success = EMA(alpha=0.10)
    ema_epret = EMA(alpha=0.10)
    ema_eplen = EMA(alpha=0.10)
    ema_kl = EMA(alpha=0.20)
    ema_sps = EMA(alpha=0.20)

    win_ret = WindowStats(maxlen=200)
    win_len = WindowStats(maxlen=200)

    best_eval = -1e9
    best_success_ema = -1e9

    last_decode_total = 0
    last_print_time = time.time()

    def total_decode_failures():
        if not use_hf:
            return 0
        s = 0
        for e in envs:
            s += int(getattr(e, "decode_failures", 0))
        return s

    def evaluate_model(eval_model, device, episodes=3):
        if use_hf:
            eval_env = GDHFEnv(
                split="val",
                train_ds=train_ds,
                val_ds=val_ds,
                train_idx_by_diff=train_idx_by_diff,
                val_idx_by_diff=val_idx_by_diff,
                bucket="extreme",
                seed=999,
                use_hf_geometry=True,
            )
        else:
            eval_env = GDRandomEnv(difficulty="extreme", seed=999)

        returns = []
        for _ in range(episodes):
            obs_eval = eval_env.reset()
            lstm_h_eval = torch.zeros(2, 1, 512).to(device)
            lstm_c_eval = torch.zeros(2, 1, 512).to(device)
            ep_ret = 0.0
            done = False
            steps = 0
            while not done and steps < 6000:
                obs_t = torch.as_tensor(obs_eval, dtype=torch.float32, device=device).unsqueeze(0)
                with torch.no_grad():
                    logits, _, (lstm_h_eval, lstm_c_eval) = eval_model.get_states(
                        obs_t, (lstm_h_eval, lstm_c_eval)
                    )
                    action = torch.argmax(logits, dim=-1)
                obs_eval, reward, done, _ = eval_env.step(int(action.item()))
                ep_ret += reward
                steps += 1
            returns.append(ep_ret)
        return float(np.mean(returns))

    def run_mastery_check(eval_model, device, bucket: str, row_indices, max_steps: int = 10000):
        """Run ONE pass over a fixed set of HF levels (no training)."""
        if (not use_hf) or (row_indices is None) or (len(row_indices) == 0):
            return 0.0, 0.0, 0, 0

        # single-env evaluator
        exam_env = GDHFEnv(
            split="train",
            train_ds=train_ds,
            val_ds=val_ds,
            train_idx_by_diff=train_idx_by_diff,
            val_idx_by_diff=val_idx_by_diff,
            bucket=bucket,
            seed=999,
            use_hf_geometry=True,
        )

        eval_model.eval()
        succ = 0
        rets = []

        for row_idx in row_indices:
            if not hasattr(exam_env, "force_next_row_idx"):
                raise AttributeError("GDHFEnv missing force_next_row_idx(); patch env_hf_dataset.py first.")

            exam_env.force_next_row_idx(row_idx)
            obs = exam_env.reset()

            h = torch.zeros(2, 1, 512, device=device)
            c = torch.zeros(2, 1, 512, device=device)

            done = False
            info = {}
            total_r = 0.0
            steps = 0

            while (not done) and steps < max_steps:
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                with torch.no_grad():
                    logits, _, (h, c) = eval_model.get_states(obs_t, (h, c))
                    action = int(torch.argmax(logits, dim=-1).item())
                obs, r, done, info = exam_env.step(action)
                total_r += float(r)
                steps += 1

            rets.append(total_r)
            if isinstance(info, dict) and info.get("is_success", False):
                succ += 1

        sr = succ / max(1, len(row_indices))
        avg_ret = float(np.mean(rets)) if rets else 0.0
        return sr, avg_ret, succ, len(row_indices)

    
    # init decode counter baseline
    last_decode_total = total_decode_failures()

    while global_step < total_timesteps:
        t_rollout_start = time.time()

        frac = min(1.0, global_step / total_timesteps)
        lr_mult = min(1.0, lr_mult * lr_mult_recover)
        lr = linear_decay(lr_start, lr_end, frac) * lr_mult
        entropy_coef = linear_decay(entropy_start, entropy_end, frac)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        buffer_obs = []
        buffer_act = []
        buffer_logprob = []
        buffer_rew = []
        buffer_done = []
        buffer_val = []
        buffer_h = []
        buffer_c = []

        ep_returns = np.zeros(n_envs, dtype=np.float32)
        ep_lengths = np.zeros(n_envs, dtype=np.int32)
        finished_returns = []
        finished_lengths = []

        ep_success_count = 0
        last_done = np.zeros(n_envs, dtype=bool)

        # optional: track diversity of levels in this rollout (HF only)
        unique_level_ids = set()

        for _ in range(rollout_steps):
            buffer_h.append(lstm_h.detach().cpu().numpy())
            buffer_c.append(lstm_c.detach().cpu().numpy())

            done_mask = torch.as_tensor(last_done, device=device)
            if done_mask.any():
                lstm_h[:, done_mask] = lstm_h[:, done_mask].detach()
                lstm_c[:, done_mask] = lstm_c[:, done_mask].detach()

            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
            with torch.no_grad():
                logits, value, (lstm_h, lstm_c) = model.get_states(obs_t, (lstm_h, lstm_c))
                dist = Categorical(logits=logits)
                action = dist.sample()
                log_prob = dist.log_prob(action)

            next_obs_list = []
            reward_list = []
            done_list = []

            for i, env in enumerate(envs):
                nobs, rew, done, info = env.step(int(action[i].item()))
                ep_returns[i] += rew
                ep_lengths[i] += 1

                if done:
                    finished_returns.append(ep_returns[i])
                    finished_lengths.append(ep_lengths[i])

                    # HF diversity tracking
                    if use_hf:
                        meta = getattr(env, "current_hf_level_meta", None)
                        if isinstance(meta, dict):
                            lid = meta.get("id", meta.get("level_id", None))
                            if lid is not None:
                                unique_level_ids.add(int(lid))

                    ep_returns[i] = 0.0
                    ep_lengths[i] = 0

                    if info.get("is_success", False):
                        ep_success_count += 1
                        difficulty_wins += 1
                        success_total += 1

                    nobs = env.reset()
                    lstm_h[:, i] = 0
                    lstm_c[:, i] = 0

                next_obs_list.append(nobs)
                reward_list.append(rew)
                done_list.append(done)

            next_obs = np.stack(next_obs_list, axis=0)
            dones_np = np.array(done_list, dtype=bool)

            buffer_obs.append(obs.copy())
            buffer_act.append(action.cpu().numpy())
            buffer_logprob.append(log_prob.cpu().numpy())
            buffer_rew.append(np.array(reward_list, dtype=np.float32))
            buffer_done.append(dones_np)
            buffer_val.append(value.cpu().numpy())

            obs = next_obs
            last_done = dones_np
            global_step += n_envs

        # ----- rollout finished -----
        rollout_idx += 1

        buffer_obs = np.stack(buffer_obs, axis=0)
        buffer_act = np.stack(buffer_act, axis=0)
        buffer_logprob = np.stack(buffer_logprob, 0)
        buffer_rew = np.stack(buffer_rew, 0)
        buffer_done = np.stack(buffer_done, 0)
        buffer_val = np.stack(buffer_val, 0)
        buffer_h = np.stack(buffer_h, 0)
        buffer_c = np.stack(buffer_c, 0)

        with torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
            _, last_values, _ = model.get_states(obs_t, (lstm_h, lstm_c))
            last_values = last_values.cpu().numpy()

        advantages, returns = compute_gae_batch(buffer_rew, buffer_val, buffer_done, last_values)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        T = rollout_steps
        assert T % seq_len == 0, "rollout_steps must be divisible by seq_len"
        num_chunks = T // seq_len

        obs_flat = buffer_obs.transpose(1, 0, 2)
        act_flat = buffer_act.transpose(1, 0)
        logprob_flat = buffer_logprob.transpose(1, 0)
        adv_flat = advantages.transpose(1, 0)
        ret_flat = returns.transpose(1, 0)
        h_flat = buffer_h.transpose(2, 0, 1, 3)
        c_flat = buffer_c.transpose(2, 0, 1, 3)
        done_flat = buffer_done.transpose(1, 0)

        obs_seq_list = []
        act_seq_list = []
        logprob_seq_list = []
        adv_seq_list = []
        ret_seq_list = []
        done_seq_list = []
        h0_list = []
        c0_list = []

        for env_idx in range(n_envs):
            for chunk_idx in range(num_chunks):
                start = chunk_idx * seq_len
                end = (chunk_idx + 1) * seq_len

                obs_seq_list.append(obs_flat[env_idx, start:end])
                act_seq_list.append(act_flat[env_idx, start:end])
                logprob_seq_list.append(logprob_flat[env_idx, start:end])
                adv_seq_list.append(adv_flat[env_idx, start:end])
                ret_seq_list.append(ret_flat[env_idx, start:end])
                done_seq_list.append(done_flat[env_idx, start:end])

                h0_list.append(h_flat[env_idx, start])
                c0_list.append(c_flat[env_idx, start])

        b_obs = torch.as_tensor(np.stack(obs_seq_list, axis=0), dtype=torch.float32, device=device)
        b_act = torch.as_tensor(np.stack(act_seq_list, axis=0), dtype=torch.int64, device=device)
        b_logprob = torch.as_tensor(np.stack(logprob_seq_list, axis=0), dtype=torch.float32, device=device)
        b_adv = torch.as_tensor(np.stack(adv_seq_list, axis=0), dtype=torch.float32, device=device)
        b_ret = torch.as_tensor(np.stack(ret_seq_list, axis=0), dtype=torch.float32, device=device)
        b_done = torch.as_tensor(np.stack(done_seq_list, axis=0), dtype=torch.bool, device=device)

        h0 = torch.as_tensor(np.stack(h0_list, axis=1), dtype=torch.float32, device=device)
        c0 = torch.as_tensor(np.stack(c0_list, axis=1), dtype=torch.float32, device=device)

        last_approx_kl = 0.0
        opt_steps = 0
        for _ in range(n_epochs):
            logits, values_pred, _ = model.forward_sequence_masked(b_obs, b_done, (h0, c0))
            dist = Categorical(logits=logits)
            new_logprob = dist.log_prob(b_act)

            new_logprob = new_logprob.flatten()
            old_logprob = b_logprob.flatten()
            approx_kl = (old_logprob - new_logprob).mean().item()
            last_approx_kl = approx_kl
            if approx_kl > target_kl:
                lr_mult = max(min_lr_mult, lr_mult * lr_mult_decay)
                break

            entropy = dist.entropy().mean()
            adv = b_adv.flatten()
            ret = b_ret.flatten()
            val = values_pred.flatten()

            ratio = torch.exp(new_logprob - old_logprob)
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef) * adv

            actor_loss = -torch.min(surr1, surr2).mean()
            critic_loss = 0.5 * ((val - ret) ** 2).mean()
            loss = actor_loss + critic_loss - entropy_coef * entropy

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            opt_steps += 1

        # ---------- metrics ----------
        mean_rew = float(buffer_rew.sum())
        avg_rew_per_step = float(buffer_rew.mean())
        current_diff = difficulty_stages[difficulty_idx]

        episode_count = len(finished_returns)
        if episode_count > 0:
            avg_ep_return = float(np.mean(finished_returns))
            avg_ep_len = float(np.mean(finished_lengths))
            success_rate = float(ep_success_count / episode_count)
        else:
            avg_ep_return = 0.0
            avg_ep_len = 0.0
            success_rate = 0.0

        # rolling windows
        win_ret.add_many(finished_returns)
        win_len.add_many(finished_lengths)
        ret_s = win_ret.summary()
        len_s = win_len.summary()

        # decode failures delta
        decode_total = total_decode_failures()
        decode_delta = int(decode_total - last_decode_total)
        last_decode_total = decode_total

        # speed
        rollout_seconds = max(1e-6, time.time() - t_rollout_start)
        steps_this_rollout = rollout_steps * n_envs
        sps = steps_this_rollout / rollout_seconds

        # EMAs
        ema_sr = ema_success.update(success_rate)
        ema_r = ema_epret.update(avg_ep_return)
        ema_l = ema_eplen.update(avg_ep_len)
        ema_k = ema_kl.update(last_approx_kl)
        ema_speed = ema_sps.update(sps)
        cross_done_frac = float(b_done.any(dim=1).float().mean().item())

        best_success_ema = max(best_success_ema, ema_sr)

        # ---------- tensorboard ----------
        writer.add_scalar("Train/TotalReward", mean_rew, global_step)
        writer.add_scalar("Train/AvgRewardPerStepPerEnv", avg_rew_per_step, global_step)

        writer.add_scalar("Train/EpisodeCount", episode_count, global_step)
        writer.add_scalar("Train/SuccessCount", ep_success_count, global_step)
        writer.add_scalar("Train/SuccessRate", success_rate, global_step)
        writer.add_scalar("Train/SuccessRateEMA", ema_sr, global_step)

        writer.add_scalar("Train/AvgEpisodeReturn", avg_ep_return, global_step)
        writer.add_scalar("Train/AvgEpisodeReturnEMA", ema_r, global_step)

        writer.add_scalar("Train/AvgEpisodeLength", avg_ep_len, global_step)
        writer.add_scalar("Train/AvgEpisodeLengthEMA", ema_l, global_step)

        writer.add_scalar("Train/ApproxKL", last_approx_kl, global_step)
        writer.add_scalar("Train/ApproxKLEMA", ema_k, global_step)

        writer.add_scalar("Train/EntropyCoef", entropy_coef, global_step)
        writer.add_scalar("Train/LR", lr, global_step)
        writer.add_scalar("Train/LRMultiplier", lr_mult, global_step)

        writer.add_scalar("Perf/RolloutSeconds", rollout_seconds, global_step)
        writer.add_scalar("Perf/StepsPerSecond", sps, global_step)
        writer.add_scalar("Perf/StepsPerSecondEMA", ema_speed, global_step)

        if use_hf:
            writer.add_scalar("HF/DecodeFailuresTotal", decode_total, global_step)
            writer.add_scalar("HF/DecodeFailuresDelta", decode_delta, global_step)
            writer.add_scalar("HF/UniqueLevelIdsThisRollout", len(unique_level_ids), global_step)
            # snapshot of bucket size for current difficulty
            try:
                writer.add_scalar("HF/BucketSizeCurrentTrain", len(train_idx_by_diff.get(current_diff, [])), global_step)
            except Exception:
                pass

        writer.add_scalar("Curriculum/DifficultyIdx", difficulty_idx, global_step)
        writer.add_scalar("Curriculum/DifficultyWins", difficulty_wins, global_step)
        writer.add_scalar("Curriculum/TotalSuccesses", success_total, global_step)

        # ---------- console print ----------
        if rollout_idx % log_every_rollout == 0:
            # simple trend arrows vs EMA best
            arrow_sr = "↑" if ema_sr >= best_success_ema - 1e-9 else "→"
            # richer window stats
            now = time.strftime("%H:%M:%S")
            print(
                f"[{now}] Step {global_step} | Diff={current_diff.upper()} | "
                f"SR={success_rate*100:5.1f}% (EMA {ema_sr*100:5.1f}% {arrow_sr}) | "
                f"Succ={ep_success_count:3d}/{episode_count:3d} | "
                f"EpRet mean={avg_ep_return:7.1f} (EMA {ema_r:7.1f}) | "
                f"EpLen mean={avg_ep_len:6.1f} (EMA {ema_l:6.1f}) | "
                f"Ret p10/med/p90={ret_s['p10']:.0f}/{ret_s['median']:.0f}/{ret_s['p90']:.0f} | "
                f"KL={last_approx_kl:7.4f} (EMA {ema_k:7.4f}) | "
                f"SPS={sps:8.0f} (EMA {ema_speed:8.0f}) | "
                f"OptSteps={opt_steps}/{n_epochs} | CrossDone={cross_done_frac*100:5.1f}% | LRm={lr_mult:5.2f}"
            )
            if use_hf:
                print(
                    f"           HF: decode_fail Δ={decode_delta} (total {decode_total}) | "
                    f"unique_levels={len(unique_level_ids)} | "
                    f"bucket_size(train/{current_diff})={len(train_idx_by_diff.get(current_diff, []))}"
                )

        # -----------------------------
        # Mastery-based curriculum graduation (replaces wins>=100)
        # -----------------------------
        if use_hf:
            can_exam = (
                (rollout_idx - mastery_last_rollout[current_diff] >= MASTERY_COOLDOWN_ROLLOUTS)
                and (ema_sr >= gate_sr[current_diff])
            )

            if can_exam:
                mastery_last_rollout[current_diff] = rollout_idx
                mastery_attempts[current_diff] += 1

                row_indices = mastery_sets.get(current_diff, [])
                m_sr, m_avg_ret, m_succ, m_total = run_mastery_check(
                    model, device, bucket=current_diff, row_indices=row_indices
                )

                writer.add_scalar(f"Mastery/{current_diff}_SR", m_sr, global_step)
                writer.add_scalar(f"Mastery/{current_diff}_AvgReturn", m_avg_ret, global_step)

                print(
                    f"[MASTERY] {current_diff.upper()} attempt {mastery_attempts[current_diff]} | "
                    f"gate={gate_sr[current_diff]*100:.0f}% | fixed_SR={m_sr*100:.1f}% "
                    f"({m_succ}/{m_total}) | fixed_avgRet={m_avg_ret:.1f}"
                )

                if m_sr >= MASTERY_PASS_SR - 1e-12:
                    # PASSED: graduate or stop if EXTREME
                    if difficulty_idx < len(difficulty_stages) - 1:
                        old_diff = difficulty_stages[difficulty_idx]
                        difficulty_idx += 1
                        new_diff = difficulty_stages[difficulty_idx]
                        difficulty_wins = 0
                        print(f"\n>>> 🎓 GRADUATED DIFFICULTY {old_diff.upper()} -> {new_diff.upper()} (MASTERY) <<<\n")

                        # rebuild envs for new difficulty
                        if use_hf:
                            envs = [
                                GDHFEnv(
                                    split="train",
                                    train_ds=train_ds,
                                    val_ds=val_ds,
                                    train_idx_by_diff=train_idx_by_diff,
                                    val_idx_by_diff=val_idx_by_diff,
                                    bucket=new_diff,
                                    seed=42 + i,
                                    use_hf_geometry=True,
                                )
                                for i in range(n_envs)
                            ]
                        else:
                            envs = [GDRandomEnv(difficulty=new_diff, seed=100 + i) for i in range(n_envs)]

                        obs = np.stack([env.reset() for env in envs], axis=0)
                        lstm_h = torch.zeros(2, n_envs, 512).to(device)
                        lstm_c = torch.zeros(2, n_envs, 512).to(device)
                        last_decode_total = total_decode_failures()

                        if use_hf:
                            try:
                                sizes = {k: len(v) for k, v in train_idx_by_diff.items()}
                                print(f"[TRAIN] bucket sizes: {sizes}")
                            except Exception:
                                pass
                    else:
                        # EXTREME mastered -> stop training
                        print("\n>>> 🏁 EXTREME MASTERY ACHIEVED (100% fixed set). STOP TRAINING. <<<\n")
                        torch.save(model.state_dict(), model_path)
                        print(f">>> Final Checkpoint Saved to {model_path}")
                        return
                else:
                    # FAILED: raise the gate for next exam
                    gate_sr[current_diff] = min(GATE_SR_MAX, gate_sr[current_diff] + GATE_SR_BUMP)
                    print(
                        f"[MASTERY] failed -> raise gate for {current_diff.upper()} to "
                        f"{gate_sr[current_diff]*100:.0f}%"
                    )


        # checkpoint
        if global_step - last_ckpt_step >= save_every:
            torch.save(model.state_dict(), model_path)
            last_ckpt_step = global_step
            print(f">>> Checkpoint Saved to {model_path}")

        # eval
        if global_step > 0 and global_step % eval_interval < n_envs:
            model.eval()
            eval_ret = evaluate_model(model, device, episodes=3)
            writer.add_scalar("Eval/ExtremeReturn", eval_ret, global_step)
            improved = eval_ret > best_eval + 1e-6
            if improved:
                best_eval = eval_ret
            print(f"[EVAL] Step {global_step} | EXTREME mean return: {eval_ret:.2f} {'(BEST)' if improved else ''}")
            model.train()

    torch.save(model.state_dict(), model_path)
    print(f">>> Final checkpoint saved to {model_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--use_hf", action="store_true",
                        help="Use LOCAL saved dataset (gd_dataset) for train/val split and curriculum.")
    parser.add_argument("--log_every_rollout", type=int, default=1,
                        help="Print one dashboard line every N rollouts (default 1).")
    args = parser.parse_args()
    train_demon_lstm(use_hf=args.use_hf, log_every_rollout=args.log_every_rollout)
