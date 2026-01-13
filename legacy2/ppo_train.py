import os
import time
import ctypes
import json
from collections import deque
from dataclasses import dataclass
from typing import Dict, Any, Tuple

import torch
import torch.nn.functional as F
from torch.optim import Adam

torch.backends.cudnn.benchmark = True

# IMPORTANT: use env_mod.py (your baseline env, patched)
from env_mod import GeometryDashEnv, GDEConfig
from ac_lstm import ActorCriticCNNLSTM


def _vk_pressed(vk: int) -> bool:
    return (ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000) != 0

def _vk_event(vk: int) -> bool:
    return (ctypes.windll.user32.GetAsyncKeyState(vk) & 0x0001) != 0


@dataclass
class PPOConfig:
    total_steps: int = 2_000_000
    rollout_steps: int = 256
    bptt_steps: int = 8
    seq_len: int = 32
    gamma: float = 0.99
    gae_lambda: float = 0.95

    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    lr: float = 1.25e-4

    update_epochs: int = 1
    minibatch_size: int = 4
    max_grad_norm: float = 0.5

    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # hotkeys
    pause_vk: int = 0x78   # F9
    save_vk: int = 0x79    # F10
    debounce_sec: float = 0.35

    out_dir: str = "checkpoints"
    run_name: str = "ppo_gd"
    il_ckpt: str = r"D:\gd_agent\il_runs\il_bc_aug_medium\best.pt"
    lstm_hidden: int = 128
    save_interval_steps: int = 20_000
    best_ma_window: int = 50
    roi_config_path: str = "gd_roi_config.json"
    human_toggle_vk: int = 0x14  # Caps Lock (toggle override); set 0 to disable
    human_toggle_debounce_sec: float = 0.25
    human_action_vk: int = 0x26    # Up Arrow
    human_loss_coef: float = 0.2


class RolloutBuffer:
    def __init__(self, T: int, obs_shape: Tuple[int, ...], device: str, hidden_size: int):
        self.T = T
        self.device = device
        self.obs = torch.zeros((T,) + obs_shape, dtype=torch.uint8, device=device)
        self.actions = torch.zeros((T,), dtype=torch.int64, device=device)
        self.human = torch.zeros((T,), dtype=torch.float32, device=device)
        self.logp = torch.zeros((T,), dtype=torch.float32, device=device)
        self.rew = torch.zeros((T,), dtype=torch.float32, device=device)
        self.done = torch.zeros((T,), dtype=torch.float32, device=device)
        self.val = torch.zeros((T,), dtype=torch.float32, device=device)
        self.adv = torch.zeros((T,), dtype=torch.float32, device=device)
        self.ret = torch.zeros((T,), dtype=torch.float32, device=device)
        self.h0 = torch.zeros((T, hidden_size), dtype=torch.float32, device=device)
        self.c0 = torch.zeros((T, hidden_size), dtype=torch.float32, device=device)
        self.ptr = 0

    def add(self, obs, action, human, logp, rew, done, val, h0, c0):
        i = self.ptr
        self.obs[i].copy_(obs)
        self.actions[i] = action
        self.human[i] = human
        self.logp[i] = logp
        self.rew[i] = rew
        self.done[i] = done
        self.val[i] = val
        self.h0[i].copy_(h0)
        self.c0[i].copy_(c0)
        self.ptr += 1

    def compute_gae(self, last_val: torch.Tensor, gamma: float, lam: float):
        n = self.ptr
        gae = 0.0
        for t in reversed(range(n)):
            nonterminal = 1.0 - self.done[t]
            next_val = last_val if t == n - 1 else self.val[t + 1]
            delta = self.rew[t] + gamma * next_val * nonterminal - self.val[t]
            gae = delta + gamma * lam * nonterminal * gae
            self.adv[t] = gae
        self.ret = self.adv + self.val

    def minibatches(self, chunk_len: int, mb_size: int):
        n = self.ptr
        if chunk_len > n:
            raise ValueError("chunk_len is larger than rollout buffer length")

        done_cpu = self.done[:n].detach().cpu().numpy()
        starts_list = []
        start = 0
        for t in range(n):
            if done_cpu[t] > 0.5:
                end = t + 1
                for s in range(start, end - chunk_len + 1, chunk_len):
                    starts_list.append(s)
                start = t + 1
        if start < n:
            end = n - 1
            for s in range(start, end - chunk_len + 1, chunk_len):
                starts_list.append(s)

        if not starts_list:
            raise ValueError("no valid chunks found for minibatches")

        starts_all = torch.tensor(starts_list, device=self.device, dtype=torch.int64)
        perm = starts_all[torch.randperm(starts_all.numel(), device=self.device)]
        steps = torch.arange(chunk_len, device=self.device).unsqueeze(0)

        obs = self.obs[:n]
        actions = self.actions[:n]
        human = self.human[:n]
        logp = self.logp[:n]
        adv = self.adv[:n]
        ret = self.ret[:n]
        done = self.done[:n]
        h0 = self.h0[:n]
        c0 = self.c0[:n]

        for s in range(0, perm.numel(), mb_size):
            starts = perm[s:s + mb_size]
            t_idx = starts.unsqueeze(1) + steps
            yield (
                obs[t_idx],
                actions[t_idx],
                human[t_idx],
                logp[t_idx],
                adv[t_idx],
                ret[t_idx],
                done[t_idx],
                h0[starts],
                c0[starts],
            )


def save_ckpt(path: str, model, opt, step: int, extra: Dict[str, Any]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"step": step, "model": model.state_dict(), "opt": opt.state_dict(), "extra": extra}, path)

def infer_il_lstm_hidden(ckpt_path: str) -> int:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    sd = ckpt.get("model", ckpt)
    if any(k.startswith("module.") for k in sd.keys()):
        sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    w = sd.get("lstm.weight_ih_l0")
    if w is None:
        raise RuntimeError("IL checkpoint missing lstm.weight_ih_l0")
    if w.shape[0] % 4 != 0:
        raise RuntimeError("Unexpected LSTM weight_ih_l0 shape")
    return int(w.shape[0] // 4)

def load_il_weights(model, ckpt_path: str):
    if not ckpt_path or not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"IL checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    sd = ckpt.get("model", ckpt)
    if any(k.startswith("module.") for k in sd.keys()):
        sd = {k.replace("module.", "", 1): v for k, v in sd.items()}

    enc_sd = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
    lstm_sd = {k[len("lstm."):]: v for k, v in sd.items() if k.startswith("lstm.")}
    head_w = sd.get("head.weight")
    head_b = sd.get("head.bias")

    if not enc_sd or not lstm_sd:
        raise RuntimeError("IL checkpoint missing encoder/lstm weights")

    model.encoder.load_state_dict(enc_sd, strict=True)
    model.lstm.load_state_dict(lstm_sd, strict=True)

    if head_w is None or head_b is None:
        raise RuntimeError("IL checkpoint missing head weights (head.weight/head.bias)")

    if head_w.shape[0] != 1 or head_b.shape[0] != 1:
        raise RuntimeError("IL head shape mismatch (expected 1-logit head)")

    # Map IL 1-logit head to 2-logit categorical head: [-z/2, +z/2]
    with torch.no_grad():
        w = head_w.squeeze(0).to(model.pi_head.weight.device)
        b = head_b.squeeze(0).to(model.pi_head.bias.device)
        model.pi_head.weight[0].copy_(-0.5 * w)
        model.pi_head.weight[1].copy_(0.5 * w)
        model.pi_head.bias[0].copy_(-0.5 * b)
        model.pi_head.bias[1].copy_(0.5 * b)

    print(f"[IL] loaded encoder+lstm+policy head from {ckpt_path}")

def load_roi_config(path: str):
    if not path or not os.path.exists(path):
        return None, None
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    game_roi = cfg.get("game_roi")
    input_roi = cfg.get("input_roi")
    if not game_roi or not input_roi:
        return None, None

    gx, gy, gw, gh = [int(v) for v in game_roi]
    ix, iy, iw, ih = [int(v) for v in input_roi]
    region = (gx, gy, gw, gh)
    input_roi_rel = (ix - gx, iy - gy, iw, ih)
    return region, input_roi_rel


def main():
    cfg = PPOConfig()
    os.makedirs(cfg.out_dir, exist_ok=True)

    cfg_env = GDEConfig()
    cfg_env.seq_len = cfg.seq_len
    cfg_env.paused_by_default = False   # Disable F8 pause during training.
    cfg_env.terminal_save.enabled = False
    cfg_env.resize_hw = (216, 384)
    cfg_env.progress.stall_frames = 11
    cfg_env.progress.stall_sec = 1.2
    cfg_env.progress.min_step_interval = 0.012

    region, input_roi = load_roi_config(cfg.roi_config_path)
    if region is not None and input_roi is not None:
        cfg_env.screen.region = region
        cfg_env.screen.input_roi = input_roi
        print(f"[roi] region={region} input_roi={input_roi}")
    else:
        print(f"[roi] no valid config at {cfg.roi_config_path}; using full frame")

    env = GeometryDashEnv(cfg_env)
    obs = env.reset()
    obs_shape = obs.shape  # (T,H,W,C)

    if cfg.il_ckpt:
        il_hidden = infer_il_lstm_hidden(cfg.il_ckpt)
        if il_hidden != cfg.lstm_hidden:
            print(
                f"[IL] ckpt hidden={il_hidden} != cfg.lstm_hidden={cfg.lstm_hidden}; "
                f"override to {il_hidden} to load weights"
            )
            cfg.lstm_hidden = il_hidden

    model = ActorCriticCNNLSTM(hidden=cfg.lstm_hidden).to(cfg.device)
    opt = Adam(model.parameters(), lr=cfg.lr, eps=1e-5)
    amp_device = "cuda" if cfg.device == "cuda" else "cpu"
    scaler = torch.amp.GradScaler(amp_device, enabled=(cfg.device == "cuda"))
    if cfg.il_ckpt:
        load_il_weights(model, cfg.il_ckpt)

    print(
        f"[init] obs_shape={obs_shape} seq_len={cfg.seq_len} "
        f"bptt={cfg.bptt_steps} mb={cfg.minibatch_size} "
        f"save_interval={cfg.save_interval_steps}"
    )

    paused = True
    print("[START] training is PAUSED. Press F9 to start/resume.")
    last_toggle = 0.0
    last_save = 0.0
    global_step = 0
    human_override_mode = False
    last_human_toggle = 0.0
    hxs = model.init_hidden(1, torch.device(cfg.device))

    episode = 0
    ep_ret = 0.0
    ep_len = 0
    ep_act_ones = 0
    ep_act_count = 0
    ep_human_steps = 0
    ep_press_edges = 0
    stats = {"episodes": 0, "death": 0, "complete": 0}
    ma_returns = deque(maxlen=cfg.best_ma_window)
    best_ma = float("-inf")

    while global_step < cfg.total_steps:
        now = time.time()
        if _vk_pressed(cfg.save_vk) and (now - last_save) > cfg.debounce_sec:
            last_save = now
            path = os.path.join(cfg.out_dir, f"{cfg.run_name}_step{global_step}.pt")
            save_ckpt(path, model, opt, global_step, {"stats": stats})
            print(f"[F10] saved {path}")

        if (
            cfg.human_toggle_vk != 0
            and _vk_event(cfg.human_toggle_vk)
            and (now - last_human_toggle) > cfg.human_toggle_debounce_sec
        ):
            human_override_mode = not human_override_mode
            last_human_toggle = now
            print(f"[CAPS] human_override={human_override_mode}")

        if paused:
            if _vk_event(cfg.pause_vk) and (now - last_toggle) > cfg.debounce_sec:
                paused = False
                last_toggle = now
                print(f"[F9] paused={paused}")
            if paused:
                time.sleep(0.05)
                continue

        buf = RolloutBuffer(cfg.rollout_steps, obs_shape, cfg.device, model.hidden_size)
        paused_rollout = False
        print(f"[rollout] start step={global_step}")
        act_ones = 0
        act_count = 0
        step_window_start = time.perf_counter()
        step_window_count = 0

        for t in range(cfg.rollout_steps):
            now = time.time()
            if _vk_event(cfg.pause_vk) and (now - last_toggle) > cfg.debounce_sec:
                paused = not paused
                last_toggle = now
                print(f"[F9] paused={paused}")

            if (
                cfg.human_toggle_vk != 0
                and _vk_event(cfg.human_toggle_vk)
                and (now - last_human_toggle) > cfg.human_toggle_debounce_sec
            ):
                human_override_mode = not human_override_mode
                last_human_toggle = now
                print(f"[CAPS] human_override={human_override_mode}")

            if _vk_pressed(cfg.save_vk) and (now - last_save) > cfg.debounce_sec:
                last_save = now
                path = os.path.join(cfg.out_dir, f"{cfg.run_name}_step{global_step}.pt")
                save_ckpt(path, model, opt, global_step, {"stats": stats})
                print(f"[F10] saved {path}")

            if paused:
                paused_rollout = True
                break

            human_override = human_override_mode
            human_action = int(_vk_pressed(cfg.human_action_vk)) if human_override else 0

            obs_t = torch.from_numpy(obs).to(cfg.device).unsqueeze(0)  # (1,L,H,W,C)
            with torch.no_grad():
                h0, c0 = hxs
                logits, v, hxs = model.forward(obs_t, hxs=hxs)
                dist = torch.distributions.Categorical(logits=logits, validate_args=False)
                if human_override:
                    a = torch.tensor([human_action], device=logits.device, dtype=torch.int64)
                else:
                    a = dist.sample()
                logp = dist.log_prob(a)

            next_obs, r, done, info = env.step(int(a.item()))
            ep_press_edges += int(info.get("press_edge", 0))
            buf.add(
                obs_t.squeeze(0),
                int(a.item()),
                float(human_override),
                float(logp.item()),
                float(r),
                float(done),
                float(v.item()),
                h0.squeeze(0).squeeze(0),
                c0.squeeze(0).squeeze(0),
            )

            ep_ret += float(r)
            ep_len += 1
            global_step += 1
            act_ones += int(a.item())
            act_count += 1
            ep_act_ones += int(a.item())
            ep_act_count += 1
            step_window_count += 1
            if human_override:
                ep_human_steps += 1
            if global_step % 200 == 0:
                rate = act_ones / max(1, act_count)
                elapsed = time.perf_counter() - step_window_start
                fps = step_window_count / max(elapsed, 1e-6)
                print(
                    f"[step {global_step}] action={int(a.item())} "
                    f"jump_rate={rate:.3f} logp={float(logp.item()):.3f} "
                    f"v={float(v.item()):.3f} fps={fps:.1f}"
                )
                act_ones = 0
                act_count = 0
                step_window_start = time.perf_counter()
                step_window_count = 0
            obs = next_obs

            if done:
                episode += 1
                stats["episodes"] += 1
                term = info.get("terminal")
                if term in stats:
                    stats[term] += 1
                ep_jump_rate = ep_act_ones / max(1, ep_act_count)
                ep_human_rate = ep_human_steps / max(1, ep_len)
                ep_press_rate = ep_press_edges / max(1, ep_len)
                print(
                    f"ep={episode} len={ep_len} ret={ep_ret:.3f} "
                    f"terminal={term} step={global_step} jump_rate={ep_jump_rate:.3f} "
                    f"human_rate={ep_human_rate:.3f} press_edge_rate={ep_press_rate:.3f}"
                )
                ma_returns.append(ep_ret)
                ma_ret = sum(ma_returns) / max(1, len(ma_returns))
                if ma_ret > best_ma:
                    best_ma = ma_ret
                    path = os.path.join(cfg.out_dir, f"{cfg.run_name}_best.pt")
                    save_ckpt(path, model, opt, global_step, {"stats": stats, "best_ma": best_ma})
                    print(f"[best] {path} (ma_ret={ma_ret:.3f})")
                ep_ret = 0.0
                ep_len = 0
                ep_act_ones = 0
                ep_act_count = 0
                ep_human_steps = 0
                ep_press_edges = 0
                hxs = model.init_hidden(1, torch.device(cfg.device))
                obs = env.reset()  # reset() handles wait + SPACE restart

            if global_step >= cfg.total_steps:
                break

        if paused_rollout:
            print(f"[rollout] paused at step={global_step}")
            time.sleep(0.05)
            continue

        print(f"[rollout] end ptr={buf.ptr} step={global_step}")
        env.release_action()

        # bootstrap value
        obs_t = torch.from_numpy(obs).to(cfg.device).unsqueeze(0)
        with torch.no_grad():
            logits, value, _ = model.forward(obs_t, hxs=hxs)
        last_v = value.squeeze(0)

        buf.compute_gae(last_v, cfg.gamma, cfg.gae_lambda)
        adv = buf.adv[:buf.ptr]
        mask = 1.0 - buf.human[:buf.ptr]
        mask_sum = float(mask.sum().item())
        if mask_sum > 0.0:
            adv_mean = (adv * mask).sum() / mask_sum
            adv_var = ((adv - adv_mean).pow(2) * mask).sum() / mask_sum
            adv_std = torch.sqrt(adv_var + 1e-8)
            buf.adv[:buf.ptr] = (adv - adv_mean) / adv_std
        else:
            buf.adv[:buf.ptr] = 0.0

        if buf.ptr < cfg.bptt_steps:
            continue

        print(f"[update] start ptr={buf.ptr} step={global_step}")
        for _ in range(cfg.update_epochs):
            for mb_obs, mb_act, mb_human, mb_logp_old, mb_adv, mb_ret, mb_done, mb_h0, mb_c0 in buf.minibatches(
                cfg.bptt_steps, cfg.minibatch_size
            ):
                reset_mask = torch.zeros_like(mb_done)
                reset_mask[:, 1:] = mb_done[:, :-1]
                h0 = mb_h0.unsqueeze(0)
                c0 = mb_c0.unsqueeze(0)

                with torch.amp.autocast(device_type=amp_device, enabled=(cfg.device == "cuda")):
                    logits, v, _ = model.forward(mb_obs, hxs=(h0, c0), reset_mask=reset_mask)
                    dist = torch.distributions.Categorical(logits=logits)
                    logp = dist.log_prob(mb_act)
                    entropy = dist.entropy()

                    ratio = torch.exp(logp - mb_logp_old)
                    surr1 = ratio * mb_adv
                    surr2 = torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * mb_adv
                    mask = 1.0 - mb_human
                    mask_sum = float(mask.sum().item())
                    if mask_sum > 0.0:
                        pi_loss = -(torch.min(surr1, surr2) * mask).sum() / mask_sum
                        v_loss = 0.5 * ((mb_ret - v).pow(2) * mask).sum() / mask_sum
                        entropy = (entropy * mask).sum() / mask_sum
                    else:
                        pi_loss = torch.tensor(0.0, device=logits.device)
                        v_loss = torch.tensor(0.0, device=logits.device)
                        entropy = torch.tensor(0.0, device=logits.device)

                    human_sum = float(mb_human.sum().item())
                    if human_sum > 0.0:
                        ce = F.cross_entropy(
                            logits.view(-1, logits.shape[-1]),
                            mb_act.view(-1),
                            reduction="none",
                        ).view_as(mb_human)
                        human_loss = (ce * mb_human).sum() / human_sum
                    else:
                        human_loss = torch.tensor(0.0, device=logits.device)

                    loss = (
                        pi_loss
                        + cfg.vf_coef * v_loss
                        - cfg.ent_coef * entropy
                        + cfg.human_loss_coef * human_loss
                    )

                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                scaler.step(opt)
                scaler.update()
        print(f"[update] done step={global_step}")

        if global_step % cfg.save_interval_steps < cfg.rollout_steps:
            path = os.path.join(cfg.out_dir, f"{cfg.run_name}_latest.pt")
            save_ckpt(path, model, opt, global_step, {"stats": stats})
            print(f"[autosave] {path} (step={global_step})")

    path = os.path.join(cfg.out_dir, f"{cfg.run_name}_final_step{global_step}.pt")
    save_ckpt(path, model, opt, global_step, {"stats": stats})
    print(f"[done] saved {path}")


if __name__ == "__main__":
    main()
