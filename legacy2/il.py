import os
import random
from glob import glob
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import csv
from torch.utils.data import IterableDataset, Dataset, DataLoader

# -----------------------------
# Visual augmentation (optional)
# -----------------------------
@dataclass
class AugConfig:
    level: str = "none"   # none|light|medium|strong
    prob: float = 0.8     # probability to apply per sequence (train only)

# Cached blur kernels per (device,dtype)
_BLUR_KERNEL_CACHE = {}

def _get_blur_kernel(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (str(device), str(dtype))
    k = _BLUR_KERNEL_CACHE.get(key, None)
    if k is None:
        base = torch.tensor([[1.0, 2.0, 1.0],
                             [2.0, 4.0, 2.0],
                             [1.0, 2.0, 1.0]], device=device, dtype=dtype)
        base = base / base.sum()
        k = base.view(1, 1, 3, 3).repeat(3, 1, 1, 1)  # (3,1,3,3) for depthwise conv
        _BLUR_KERNEL_CACHE[key] = k
    return k

def _depthwise_blur(x: torch.Tensor) -> torch.Tensor:
    # x: (N,3,H,W)
    k = _get_blur_kernel(x.device, x.dtype)
    return F.conv2d(x, k, padding=1, groups=3)

def make_aug_config(level: str, prob: float) -> Optional[AugConfig]:
    level = (level or "none").lower()
    if level == "none":
        return None
    return AugConfig(level=level, prob=float(max(0.0, min(1.0, prob))))

def apply_visual_augmentation(x: torch.Tensor, cfg: AugConfig) -> torch.Tensor:
    """
    Medium/Strong visual augmentation for custom levels with heavy effects.
    - Applies the SAME parameters to all frames in the sequence (important for LSTM stability).
    - x: (B,L,3,H,W) float in [0,1], channels are BGR (from your recorder).
    """
    if cfg is None or cfg.level == "none":
        return x

    B, L, C, H, W = x.shape
    device = x.device
    dtype = x.dtype

    # intensity presets (tuned for GD; keep geometry intact)
    if cfg.level == "light":
        brightness = 0.06
        contrast = 0.10
        saturation = 0.12
        gamma = 0.10
        ch_gain = 0.05
        ch_bias = 0.02
        noise_std = 0.010
        blur_prob = 0.10
    elif cfg.level == "medium":
        brightness = 0.10
        contrast = 0.15
        saturation = 0.20
        gamma = 0.15
        ch_gain = 0.08
        ch_bias = 0.04
        noise_std = 0.020
        blur_prob = 0.15
    else:  # strong
        brightness = 0.14
        contrast = 0.22
        saturation = 0.28
        gamma = 0.22
        ch_gain = 0.10
        ch_bias = 0.05
        noise_std = 0.028
        blur_prob = 0.20

    # Decide which sequences to augment
    if cfg.prob >= 1.0:
        apply = torch.ones((B, 1, 1, 1, 1), device=device, dtype=dtype)
    else:
        apply = (torch.rand((B, 1, 1, 1, 1), device=device) < cfg.prob).to(dtype)

    # Brightness: add delta
    b = (torch.rand((B, 1, 1, 1, 1), device=device, dtype=dtype) * 2 - 1) * brightness
    x = x + apply * b

    # Contrast: scale around per-sequence mean
    c = 1.0 + (torch.rand((B, 1, 1, 1, 1), device=device, dtype=dtype) * 2 - 1) * (contrast * apply)
    mean = x.mean(dim=(2, 3, 4), keepdim=True)
    x = (x - mean) * c + mean

    # Saturation: blend with grayscale (BGR weights!)
    s = 1.0 + (torch.rand((B, 1, 1, 1, 1), device=device, dtype=dtype) * 2 - 1) * (saturation * apply)
    gray = (x[:, :, 0:1] * 0.1140 + x[:, :, 1:2] * 0.5870 + x[:, :, 2:3] * 0.2989)
    x = x * s + gray * (1.0 - s)

    # Gamma: x ** gamma
    g = 1.0 + (torch.rand((B, 1, 1, 1, 1), device=device, dtype=dtype) * 2 - 1) * (gamma * apply)
    x = x.clamp(0.0, 1.0).pow(g)

    # Small per-channel gain/bias (helps against color filters)
    gain = 1.0 + (torch.rand((B, 1, 3, 1, 1), device=device, dtype=dtype) * 2 - 1) * (ch_gain * apply)
    bias = (torch.rand((B, 1, 3, 1, 1), device=device, dtype=dtype) * 2 - 1) * (ch_bias * apply)
    x = x * gain + bias

    # Additive gaussian noise (sequence-wise on/off)
    if noise_std > 0:
        noise = torch.randn_like(x) * (noise_std * apply)
        x = x + noise

    # Occasional slight blur (sequence-wise)
    if blur_prob > 0:
        blur_apply = (torch.rand((B, 1, 1, 1, 1), device=device) < blur_prob).to(dtype) * apply
        if blur_apply.sum().item() > 0:
            y = _depthwise_blur(x.reshape(B * L, C, H, W)).reshape(B, L, C, H, W)
            x = y * blur_apply + x * (1.0 - blur_apply)

    return x.clamp(0.0, 1.0)


def resize_sequence(x: torch.Tensor, out_h: int, out_w: int) -> torch.Tensor:
    if out_h <= 0 or out_w <= 0:
        return x
    if x.shape[-2:] == (out_h, out_w):
        return x
    b, l, c, h, w = x.shape
    x = x.view(b * l, c, h, w)
    x = F.interpolate(x, size=(out_h, out_w), mode="bilinear", align_corners=False)
    return x.view(b, l, c, out_h, out_w)



# -----------------------------
# Episode metadata (cheap scan)
# -----------------------------
@dataclass
class EpisodeMeta:
    path: str
    T: int
    success: int
    T_gameplay: int
    death_w_start: Optional[int] = None
    death_w_end: Optional[int] = None

    @property
    def has_death_window(self) -> bool:
        return (self.death_w_start is not None) and (self.death_w_end is not None) and (self.death_w_end > self.death_w_start)


def _safe_int(x) -> int:
    # np scalars / 0-d arrays / python int
    try:
        if hasattr(x, "item"):
            return int(x.item())
        return int(x)
    except Exception:
        return int(np.asarray(x).reshape(-1)[0])


def scan_episodes(demo_dir: str, use_attempt_rise_as_end: bool = True) -> List[EpisodeMeta]:
    # New format: demo_dir/ep_000141/{frames.npy, actions.npy, ts.npy, meta.npz}
    ep_dirs = sorted(glob(os.path.join(demo_dir, "ep_*")))
    metas: List[EpisodeMeta] = []

    for ed in ep_dirs:
        actions_path = os.path.join(ed, "actions.npy")
        meta_path = os.path.join(ed, "meta.npz")
        if not os.path.exists(actions_path) or not os.path.exists(meta_path):
            continue

        actions = np.load(actions_path, mmap_mode="r")
        T = int(actions.shape[0])

        meta = np.load(meta_path, allow_pickle=False)
        success = _safe_int(meta.get("success", 0))

        T_gameplay = T
        if use_attempt_rise_as_end and ("attempt_rise_idx_est" in meta.files):
            ar = _safe_int(meta["attempt_rise_idx_est"])
            T_gameplay = max(0, min(T, ar))

        death_w_start = None
        death_w_end = None
        if ("death_w_start" in meta.files) and ("death_w_end" in meta.files):
            death_w_start = _safe_int(meta["death_w_start"])
            death_w_end = _safe_int(meta["death_w_end"])

        # store path as episode dir (not npz)
        metas.append(EpisodeMeta(
            path=ed,
            T=T,
            success=success,
            T_gameplay=T_gameplay,
            death_w_start=death_w_start,
            death_w_end=death_w_end,
        ))

    metas = [m for m in metas if m.T_gameplay > 1]
    return metas



def split_train_val(metas: List[EpisodeMeta], val_ratio: float, seed: int) -> Tuple[List[EpisodeMeta], List[EpisodeMeta]]:
    rng = random.Random(seed)
    metas = metas.copy()
    rng.shuffle(metas)
    n_val = int(round(len(metas) * val_ratio))
    val = metas[:n_val]
    train = metas[n_val:]
    return train, val


def build_fixed_windows(metas: List[EpisodeMeta], seq_len: int, n_samples: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    items = []
    lengths = np.array([m.T_gameplay for m in metas], dtype=np.float64)
    probs = lengths / lengths.sum()
    for _ in range(n_samples):
        m = metas[int(rng.choice(len(metas), p=probs))]
        T_play = m.T_gameplay
        max_t0 = T_play - seq_len
        if max_t0 <= 0:
            continue
        t0 = int(rng.integers(0, max_t0))
        items.append((m.path, t0))
    return items


# -----------------------------
# Iterable dataset: random windows + temporal jitter
# -----------------------------
class RandomWindowDataset(IterableDataset):
    def __init__(
        self,
        metas: List[EpisodeMeta],
        seq_len: int,
        samples_per_epoch: int,
        episode_reuse: int = 64,
        temporal_jitter: int = 0,
        jitter_prob: float = 0.0,
        death_alpha: float = 0.0,
        death_power: float = 2.0,
        max_death_weight: float = 5.0,
        label_lookahead: int = 1,
        seed: int = 0,
    ):
        super().__init__()
        self.metas = [m for m in metas if m.T_gameplay >= seq_len + 1]
        self.seq_len = seq_len
        self.samples_per_epoch = samples_per_epoch
        self.episode_reuse = int(max(1, episode_reuse))
        self.temporal_jitter = int(max(0, temporal_jitter))
        self.jitter_prob = float(max(0.0, min(1.0, jitter_prob)))
        self.death_alpha = float(max(0.0, death_alpha))
        self.death_power = float(max(0.1, death_power))
        self.max_death_weight = float(max(1.0, max_death_weight))
        self.label_lookahead = int(max(1, label_lookahead))
        self.seed = int(seed)

        if len(self.metas) == 0:
            raise ValueError("No episodes long enough to sample. Check seq_len or trimming.")

        # Weight episodes roughly by playable length so long episodes get sampled more
        lengths = np.array([m.T_gameplay for m in self.metas], dtype=np.float64)
        self.ep_probs = (lengths / lengths.sum()).astype(np.float64)

    def _sample_episode(self, rng: np.random.Generator) -> EpisodeMeta:
        idx = rng.choice(len(self.metas), p=self.ep_probs)
        return self.metas[int(idx)]

    def _compute_weight(self, meta: EpisodeMeta, end_idx: int) -> float:
        # Default: uniform weight
        if self.death_alpha <= 0.0:
            return 1.0
        if meta.success == 1:
            return 1.0
        if not meta.has_death_window:
            return 1.0
        if meta.death_w_start is None or meta.death_w_end is None:
            return 1.0

        if end_idx < meta.death_w_start or end_idx > meta.death_w_end:
            return 1.0

        span = max(1, meta.death_w_end - meta.death_w_start)
        r = (end_idx - meta.death_w_start) / span  # 0..1; closer to death => larger
        w = 1.0 + self.death_alpha * (r ** self.death_power)
        return float(min(self.max_death_weight, w))

    def __iter__(self):
        # Make per-worker RNG
        worker_info = torch.utils.data.get_worker_info()
        wid = worker_info.id if worker_info is not None else 0
        n_workers = worker_info.num_workers if worker_info is not None else 1
        rng = np.random.default_rng(self.seed + 10007 * wid)

        # IMPORTANT: shard samples across workers so total ~= samples_per_epoch (not multiplied by num_workers)
        base = self.samples_per_epoch // n_workers
        extra = self.samples_per_epoch % n_workers
        local_target = base + (1 if wid < extra else 0)

        produced = 0
        while produced < local_target:
            meta = self._sample_episode(rng)

            # Load episode ONCE, then draw multiple windows from it.
            # meta.path is an episode directory in new format
            frames = np.load(os.path.join(meta.path, "frames.npy"), mmap_mode="r")   # memmap
            actions = np.load(os.path.join(meta.path, "actions.npy"), mmap_mode="r")


            T_play = min(meta.T_gameplay, int(actions.shape[0]))
            max_t0 = T_play - self.seq_len
            if max_t0 <= 0:
                continue

            n_draw = min(self.episode_reuse, local_target - produced)
            for _ in range(n_draw):
                t0 = int(rng.integers(0, max_t0))

                # Temporal jitter: shift the window start a tiny amount
                if self.temporal_jitter > 0 and rng.random() < self.jitter_prob:
                    delta = int(rng.integers(-self.temporal_jitter, self.temporal_jitter + 1))
                    t0 = max(0, min(max_t0 - 1, t0 + delta))

                t1 = t0 + self.seq_len
                end_idx = t1 - 1

                f_seq = frames[t0:t1]  # (L,H,W,3)
                look_end = min(end_idx + self.label_lookahead, T_play)
                a = int(actions[end_idx:look_end].max() > 0)

                # Convert to torch (L,3,H,W) uint8, do float/255 on GPU later
                x_np = np.transpose(f_seq, (0, 3, 1, 2)).copy()
                x = torch.from_numpy(x_np)

                y = torch.tensor(a, dtype=torch.long)
                w = torch.tensor(self._compute_weight(meta, end_idx), dtype=torch.float32)

                produced += 1
                yield x, y, w


class FixedWindowDataset(Dataset):
    def __init__(
        self,
        items,
        seq_len,
        death_alpha=0.0,
        death_power=2.0,
        max_death_weight=5.0,
        label_lookahead=3,
        metas_by_path=None,
    ):
        self.items = items
        self.seq_len = seq_len
        self.death_alpha = death_alpha
        self.death_power = death_power
        self.max_death_weight = max_death_weight
        self.label_lookahead = int(max(1, label_lookahead))
        self.metas_by_path = metas_by_path or {}

    def __len__(self):
        return len(self.items)

    def _compute_weight(self, meta, end_idx):
        if self.death_alpha <= 0.0 or meta is None or meta.success == 1 or not meta.has_death_window:
            return 1.0
        if end_idx < meta.death_w_start or end_idx > meta.death_w_end:
            return 1.0
        span = max(1, meta.death_w_end - meta.death_w_start)
        r = (end_idx - meta.death_w_start) / span
        w = 1.0 + self.death_alpha * (r ** self.death_power)
        return float(min(self.max_death_weight, w))

    def __getitem__(self, idx):
        path, t0 = self.items[idx]
        frames = np.load(os.path.join(path, "frames.npy"), mmap_mode="r")
        actions = np.load(os.path.join(path, "actions.npy"), mmap_mode="r")
        t1 = t0 + self.seq_len
        end_idx = t1 - 1
        f_seq = frames[t0:t1]
        meta = self.metas_by_path.get(path, None)
        T_play = min(int(meta.T_gameplay), int(actions.shape[0])) if meta is not None else int(actions.shape[0])
        look_end = min(end_idx + self.label_lookahead, T_play)
        a = int(actions[end_idx:look_end].max() > 0)

        x_np = np.transpose(f_seq, (0, 3, 1, 2)).copy()
        x = torch.from_numpy(x_np)
        y = torch.tensor(a, dtype=torch.long)

        w = torch.tensor(self._compute_weight(meta, end_idx), dtype=torch.float32)
        return x, y, w


# -----------------------------
# Model
# -----------------------------
class CNNEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.out_dim = 64 * 4 * 4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cnn(x).flatten(1)


class CNNLSTMPolicy(nn.Module):
    def __init__(self, hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.encoder = CNNEncoder()
        self.lstm = nn.LSTM(self.encoder.out_dim, hidden, batch_first=True)
        self.drop = nn.Dropout(p=dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,L,3,H,W)
        B, L, C, H, W = x.shape
        x = x.view(B * L, C, H, W)
        feats = self.encoder(x)
        feats = feats.view(B, L, -1)
        out, _ = self.lstm(feats)
        h = self.drop(out[:, -1])
        return self.head(h).squeeze(1)


# -----------------------------
# Training utils
# -----------------------------
@torch.no_grad()
def estimate_class_weights(metas: List[EpisodeMeta], seq_len: int, label_lookahead: int) -> torch.Tensor:
    n0, n1 = 0, 0
    lookahead = int(max(1, label_lookahead))
    for m in metas:
        actions = np.load(os.path.join(m.path, "actions.npy"), mmap_mode="r")
        T_play = min(m.T_gameplay, int(actions.shape[0]))
        if T_play <= seq_len:
            continue
        acts = np.asarray(actions[:T_play])
        labels = np.zeros(T_play, dtype=acts.dtype)
        for offset in range(lookahead):
            labels[:T_play - offset] = np.maximum(labels[:T_play - offset], acts[offset:])
        a = labels[seq_len - 1:T_play]
        n1 += int((a > 0).sum())
        n0 += int((a == 0).sum())

    total = max(1, n0 + n1)
    w0 = total / (2.0 * max(1, n0))
    w1 = total / (2.0 * max(1, n1))
    return torch.tensor([w0, w1], dtype=torch.float32)



@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_w: Optional[torch.Tensor],
    logit_thresh: float,
    resize_hw: Optional[Tuple[int, int]] = None,
) -> Tuple[float, float]:
    model.eval()
    tot_loss, tot, correct = 0.0, 0, 0
    for xb, yb, wb in loader:
        xb = xb.to(device, non_blocking=True).float() / 255.0
        if resize_hw is not None:
            xb = resize_sequence(xb, resize_hw[0], resize_hw[1])
        yb = yb.to(device, non_blocking=True)
        wb = wb.to(device, non_blocking=True)

        logits = model(xb)
        yb_f = yb.float()
        pos_w = float((class_w[1] / class_w[0]).item()) if class_w is not None else 3.0
        pos_w_t = torch.tensor([pos_w], device=device)
        loss_vec = F.binary_cross_entropy_with_logits(
            logits, yb_f, reduction="none", pos_weight=pos_w_t
        )
        loss = (loss_vec * wb).mean()

        tot_loss += float(loss.item()) * yb.size(0)
        pred = (logits > logit_thresh).long()
        correct += int((pred == yb).sum().item())
        tot += int(yb.size(0))

    return tot_loss / max(1, tot), correct / max(1, tot)


class LivePlotter:
    def __init__(self):
        import matplotlib.pyplot as plt

        self.plt = plt
        self.plt.ion()
        self.fig, self.axes = self.plt.subplots(3, 1, figsize=(9, 10))
        self.ax_jump_ratio = self.axes[2].twinx()

        self.train_steps = []
        self.train_loss = []
        self.train_acc = []
        self.jump_true = []
        self.jump_pred = []
        self.jump_ratio = []
        self.param_mean = []
        self.param_absmean = []
        self.val_steps = []
        self.val_loss = []
        self.val_acc = []

        try:
            self.fig.canvas.manager.set_window_title("il.py metrics")
        except Exception:
            pass

        self.fig.show()

    def update_train(
        self,
        step,
        loss,
        acc,
        jump_true,
        jump_pred,
        jump_ratio,
        param_mean,
        param_absmean,
    ):
        self.train_steps.append(step)
        self.train_loss.append(loss)
        self.train_acc.append(acc)
        self.jump_true.append(jump_true)
        self.jump_pred.append(jump_pred)
        self.jump_ratio.append(jump_ratio)
        self.param_mean.append(param_mean)
        self.param_absmean.append(param_absmean)
        self._redraw()

    def update_val(self, step, loss, acc):
        self.val_steps.append(step)
        self.val_loss.append(loss)
        self.val_acc.append(acc)
        self._redraw()

    def _redraw(self):
        ax_loss, ax_acc, ax_jump = self.axes
        ax_loss.clear()
        ax_acc.clear()
        ax_jump.clear()
        self.ax_jump_ratio.clear()

        ax_loss.plot(self.train_steps, self.train_loss, label="train_loss")
        if self.val_steps:
            ax_loss.plot(self.val_steps, self.val_loss, marker="o", label="val_loss")
        ax_loss.set_title("loss")
        ax_loss.legend(loc="best")

        ax_acc.plot(self.train_steps, self.train_acc, label="train_acc")
        if self.val_steps:
            ax_acc.plot(self.val_steps, self.val_acc, marker="o", label="val_acc")
        ax_acc.set_title("accuracy")
        ax_acc.legend(loc="best")

        ax_jump.plot(self.train_steps, self.jump_true, label="jump_true")
        ax_jump.plot(self.train_steps, self.jump_pred, label="jump_pred")
        ax_jump.set_ylim(0.0, 1.0)
        ax_jump.set_title("jump ratio (true/pred) + pred/true")
        ax_jump.legend(loc="upper left")

        self.ax_jump_ratio.plot(self.train_steps, self.jump_ratio, color="tab:green", label="pred/true")
        self.ax_jump_ratio.axhline(1.0, color="gray", linestyle="--", linewidth=1)
        ratio_max = max(1.5, max(self.jump_ratio)) if self.jump_ratio else 1.5
        self.ax_jump_ratio.set_ylim(0.0, ratio_max)
        self.ax_jump_ratio.legend(loc="upper right")

        self.axes[-1].set_xlabel("step")
        self.fig.tight_layout()
        self.plt.pause(0.001)


def main():
    import argparse
    from tqdm import tqdm

    parser = argparse.ArgumentParser()
    parser.add_argument("--demo_dir", type=str, default=" gd_human_demos_b")
    parser.add_argument("--out_dir", type=str, default="il_runs/run1")

    parser.add_argument("--seq_len", type=int, default=32)
    parser.add_argument("--resize_h", type=int, default=180)
    parser.add_argument("--resize_w", type=int, default=320)
    parser.add_argument("--label_lookahead", type=int, default=3,
                        help="Label is 1 if any jump in [t, t+K), K>=1")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)

    # Sampling
    
    parser.add_argument("--samples_per_epoch", type=int, default=60000)
    parser.add_argument("--val_samples", type=int, default=20000)
    parser.add_argument("--episode_reuse", type=int, default=64,
                        help="How many windows to draw per episode load (reduces NPZ decompression overhead)")
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=0)

    # Temporal jitter
    parser.add_argument("--temporal_jitter", type=int, default=1,
                        help="Max start-shift (in frames) applied with jitter_prob")
    parser.add_argument("--jitter_prob", type=float, default=0.3)

    # Visual augmentation (for custom levels with heavy effects)
    parser.add_argument("--augmentation", choices=["none","light","medium","strong"], default="none",
                        help="Visual augmentation (color/gamma/noise/blur). Recommended for user-made levels.")
    parser.add_argument("--aug_prob", type=float, default=0.8,
                        help="Probability to apply augmentation per sequence (train only).")


    # Death window weighting
    parser.add_argument("--death_alpha", type=float, default=2.0,
                        help="Extra weight added near death (0 disables)")
    parser.add_argument("--death_power", type=float, default=2.0)
    parser.add_argument("--max_death_weight", type=float, default=5.0)

    # End trimming for failures (if attempt_rise exists)
    parser.add_argument("--use_attempt_rise_as_end", action="store_true", default=True)

    # Loss weighting for action imbalance
    parser.add_argument("--use_class_weights", action="store_true", default=True)

    parser.add_argument("--profile", choices=["default", "bc_medium"], default="default")

    
    # Speed
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--logit_thresh", type=float, default=0.1,
                        help="Prediction threshold on logits (0.1 == p=0.5)")
    parser.add_argument("--plot_interval", type=int, default=500,
                        help="Steps between metric prints/plot updates")
    parser.add_argument("--no_live_plot", action="store_true", default=False,
                        help="Disable the live metrics window")
    parser.add_argument("--early_stop_patience", type=int, default=5,
                        help="Stop if val loss does not improve for N epochs (<=0 disables)")
    parser.add_argument("--early_stop_min_delta", type=float, default=1e-4,
                        help="Minimum val loss improvement to reset patience")

    args = parser.parse_args()

    if args.profile == "bc_medium":
        args.out_dir = "il_runs/il_bc_aug_medium"
        args.epochs = 20
        args.seq_len = 32
        args.batch_size = 8
        args.samples_per_epoch = 120000
        args.val_samples = 30000
        args.episode_reuse = 64
        args.temporal_jitter = 2
        args.jitter_prob = 0.3
        args.death_alpha = 2.0
        args.death_power = 2.0
        args.max_death_weight = 5.0
        args.augmentation = "medium"
        args.aug_prob = 0.5
        args.amp = True

    
    os.makedirs(args.out_dir, exist_ok=True)
    metrics_path = os.path.join(args.out_dir, "metrics.csv")
    metrics_f = open(metrics_path, "w", newline="")
    metrics_writer = csv.writer(metrics_f)
    metrics_writer.writerow([
        "phase",
        "step",
        "epoch",
        "train_loss",
        "train_acc",
        "val_loss",
        "val_acc",
        "jump_ratio_true",
        "jump_ratio_pred",
        "jump_ratio_pred_over_true",
        "param_mean",
        "param_absmean",
    ])
    metrics_f.flush()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    aug_cfg = make_aug_config(args.augmentation, args.aug_prob)
    if aug_cfg is None:
        print("Augmentation: none")
    else:
        print(f"Augmentation: {aug_cfg.level} (prob={aug_cfg.prob})")

    metas = scan_episodes(args.demo_dir, use_attempt_rise_as_end=args.use_attempt_rise_as_end)
    train_metas, val_metas = split_train_val(metas, args.val_ratio, args.seed)
    print(f"Episodes: train={len(train_metas)} val={len(val_metas)} (total={len(metas)})")

    # Class weights (jump vs no-jump)
    class_w = None
    if args.use_class_weights:
        class_w = estimate_class_weights(train_metas, args.seq_len, args.label_lookahead).to(device)
        print("Class weights [no-jump, jump] =", class_w.detach().cpu().numpy().tolist())

    # Data
    train_ds = RandomWindowDataset(
        train_metas,
        seq_len=args.seq_len,
        samples_per_epoch=args.samples_per_epoch,
        episode_reuse=args.episode_reuse,
        temporal_jitter=args.temporal_jitter,
        jitter_prob=args.jitter_prob,
        death_alpha=args.death_alpha,
        death_power=args.death_power,
        max_death_weight=args.max_death_weight,
        label_lookahead=args.label_lookahead,
        seed=args.seed,
    )
    metas_by_path = {m.path: m for m in metas}
    val_items = build_fixed_windows(val_metas, args.seq_len, args.val_samples, seed=args.seed + 12345)
    val_ds = FixedWindowDataset(
        val_items,
        seq_len=args.seq_len,
        death_alpha=args.death_alpha,
        death_power=args.death_power,
        max_death_weight=args.max_death_weight,
        label_lookahead=args.label_lookahead,
        metas_by_path=metas_by_path,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle=False,
        pin_memory=(device.type == "cuda"),
    )

    # Model
    model = CNNLSTMPolicy(hidden=128, dropout=0.1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler(device.type, enabled=(args.amp and device.type == "cuda"))

    best_val = float("inf")
    no_improve_epochs = 0
    live_plotter = None
    if not args.no_live_plot:
        try:
            live_plotter = LivePlotter()
        except Exception as e:
            print(f"[plot] disabled: {e}")
            live_plotter = None

    global_it = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        tot, correct, running_loss = 0, 0, 0.0

        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}")
        for it, (xb, yb, wb) in enumerate(pbar, start=1):
            global_it += 1
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            wb = wb.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            xb_f = xb.float().div(255.0)
            xb_f = resize_sequence(xb_f, args.resize_h, args.resize_w)
            if aug_cfg is not None:
                xb_f = apply_visual_augmentation(xb_f, aug_cfg)

            with torch.amp.autocast(device.type, enabled=(args.amp and device.type == "cuda")):
                logits = model(xb_f)
                yb_f = yb.float()
                pos_w = float((class_w[1] / class_w[0]).item()) if class_w is not None else 3.0
                pos_w_t = torch.tensor([pos_w], device=device)
                loss_vec = F.binary_cross_entropy_with_logits(
                    logits, yb_f, reduction="none", pos_weight=pos_w_t
                )
                loss = (loss_vec * wb).mean()

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            running_loss += float(loss.item()) * yb.size(0)
            pred = (logits > args.logit_thresh).long()
            correct += int((pred == yb).sum().item())
            tot += int(yb.size(0))

            if global_it % args.plot_interval == 0:
                with torch.no_grad():
                    p = next(model.parameters())
                    p_mean = p.float().mean().item()
                    p_absmean = p.float().abs().mean().item()
                    print("param_mean", p_mean, "param_absmean", p_absmean)
                    y1 = (yb == 1).float().mean().item()
                    p1 = (pred == 1).float().mean().item()
                    ratio = p1 / max(y1, 1e-6)
                    print("jump_ratio_true", y1, "jump_ratio_pred", p1)
                    train_loss = running_loss / max(1, tot)
                    train_acc = correct / max(1, tot)
                    metrics_writer.writerow([
                        "train",
                        global_it,
                        epoch,
                        f"{train_loss:.6f}",
                        f"{train_acc:.6f}",
                        "",
                        "",
                        f"{y1:.6f}",
                        f"{p1:.6f}",
                        f"{ratio:.6f}",
                        f"{p_mean:.6f}",
                        f"{p_absmean:.6f}",
                    ])
                    metrics_f.flush()
                    if live_plotter is not None:
                        live_plotter.update_train(
                            global_it,
                            train_loss,
                            train_acc,
                            y1,
                            p1,
                            ratio,
                            p_mean,
                            p_absmean,
                        )

            pbar.set_postfix(loss=running_loss / max(1, tot), acc=correct / max(1, tot))

        train_loss = running_loss / max(1, tot)
        train_acc = correct / max(1, tot)

        val_loss, val_acc = evaluate(
            model,
            val_loader,
            device,
            class_w,
            args.logit_thresh,
            resize_hw=(args.resize_h, args.resize_w),
        )
        print(f"Epoch {epoch}: train loss={train_loss:.4f} acc={train_acc:.3f} | val loss={val_loss:.4f} acc={val_acc:.3f}")

        metrics_writer.writerow([
            "val",
            global_it,
            epoch,
            "",
            "",
            f"{val_loss:.6f}",
            f"{val_acc:.6f}",
            "",
            "",
            "",
            "",
            "",
        ])
        metrics_f.flush()
        if live_plotter is not None:
            live_plotter.update_val(global_it, val_loss, val_acc)

        # Save checkpoints
        ckpt = {
            "model": model.state_dict(),
            "epoch": epoch,
            "args": vars(args),
        }
        torch.save(ckpt, os.path.join(args.out_dir, "last.pt"))
        if val_loss < best_val - args.early_stop_min_delta:
            best_val = val_loss
            no_improve_epochs = 0
            torch.save(ckpt, os.path.join(args.out_dir, "best.pt"))
        else:
            no_improve_epochs += 1

        if args.early_stop_patience > 0 and no_improve_epochs >= args.early_stop_patience:
            print(
                f"Early stopping: val_loss did not improve by "
                f"{args.early_stop_min_delta} for {args.early_stop_patience} epochs."
            )
            break

    metrics_f.close()


if __name__ == "__main__":
    main()
