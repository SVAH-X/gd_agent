from typing import Optional

import torch
import torch.nn as nn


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


class ActorCriticCNNLSTM(nn.Module):
    """
    Actor-Critic with CNN encoder and LSTM.
    obs_uint8: (B, L, H, W, C) or (B, T, L, H, W, C)
    """
    def __init__(self, hidden: int = 128, n_actions: int = 2):
        super().__init__()
        self.encoder = CNNEncoder()
        self.lstm = nn.LSTM(self.encoder.out_dim, hidden, batch_first=True)
        self.pi_head = nn.Linear(hidden, n_actions)
        self.v_head = nn.Linear(hidden, 1)
        self.hidden_size = hidden

    def init_hidden(self, batch_size: int, device: torch.device):
        h = torch.zeros(1, batch_size, self.hidden_size, device=device)
        c = torch.zeros(1, batch_size, self.hidden_size, device=device)
        return h, c

    def _encode_obs(self, obs_uint8: torch.Tensor) -> torch.Tensor:
        if obs_uint8.dim() == 5:
            obs_uint8 = obs_uint8.unsqueeze(1)
        # (B,T,L,H,W,C) -> (B*T*L,C,H,W)
        x = obs_uint8.float() / 255.0
        x = x.permute(0, 1, 2, 5, 3, 4).contiguous()
        b, t, l, c, h, w = x.shape
        x = x.view(b * t * l, c, h, w)
        feats = self.encoder(x)
        feats = feats.view(b, t * l, -1)
        return feats

    def forward(
        self,
        obs_uint8: torch.Tensor,
        hxs=None,
        reset_mask: Optional[torch.Tensor] = None,
    ):
        orig_dim = obs_uint8.dim()
        if orig_dim == 5:
            t_steps = 1
            l_steps = obs_uint8.shape[1]
        else:
            t_steps = obs_uint8.shape[1]
            l_steps = obs_uint8.shape[2]

        feats = self._encode_obs(obs_uint8)
        if hxs is None:
            hxs = self.init_hidden(feats.shape[0], feats.device)

        if reset_mask is None:
            out, hxs = self.lstm(feats, hxs)
        else:
            if reset_mask.dim() != 2 or reset_mask.shape[1] != t_steps:
                raise ValueError("reset_mask must be (B, T)")
            reset_mask = reset_mask.to(dtype=feats.dtype, device=feats.device)
            mask_long = torch.zeros(
                (reset_mask.shape[0], t_steps * l_steps),
                device=feats.device,
                dtype=feats.dtype,
            )
            step_idx = torch.arange(t_steps, device=feats.device) * l_steps
            mask_long[:, step_idx] = reset_mask

            h, c = hxs
            outputs = []
            for k in range(feats.shape[1]):
                mask = (1.0 - mask_long[:, k]).view(1, -1, 1)
                h = h * mask
                c = c * mask
                out_t, (h, c) = self.lstm(feats[:, k:k + 1], (h, c))
                outputs.append(out_t)
            out = torch.cat(outputs, dim=1)
            hxs = (h, c)

        last_idx = (torch.arange(t_steps, device=feats.device) * l_steps) + (l_steps - 1)
        out_steps = out[:, last_idx]
        logits = self.pi_head(out_steps)
        value = self.v_head(out_steps).squeeze(-1)

        if orig_dim == 5:
            logits = logits.squeeze(1)
            value = value.squeeze(1)
        return logits, value, hxs

    @torch.no_grad()
    def act(self, obs_uint8, hxs=None):
        logits, value, hxs = self.forward(obs_uint8, hxs=hxs)
        if not torch.isfinite(logits).all():
            raise RuntimeError("non-finite logits in ActorCriticCNNLSTM.act")
        dist = torch.distributions.Categorical(logits=logits, validate_args=False)
        action = dist.sample()
        logp = dist.log_prob(action)
        return action, logp, value, hxs
