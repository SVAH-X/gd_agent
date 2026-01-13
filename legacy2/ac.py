import torch
import torch.nn as nn
import torch.nn.functional as F


class ActorCriticCNN(nn.Module):
    """
    Actor-Critic for stacked RGB frames:
      obs: (B, T, H, W, C) uint8
    We reshape to (B, T*C, H, W).
    Actions: 0 (no-op), 1 (jump)
    """
    def __init__(self, seq_len: int = 24, in_channels: int = 3, n_actions: int = 2, h: int = 216, w: int = 384):
        super().__init__()
        ch = seq_len * in_channels
        self.conv = nn.Sequential(
            nn.Conv2d(ch, 32, kernel_size=8, stride=4),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(inplace=True),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, ch, h, w)
            n_flat = self.conv(dummy).view(1, -1).shape[1]
        self.fc = nn.Sequential(nn.Linear(n_flat, 512), nn.ReLU(inplace=True))
        self.pi = nn.Linear(512, n_actions)
        self.v = nn.Linear(512, 1)

    def forward(self, obs_uint8):
        x = obs_uint8.float() / 255.0
        x = x.permute(0, 1, 4, 2, 3).contiguous()  # (B,T,C,H,W)
        b, t, c, h, w = x.shape
        x = x.view(b, t * c, h, w)
        x = self.conv(x).view(b, -1)
        x = self.fc(x)
        logits = self.pi(x)
        value = self.v(x).squeeze(-1)
        return logits, value

    @torch.no_grad()
    def act(self, obs_uint8):
        logits, value = self.forward(obs_uint8)
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        logp = dist.log_prob(action)
        return action, logp, value
