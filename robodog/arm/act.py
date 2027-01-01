"""ACT, Action Chunking with Transformers (Zhao et al., 2023), in a size a laptop can train.

In: two camera pictures and the arm's own state. Out: the next 2 seconds of arm movement at once
(a "chunk"), as targets for the five arm joints and the gripper, ten a second.

During training a second small transformer sees the real movement and squeezes its style into a few
numbers z, so that the network needn't average between different good ways to do the job. When the
robot acts, z is simply zero."""

import numpy as np
import torch
from torch import nn

SIZE = 96  # pixels, square pictures
STATE, ACTION, CHUNK, STYLE = 9, 6, 20, 16


class Eye(nn.Module):
    """One camera: a 96 x 96 picture becomes 36 tokens, one for each patch of the picture."""

    def __init__(self, width):
        super().__init__()
        layers, last = [], 3
        for n in (32, 64, 96, width):
            layers += [nn.Conv2d(last, n, 3, 2, 1), nn.GroupNorm(8, n), nn.ReLU()]
            last = n
        self.net = nn.Sequential(*layers, nn.Conv2d(width, width, 3, 1, 1))
        self.where = nn.Parameter(torch.randn(1, (SIZE // 16) ** 2, width) * 0.02)

    def forward(self, x):
        return self.net(x).flatten(2).transpose(1, 2) + self.where


def encoder(width, layers):
    layer = nn.TransformerEncoderLayer(width, 4, 4 * width, 0.1, batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)


class ACT(nn.Module):
    def __init__(self, width=128, chunk=CHUNK, cameras=2):
        super().__init__()
        self.chunk = chunk
        self.eyes = nn.ModuleList(Eye(width) for _ in range(cameras))
        self.state, self.style = nn.Linear(STATE, width), nn.Linear(STYLE, width)
        self.encoder = encoder(width, 3)
        layer = nn.TransformerDecoderLayer(
            width, 4, 4 * width, 0.1, batch_first=True, norm_first=True
        )
        self.decoder = nn.TransformerDecoder(layer, 2)
        self.queries = nn.Parameter(torch.randn(1, chunk, width) * 0.02)
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, ACTION))
        # Only used in training: reads the real movement and describes its style
        self.reader = encoder(width, 2)
        self.read_action, self.read_state = nn.Linear(ACTION, width), nn.Linear(STATE, width)
        self.read_where = nn.Parameter(torch.randn(1, chunk + 2, width) * 0.02)
        self.summary = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.to_style = nn.Linear(width, 2 * STYLE)
        # Averages and spreads of the training data, saved together with the weights
        for name, n in (("state_mean", STATE), ("action_mean", ACTION)):
            self.register_buffer(name, torch.zeros(n))
        for name, n in (("state_std", STATE), ("action_std", ACTION)):
            self.register_buffer(name, torch.ones(n))

    def forward(self, pictures, state, actions=None):
        """pictures: (batch, camera, 3, 96, 96) from 0 to 1. actions: only while training."""
        b = len(state)
        state = (state - self.state_mean) / self.state_std
        mean = log_var = None
        z = torch.zeros(b, STYLE)
        if actions is not None:
            tokens = [
                self.summary.expand(b, -1, -1),
                self.read_state(state)[:, None],
                self.read_action((actions - self.action_mean) / self.action_std),
            ]
            read = self.reader(torch.cat(tokens, 1) + self.read_where)[:, 0]
            mean, log_var = self.to_style(read).chunk(2, -1)
            z = mean + torch.randn_like(mean) * (log_var / 2).exp()
        seen = [eye(pictures[:, i] * 2 - 1) for i, eye in enumerate(self.eyes)]
        tokens = [self.style(z)[:, None], self.state(state)[:, None], *seen]
        memory = self.encoder(torch.cat(tokens, 1))
        plan = self.out(self.decoder(self.queries.expand(b, -1, -1), memory))
        return plan * self.action_std + self.action_mean, mean, log_var

    def loss(self, pictures, state, actions, kl_weight=0.02):
        plan, mean, log_var = self(pictures, state, actions)
        error = ((plan - actions) / self.action_std).abs().mean()
        kl = -0.5 * (1 + log_var - mean**2 - log_var.exp()).sum(-1).mean()
        return error + kl_weight * kl, error, kl


class Driver:
    """Acts with a trained network. It makes a new 2-second plan ten times a second and blends the
    plans that cover this moment, the oldest counting most (temporal ensembling)."""

    def __init__(self, net, blend=True):
        self.net, self.blend, self.plans, self.k = net.eval(), blend, [], 0

    @torch.no_grad()
    def __call__(self, pictures, state):
        x = torch.from_numpy(pictures).permute(0, 3, 1, 2)[None].float() / 255
        if self.blend or self.k % self.net.chunk == 0:
            plan = self.net(x, torch.from_numpy(state)[None].float())[0][0].numpy()
            self.plans.append((self.k, plan))
        self.plans = [(k, p) for k, p in self.plans if self.k - k < len(p)]
        now = np.array([p[self.k - k] for k, p in self.plans])
        w = np.exp(-0.05 * np.arange(len(now)))
        self.k += 1
        return (w[:, None] * now).sum(0) / w.sum()
