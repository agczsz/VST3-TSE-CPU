"""Short-window, finite-memory verifier independent of the recurrent separator."""

import torch
from torch import nn
from torch.nn import functional as F
from .voice_mask_plus import VoiceMaskLong


class WindowID(nn.Module):
    # The last receptive field covers 508 ms, including 120 ms of lookahead.
    taps = (2, 4, 8, 16, 32, 64)
    width = 128

    def __init__(self):
        super().__init__()
        self.front = nn.Sequential(nn.Linear(256, 128), nn.LayerNorm(128), nn.SiLU())
        self.layers = nn.ModuleList(
            nn.Sequential(nn.Linear(256, 128), nn.LayerNorm(128), nn.SiLU())
            for _ in self.taps
        )
        self.head = nn.Sequential(nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 1))
        self.register_buffer("threshold", torch.tensor(-3.0))

    def gain(self, z):
        return 0.001 + 0.999 * torch.sigmoid((z - self.threshold) * 1.5)

    def encode(self, r, i):
        q = (r[..., 1:].abs() + i[..., 1:].abs() + 0.0001).log()
        return self.front(q - q.mean(-1, keepdim=True))

    def forward(self, r, i):
        x = self.encode(r, i)
        for k, layer in zip(self.taps, self.layers):
            old = F.pad(x, (0, 0, k, 0))[:, : x.shape[1]]
            x = layer(torch.cat([x, old], -1)) + 0.3 * x
        return self.head(x).squeeze(-1)

    def step(self, r, i, states):
        x = self.encode(r, i)
        new = {}
        for k, layer in zip(self.taps, self.layers):
            name = f"window_{k}"
            old = states[name]
            new[name] = torch.cat([old[:, 1:], x[:, None]], 1)
            x = layer(torch.cat([x, old[:, 0]], -1)) + 0.3 * x
        z = self.head(x)
        g = torch.cat([states["window_g"], self.gain(z)], 1)
        new["window_g"] = g[:, 1:]
        return g.mean(-1, keepdim=True), new


class VoiceMaskWindow(VoiceMaskLong):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.window = WindowID()

    def init_state_specs(self):
        return (
            super().init_state_specs()
            + [(f"window_{k}", (1, k, 128)) for k in self.window.taps]
            + [("window_g", (1, 4))]
        )

    def forward_full(self, x, emb):
        y, *rest = super().forward_full(x, emb)
        z = self.window(*self.basis.analysis_frames(x))
        g = F.pad(self.window.gain(z), (4, 0)).unfold(1, 5, 1).mean(-1)
        return (y * g.repeat_interleave(64, 1), *rest)

    def step(self, x, emb, states):
        y, new = super().step(x, emb, states)
        r, i, _ = self.basis.step_analysis(x, states["hist"])
        gain, extra = self.window.step(r, i, states)
        new.update(extra)
        return y * gain, new
