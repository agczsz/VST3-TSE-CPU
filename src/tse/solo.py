import torch
from torch import nn
from .models_candidates import CausalPDCCRN


class Solo(CausalPDCCRN):
    """Fixed centroid, causal speech activity estimator and optional soft gate."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.vad = nn.LSTM(66, 64, 2, batch_first=True)
        self.prob = nn.Linear(64, 1)
        self.register_buffer("centroid", torch.zeros(1, 192))
        self.max_db = 18.0

    def activity(self, x, y, state=None):
        def feat(a):
            a = a.reshape(len(a), -1, 64)
            return torch.cat(
                [
                    torch.log(a.abs().mean(-1, keepdim=True) + 1e-5),
                    torch.log(a.abs().reshape(len(a), -1, 32, 2).mean(-1) + 1e-5),
                ],
                -1,
            )

        a, b = feat(x), feat(y)
        z, st = self.vad(torch.cat([a - a[:, :, :1], b - a], -1), state)
        return self.prob(z).squeeze(-1), st

    def raw_full(self, x, emb):
        return super().forward_full(x, self.centroid.expand(len(x), -1))

    def update_gate(self, p, g, opened):
        opened = torch.where(
            p > 0.54,
            torch.ones_like(p),
            torch.where(p < 0.28, torch.zeros_like(p), opened),
        )
        target = torch.maximum(opened, (p * 2).clamp(0, 1))
        return g + torch.where(target > g, 0.32, 0.032) * (target - g), opened

    def forward_full(self, x, emb):
        y, *spec = self.raw_full(x, emb)
        aligned = torch.nn.functional.pad(x, (self.basis.delay, 0))[:, : x.shape[1]]
        p = self.activity(aligned, y)[0].sigmoid()
        g = opened = torch.zeros_like(p[:, 0])
        gains = []
        for a in p.unbind(1):
            g, opened = self.update_gate(a, g, opened)
            gains.append(g)
        floor = 10 ** (-self.max_db / 20)
        return (
            y * (floor + (1 - floor) * torch.stack(gains, 1).repeat_interleave(64, 1)),
            *spec,
        )

    def init_state_specs(self):
        return super().init_state_specs() + [
            ("vh", (1, 2, 64)),
            ("vc", (1, 2, 64)),
            ("gate", (1, 1)),
            ("opened", (1, 1)),
        ]

    def step(self, x, emb, states):
        # Retain the existing engine's embedding input without switching speakers.
        y, st = super().step(x, self.centroid + emb * 0, states)
        z, (h, c) = self.activity(
            states["stft_hist"][:, :64],
            y,
            (
                states["vh"].transpose(0, 1).contiguous(),
                states["vc"].transpose(0, 1).contiguous(),
            ),
        )
        st["vh"] = h.transpose(0, 1)
        st["vc"] = c.transpose(0, 1)
        st["gate"], st["opened"] = self.update_gate(
            z.sigmoid(), states["gate"], states["opened"]
        )
        floor = 10 ** (-self.max_db / 20)
        return y * (floor + (1 - floor) * st["gate"]), st
