"""Fixed speaker, 32 ms STFT, 32 ms lookahead; one model hop is 4 ms."""

import torch
from torch import nn
from torch.nn import functional as F
from .stft import STFTBasis
from .voice_solo import VoiceID


class VoiceMask(nn.Module):
    look = 8
    output_delay = 960

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.basis = STFTBasis(512, 64)
        self.detector = VoiceID()
        self.encode = nn.Sequential(nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU())
        self.rnn = nn.LSTM(256, 256, 2, batch_first=True)
        self.decode = nn.Sequential(
            nn.Linear(256 * 3 + 128, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Linear(512, 257),
        )
        self.register_buffer("mask_power", torch.tensor(1.0))

    def features(self, re, im, state=None, speaker=None):
        x = (re[..., 1:].abs() + im[..., 1:].abs() + 1e-4).log()
        x = x - x.mean(-1, keepdim=True)
        d, speaker = self.detector.rnn(self.detector.front(x), speaker)
        z = self.detector.head(d).squeeze(-1)
        h, state = self.rnn(self.encode(x), state)
        return torch.cat((x, h), -1), torch.cat((h, d), -1), z, state, speaker

    def masks(self, x):
        re, im = self.basis.analysis_frames(x)
        past, now, z, *_ = self.features(re, im)
        # Fuse a skip connection from the exact frame with the newer recurrent context.
        k = self.look
        m = self.decode(torch.cat((past[:, :-k], now[:, k:]), -1)).sigmoid()
        return re[:, :-k], im[:, :-k], m, z

    def separate(self, x):
        r, i, m, z = self.masks(x)
        m = m.pow(self.mask_power)
        r, i = (F.pad(t * m, (0, 0, self.look, 0)) for t in (r, i))
        y = self.basis.synthesis_frames(r, i, x.size(1))
        return y, r, i, m, z

    def forward_full(self, x, emb):
        y, r, i, m, z = self.separate(x)
        g = (
            F.pad(self.detector.gain(z), (4, 0))
            .unfold(1, 5, 1)
            .mean(-1)
            .repeat_interleave(64, 1)
        )
        return y * g, r, i, m, z

    def init_state_specs(self):
        return [
            ("hist", (1, 448)),
            ("carry", (1, 448)),
            ("past", (1, self.look, 1026)),
            ("sep_h", (1, 2, 256)),
            ("sep_c", (1, 2, 256)),
            ("id_h", (1, 2, 128)),
            ("id_c", (1, 2, 128)),
            ("smooth", (1, 4)),
        ]

    def init_states(self, batch=1, device=None, dtype=torch.float32):
        return {
            k: torch.zeros(
                (batch, *s[1:]), device=device or self.mask_power.device, dtype=dtype
            )
            for k, s in self.init_state_specs()
        }

    def step(self, x, emb, states):
        def recurrent(prefix):
            return tuple(
                states[prefix + k].transpose(0, 1).contiguous() for k in ("_h", "_c")
            )

        r, i, hist = self.basis.step_analysis(x + emb[:, :1] * 0, states["hist"])
        p, c, z, (h, s), (dh, ds) = self.features(
            r[:, None], i[:, None], recurrent("sep"), recurrent("id")
        )
        fifo = torch.cat(
            (states["past"], torch.cat((p, r[:, None], i[:, None]), -1)), 1
        )
        skip, re, im = fifo[:, 0].split((512, 257, 257), -1)
        mask = (
            self.decode(torch.cat((skip, c[:, 0]), -1)).sigmoid().pow(self.mask_power)
        )
        y, carry = self.basis.step_synthesis(re * mask, im * mask, states["carry"])
        g = torch.cat((states["smooth"], self.detector.gain(z)), 1)
        return y * g.mean(-1, keepdim=True), dict(
            hist=hist,
            carry=carry,
            past=fifo[:, 1:],
            sep_h=h.transpose(0, 1),
            sep_c=s.transpose(0, 1),
            id_h=dh.transpose(0, 1),
            id_c=ds.transpose(0, 1),
            smooth=g[:, 1:],
        )
