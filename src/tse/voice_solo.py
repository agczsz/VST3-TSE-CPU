"""Fixed-speaker detector with 60 ms total signal delay, including the separator."""
import torch
from torch import nn
from torch.nn import functional as F
from .models_candidates import CausalPDCCRN
from .stft import STFTBasis


class VoiceID(nn.Module):
    offset = 13  # hop index predicted by the current decision
    delay = (offset + 2) * 64  # symmetric five-tap smoothing

    def __init__(self):
        super().__init__()
        self.register_buffer('basis', STFTBasis(512, 64).anal_basis)
        self.front = nn.Sequential(nn.Linear(256, 192), nn.LayerNorm(192), nn.SiLU(),
                                   nn.Linear(192, 128), nn.SiLU())
        self.rnn = nn.LSTM(128, 128, 2, batch_first=True)
        self.head = nn.Linear(128, 1)
        self.register_buffer('threshold', torch.tensor(0.0))
        self.register_buffer('slope', torch.tensor(2.0))

    def classify(self, frames, state=None):
        re, im = (frames @ self.basis.T).chunk(2, -1)
        # L1 spectral magnitude avoids half precision power underflow.
        z = (re[..., 1:].abs() + im[..., 1:].abs() + 0.0001).log()
        z = z - z.mean(-1, keepdim=True)
        out, state = self.rnn(self.front(z), state)
        return self.head(out).squeeze(-1), state

    def forward(self, x):
        return self.classify(F.pad(x, (448, 0)).unfold(1, 512, 64))[0]

    def gain(self, logits):
        return 0.001 + 0.999 * torch.sigmoid((logits - self.threshold) * self.slope)

    def envelope(self, x):
        gains = self.gain(self(x))
        return F.pad(gains, (4, 0)).unfold(1, 5, 1).mean(-1).repeat_interleave(64, 1)


class VoiceSolo(CausalPDCCRN):
    output_delay = VoiceID.delay

    def __init__(self, cfg):
        super().__init__(cfg)
        self.register_buffer('centroid', torch.zeros(1, 192))
        self.detector = VoiceID()
        self.extra = self.output_delay - self.basis.delay

    def raw_full(self, x, emb):
        return super().forward_full(x, self.centroid.expand(len(x), -1))

    def forward_full(self, x, emb):
        y, *spec = self.raw_full(x, emb)
        return (F.pad(y, (self.extra, 0))[:, :x.size(1)] * self.detector.envelope(x), *spec)

    def init_state_specs(self):
        return super().init_state_specs() + [
            ('voice_hist', (1, 448)), ('voice_h', (1, 2, 128)), ('voice_c', (1, 2, 128)),
            ('voice_gain', (1, 4)), ('voice_fifo', (1, self.extra))]

    def step(self, x, emb, states):
        y, st = super().step(x, self.centroid + emb * 0, states)
        frame = torch.cat([states['voice_hist'], x], 1)
        z, (h, c) = self.detector.classify(frame[:, None], tuple(
            states[k].transpose(0, 1).contiguous() for k in ('voice_h', 'voice_c')))
        gains = torch.cat([states['voice_gain'], self.detector.gain(z)], 1)
        fifo = torch.cat([states['voice_fifo'], y], 1)
        st.update(voice_hist=frame[:, 64:], voice_h=h.transpose(0, 1), voice_c=c.transpose(0, 1),
                  voice_gain=gains[:, 1:], voice_fifo=fifo[:, 64:])
        return fifo[:, :64] * gains.mean(1, keepdim=True), st
