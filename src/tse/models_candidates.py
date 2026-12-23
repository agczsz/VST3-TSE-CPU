"""Candidate strictly-causal TSE backbones for 2025-2026 screening.

All candidates share the same interface as `CausalDualPathTSE`:
  * causal STFT basis (256/64) from stft.py
  * speaker conditioning from a 192-d CAM++ embedding via FiLM
  * `forward_full(mix, emb)` returns
        (est_wave, est_re, est_im, m_re, m_im)
    with residual complex mask parameterisation
        m_re = 1 + tanh(logit_re)  in (0, 2)
        m_im = tanh(logit_im)      in (-1, 1)
    initialised at identity (mask = 1 + 0j)
  * strictly causal along time (all time convs left-padded, all RNNs
    unidirectional or within-frame)

Models
------
pdccrn      : Personalized DCCRN (arXiv:2110.09625) adapted to causal STFT:
              complex encoder/decoder convs, FiLM, unidirectional LSTM.
pdcattunet  : pDCATTUNet-style attention U-Net (same paper), causal TF conv
              encoder/decoder with attention gates on frequency skips + GRU.
bsrnns      : Band-Split RNN (arXiv:2209.15174) with band-split/full-band
              GRUs, FiLM, complex residual mask.
gtcrn       : GTCRN-style ERB subband grouped-conv U-Net + GRU (super
              lightweight on-device causal SE), FiLM + complex mask.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .stft import STFTBasis


def _chan_ln(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """LayerNorm over channel dim (dim=1) for [B, C, ...]."""
    m = x.mean(dim=1, keepdim=True)
    v = ((x - m) ** 2).mean(dim=1, keepdim=True)
    return (x - m) / torch.sqrt(v + eps)


class FiLM(nn.Module):
    def __init__(self, cond_dim: int, ch: int):
        super().__init__()
        self.fc = nn.Linear(cond_dim, 2 * ch)
        nn.init.normal_(self.fc.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """x: [..., C] any rank >= 2 with channel dim = 1."""
        s, b = self.fc(cond).chunk(2, dim=-1)
        # broadcast over all dims except batch (0) and channel (1)
        shape = [x.shape[0], x.shape[1]] + [1] * (x.dim() - 2)
        return x * (1.0 + s.view(shape)) + b.view(shape)


class SpeakerMLP(nn.Module):
    def __init__(self, spk_dim: int = 192, cond_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(spk_dim, cond_dim), nn.LayerNorm(cond_dim), nn.SiLU(),
            nn.Linear(cond_dim, cond_dim), nn.LayerNorm(cond_dim), nn.SiLU(),
        )

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        return self.net(emb)


# ----------------------------------------------------------------------------
# pDCCRN-causal: complex CRN with FiLM + LSTM (DCCRN/pDCCRN lineage)
# ----------------------------------------------------------------------------
class CplxConv2dFT(nn.Module):
    """Complex conv over [B, C, F, T] with causal left padding in time."""

    def __init__(self, cin: int, cout: int, kf: int = 5, kt: int = 2,
                 stride_f: int = 2, pad_f: int = 2):
        super().__init__()
        self.kt = kt
        self.r = nn.Conv2d(cin, cout, (kf, kt), stride=(stride_f, 1), padding=(pad_f, 0))
        self.i = nn.Conv2d(cin, cout, (kf, kt), stride=(stride_f, 1), padding=(pad_f, 0))

    def forward(self, xr: torch.Tensor, xi: torch.Tensor):
        if self.kt > 1:
            xr = F.pad(xr, (self.kt - 1, 0))
            xi = F.pad(xi, (self.kt - 1, 0))
        yr = self.r(xr) - self.i(xi)
        yi = self.i(xr) + self.r(xi)
        return yr, yi


class CplxConvT2dFT(nn.Module):
    """Complex transposed conv, frequency upsampling only (time kernel 1)."""

    def __init__(self, cin: int, cout: int, kf: int = 5, stride_f: int = 2, pad_f: int = 2):
        super().__init__()
        self.r = nn.ConvTranspose2d(cin, cout, (kf, 1), stride=(stride_f, 1),
                                    padding=(pad_f, 0), output_padding=(1, 0))
        self.i = nn.ConvTranspose2d(cin, cout, (kf, 1), stride=(stride_f, 1),
                                    padding=(pad_f, 0), output_padding=(1, 0))

    def forward(self, xr: torch.Tensor, xi: torch.Tensor):
        return self.r(xr) - self.i(xi), self.i(xr) + self.r(xi)


def _cplx_block_norm_film(xr, xi, film: FiLM, cond, act):
    """Channel LN + FiLM on concatenated [real, imag] channels + PReLU."""
    h = torch.cat([xr, xi], dim=1)
    h = _chan_ln(h)
    h = film(h, cond)
    h = act(h)
    return h.chunk(2, dim=1)


@dataclass
class CandidateConfig:
    n_fft: int = 256
    hop: int = 64
    n_bins: int = 129
    spk_dim: int = 192
    cond_dim: int = 256
    feat_mean: float = 0.0
    feat_std: float = 1.0


class CausalPDCCRN(nn.Module):
    def __init__(self, cfg: CandidateConfig = CandidateConfig(),
                 channels=(16, 32, 64, 96, 128, 128), rnn_hidden: int = 128,
                 rnn_layers: int = 1):
        super().__init__()
        self.cfg = cfg
        self.basis = STFTBasis(cfg.n_fft, cfg.hop)
        self.n_bins = cfg.n_bins
        self.spk = SpeakerMLP(cfg.spk_dim, cfg.cond_dim)
        self.act = nn.PReLU()

        self.enc = nn.ModuleList()
        self.enc_film = nn.ModuleList()
        cin = 1  # complex channel count (xr, xi each [B, cin, F, T])
        f_cur = self.n_bins - 1  # DC bin is dropped (128 bins)
        self._enc_in_f = []
        self._enc_out_f = []
        self._enc_in_c = []
        for c in channels:
            self._enc_in_c.append(cin)
            self._enc_in_f.append(f_cur)
            self.enc.append(CplxConv2dFT(cin, c, kf=5, kt=2, stride_f=2, pad_f=2))
            self.enc_film.append(FiLM(cfg.cond_dim, 2 * c))
            cin = c
            f_cur = f_cur // 2
            self._enc_out_f.append(f_cur)
        self.last_c = channels[-1]
        f_bot = f_cur
        self.f_bot = f_bot
        rnn_in = 2 * self.last_c * f_bot
        self.lstm = nn.LSTM(rnn_in, rnn_hidden, num_layers=rnn_layers)
        self.lstm_proj = nn.Linear(rnn_hidden, rnn_in)
        self.bot_film = FiLM(cfg.cond_dim, 2 * self.last_c)
        self.rnn_layers = rnn_layers
        self.rnn_hidden = rnn_hidden

        self.dec = nn.ModuleList()
        self.dec_film = nn.ModuleList()
        for j in range(len(channels) - 1, -1, -1):
            cin = 2 * channels[j]
            cout = channels[j - 1] if j > 0 else 1  # 1 complex output channel
            self.dec.append(CplxConvT2dFT(cin, cout, kf=5, stride_f=2, pad_f=2))
            self.dec_film.append(FiLM(cfg.cond_dim, 2 * cout))
        # identity mask at initialisation
        nn.init.zeros_(self.dec[-1].r.weight)
        nn.init.zeros_(self.dec[-1].i.weight)
        nn.init.zeros_(self.dec[-1].r.bias)
        nn.init.zeros_(self.dec[-1].i.bias)

    def forward_full(self, mix: torch.Tensor, emb: torch.Tensor):
        re, im = self.basis.analysis_frames(mix)  # [B, Tf, F]
        cond = self.spk(emb)
        # drop DC bin -> 128 bins, layout [B, 1, F, T]
        xr = re[:, :, 1:].transpose(1, 2).unsqueeze(1)
        xi = im[:, :, 1:].transpose(1, 2).unsqueeze(1)
        skips = []
        for conv, film in zip(self.enc, self.enc_film):
            xr, xi = conv(xr, xi)
            xr, xi = _cplx_block_norm_film(xr, xi, film, cond, self.act)
            skips.append((xr, xi))

        h = torch.cat([xr, xi], dim=1)
        h = self.bot_film(_chan_ln(h), cond)
        xr, xi = h.chunk(2, dim=1)
        B, C, Fb, T = xr.shape
        seq = torch.cat([xr.reshape(B, C * Fb, T), xi.reshape(B, C * Fb, T)], dim=1)
        seq = seq.permute(2, 0, 1)  # [T, B, D]
        out, _ = self.lstm(seq)
        out = self.lstm_proj(out).permute(1, 2, 0)  # [B, D, T]
        out = out.reshape(B, 2, C, Fb, T)
        xr = xr + out[:, 0]
        xi = xi + out[:, 1]

        for idx, (convT, film) in enumerate(zip(self.dec, self.dec_film)):
            j = len(self.enc) - 1 - idx
            sr, si = skips[j]
            xr, xi = convT(torch.cat([xr, sr], dim=1), torch.cat([xi, si], dim=1))
            if idx < len(self.dec) - 1:
                xr, xi = _cplx_block_norm_film(xr, xi, film, cond, self.act)
            # final layer outputs raw logits (no norm/film) so zero weights
            # give the exact identity mask at init

        # [B, 1, 128, T] -> [B, T, 128], pad DC bin logits with zeros
        logit_re = xr[:, 0].transpose(1, 2)
        logit_im = xi[:, 0].transpose(1, 2)
        m_re = 1.0 + torch.tanh(F.pad(logit_re, (1, 0)))
        m_im = torch.tanh(F.pad(logit_im, (1, 0)))
        est_re = re * m_re - im * m_im
        est_im = re * m_im + im * m_re
        est_wave = self.basis.synthesis_frames(est_re, est_im, mix.shape[1])
        return est_wave, est_re, est_im, m_re, m_im

    # ------------------------------------------------------------------
    # Streaming state cache for CausalPDCCRN (one hop-sized frame per step)
    # ------------------------------------------------------------------
    def init_state_specs(self):
        """Ordered list of (state_name, shape) for batch=1 streaming."""
        D = self.basis.delay
        specs = [("stft_hist", (1, D)), ("ola_carry", (1, D))]
        for i, c in enumerate(self._enc_in_c):
            fi = self._enc_in_f[i]
            specs.append((f"enc{i}_re", (1, c, fi, 1)))
            specs.append((f"enc{i}_im", (1, c, fi, 1)))
        specs.append(("lstm_h", (1, 1, self.rnn_hidden)))
        specs.append(("lstm_c", (1, 1, self.rnn_hidden)))
        return specs

    def init_states(self, batch: int = 1, device=None, dtype=torch.float32):
        dev = device if device is not None else self.feat_mean.device if hasattr(self, "feat_mean") else torch.device("cpu")
        out = {}
        for name, shape in self.init_state_specs():
            sh = list(shape)
            if name in ("lstm_h", "lstm_c"):
                sh[1] = batch
            else:
                sh[0] = batch
            out[name] = torch.zeros(sh, device=dev, dtype=dtype)
        return out

    def step(self, mix_block: torch.Tensor, emb: torch.Tensor, states: dict):
        """mix_block: [B, hop]; states: dict from init_states().

        Returns (out_block [B, hop], ordered new_states dict).
        """
        re, im, new_hist = self.basis.step_analysis(mix_block, states["stft_hist"])
        cond = self.spk(emb)
        # [B, 1, F-1, 1]
        xr = re[:, 1:].unsqueeze(1).unsqueeze(-1)
        xi = im[:, 1:].unsqueeze(1).unsqueeze(-1)
        skips = []
        new_states = {"stft_hist": new_hist}
        for i, (conv, film) in enumerate(zip(self.enc, self.enc_film)):
            sr, si = states[f"enc{i}_re"], states[f"enc{i}_im"]
            # causal time concat then conv (time kernel = 2 -> 1 frame out)
            xr_in = torch.cat([sr, xr], dim=3)
            xi_in = torch.cat([si, xi], dim=3)
            yr = conv.r(xr_in) - conv.i(xi_in)
            yi = conv.i(xr_in) + conv.r(xi_in)
            xr, xi = _cplx_block_norm_film(yr, yi, film, cond, self.act)
            new_states[f"enc{i}_re"] = xr_in[:, :, :, -1:]
            new_states[f"enc{i}_im"] = xi_in[:, :, :, -1:]
            skips.append((xr, xi))

        h = torch.cat([xr, xi], dim=1)
        h = self.bot_film(_chan_ln(h), cond)
        xr, xi = h.chunk(2, dim=1)
        B, C, Fb, T = xr.shape  # T == 1
        seq = torch.cat([xr.reshape(B, C * Fb, 1), xi.reshape(B, C * Fb, 1)], dim=1)  # [B, D, 1]
        seq = seq.permute(2, 0, 1)  # [T=1, B, D]
        out, (h_n, c_n) = self.lstm(seq, (states["lstm_h"], states["lstm_c"]))
        out = self.lstm_proj(out).permute(1, 2, 0)  # [B, D, 1]
        out = out.reshape(B, 2, C, Fb, 1)
        xr = xr + out[:, 0]
        xi = xi + out[:, 1]
        new_states["lstm_h"] = h_n
        new_states["lstm_c"] = c_n

        for idx, (convT, film) in enumerate(zip(self.dec, self.dec_film)):
            j = len(self.enc) - 1 - idx
            sr, si = skips[j]
            xr, xi = convT(torch.cat([xr, sr], dim=1), torch.cat([xi, si], dim=1))
            if idx < len(self.dec) - 1:
                xr, xi = _cplx_block_norm_film(xr, xi, film, cond, self.act)

        # [B, 1, 128, 1] -> [B, 1, 128] -> pad DC bin -> [B, 1, 129]
        logit_re = xr[:, 0, :, 0]
        logit_im = xi[:, 0, :, 0]
        m_re = 1.0 + torch.tanh(F.pad(logit_re, (1, 0)))
        m_im = torch.tanh(F.pad(logit_im, (1, 0)))
        est_re = re * m_re - im * m_im
        est_im = re * m_im + im * m_re
        out_block, new_carry = self.basis.step_synthesis(est_re, est_im, states["ola_carry"])
        new_states["ola_carry"] = new_carry
        ordered = {name: new_states[name] for name, _ in CausalPDCCRN.init_state_specs(self)}
        return out_block, ordered
class CausalTFConv(nn.Module):
    def __init__(self, cin: int, cout: int, kt: int = 3, kf: int = 5,
                 stride_f: int = 1, groups: int = 1):
        super().__init__()
        self.kt = kt
        self.conv = nn.Conv2d(cin, cout, (kt, kf), stride=(1, stride_f),
                              padding=(0, kf // 2), groups=groups)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kt > 1:
            x = F.pad(x, (0, 0, self.kt - 1, 0))
        return self.conv(x)


class CausalTFBlock(nn.Module):
    def __init__(self, cin: int, cout: int, cond_dim: int, kt: int = 3, kf: int = 5,
                 stride_f: int = 1):
        super().__init__()
        self.conv = CausalTFConv(cin, cout, kt, kf, stride_f)
        self.film = FiLM(cond_dim, cout)
        self.act = nn.PReLU()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv(x)
        h = self.act(self.film(_chan_ln(h), cond))
        return h


class AttentionGate(nn.Module):
    def __init__(self, cs: int, cd: int, ch: int = 32):
        super().__init__()
        self.ws = nn.Conv2d(cs, ch, 1)
        self.wd = nn.Conv2d(cd, ch, 1)
        self.psi = nn.Conv2d(ch, 1, 1)

    def forward(self, skip: torch.Tensor, dec: torch.Tensor) -> torch.Tensor:
        if dec.shape[-1] != skip.shape[-1]:
            dec = F.interpolate(dec, size=skip.shape[-2:], mode="nearest")
        a = torch.sigmoid(self.psi(F.relu(self.ws(skip) + self.wd(dec))))
        return skip * a


class CausalPDCAttUNet(nn.Module):
    def __init__(self, cfg: CandidateConfig = CandidateConfig(),
                 channels=(32, 48, 64, 96), rnn_hidden: int = 128):
        super().__init__()
        self.cfg = cfg
        self.basis = STFTBasis(cfg.n_fft, cfg.hop)
        self.n_bins = cfg.n_bins
        self.spk = SpeakerMLP(cfg.spk_dim, cfg.cond_dim)
        self.register_buffer("feat_mean", torch.tensor(cfg.feat_mean, dtype=torch.float32))
        self.register_buffer("feat_std", torch.tensor(cfg.feat_std, dtype=torch.float32))

        self.stem = CausalTFBlock(3, channels[0], cfg.cond_dim, kt=3, kf=5)
        self.enc = nn.ModuleList()
        cin = channels[0]
        for i, c in enumerate(channels[1:]):
            self.enc.append(CausalTFBlock(cin, c, cfg.cond_dim, kt=3, kf=5, stride_f=2))
            cin = c
        # after len(channels)-1 downsamples (stride 2, k=5, pad=2)
        fb = self.n_bins
        for _ in range(len(channels) - 1):
            fb = (fb + 1) // 2
        self.fb = fb
        rnn_in = cin * fb
        self.bot_film = FiLM(cfg.cond_dim, cin)
        self.gru = nn.GRU(rnn_in, rnn_hidden, num_layers=1, batch_first=True)
        self.gru_proj = nn.Linear(rnn_hidden, rnn_in)

        self.dec_conv = nn.ModuleList()
        self.dec_up = nn.ModuleList()
        self.gates = nn.ModuleList()
        self.dec_film = nn.ModuleList()
        # decoder from deepest to stem level
        for i in range(len(channels) - 1, 0, -1):
            cd = channels[i]
            cs = channels[i - 1]
            self.dec_up.append(CausalTFConv(cd, cs, kt=1, kf=1))
            self.gates.append(AttentionGate(cs, cs, ch=32))
            self.dec_conv.append(CausalTFBlock(2 * cs, cs, cfg.cond_dim, kt=3, kf=5))
            self.dec_film.append(FiLM(cfg.cond_dim, cs))
        self.out_conv = CausalTFConv(channels[0], channels[0], kt=3, kf=5)
        self.out_film = FiLM(cfg.cond_dim, channels[0])
        self.out_head = nn.Conv2d(channels[0], 2, (3, 1), padding=(0, 0))
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)
        self.act = nn.PReLU()

    def forward_full(self, mix: torch.Tensor, emb: torch.Tensor):
        re, im = self.basis.analysis_frames(mix)
        mag = torch.sqrt(re * re + im * im + 1e-8)
        lm = (torch.log(mag + 1e-4) - self.feat_mean) / (self.feat_std + 1e-6)
        feat = torch.stack([lm, re / mag, im / mag], dim=1)  # [B,3,T,F]

        cond = self.spk(emb)
        h0 = self.stem(feat, cond)
        skips = [h0]
        h = h0
        for blk in self.enc:
            h = blk(h, cond)
            skips.append(h)
        # bottleneck GRU
        B, C, T, Fb = h.shape
        h = self.bot_film(_chan_ln(h), cond)
        seq = h.permute(0, 2, 1, 3).reshape(B, T, C * Fb)
        g, _ = self.gru(seq)
        g = self.gru_proj(g).reshape(B, T, C, Fb).permute(0, 2, 1, 3)
        h = h + g
        # decoder
        for i, (up, gate, blk, film) in enumerate(zip(self.dec_up, self.gates, self.dec_conv, self.dec_film)):
            cs = skips[-2 - i]
            h = up(h)
            # upsample frequency to match skip
            if h.shape[-1] != cs.shape[-1]:
                h = F.interpolate(h, size=cs.shape[-2:], mode="nearest")
            h = gate(cs, h)
            h = blk(torch.cat([cs, h], dim=1), cond)
        h = self.out_film(_chan_ln(self.out_conv(h)), cond)
        h = F.pad(h, (0, 0, 2, 0))  # causal time kernel 3
        logits = self.out_head(h)  # [B,2,T,F]
        m_re = 1.0 + torch.tanh(logits[:, 0])
        m_im = torch.tanh(logits[:, 1])
        est_re = re * m_re - im * m_im
        est_im = re * m_im + im * m_re
        est_wave = self.basis.synthesis_frames(est_re, est_im, mix.shape[1])
        return est_wave, est_re, est_im, m_re, m_im


# ----------------------------------------------------------------------------
# Shared feature front-end for BSRNN / GTCRN
# ----------------------------------------------------------------------------
class SpectralFeatures(nn.Module):
    def __init__(self, feat_mean: float = 0.0, feat_std: float = 1.0):
        super().__init__()
        self.register_buffer("feat_mean", torch.tensor(feat_mean, dtype=torch.float32))
        self.register_buffer("feat_std", torch.tensor(feat_std, dtype=torch.float32))

    def forward(self, re: torch.Tensor, im: torch.Tensor):
        mag = torch.sqrt(re * re + im * im + 1e-8)
        lm = (torch.log(mag + 1e-4) - self.feat_mean) / (self.feat_std + 1e-6)
        cos_p = re / mag
        sin_p = im / mag
        return mag, torch.stack([lm, cos_p, sin_p], dim=1)  # [B,3,T,F]


# ----------------------------------------------------------------------------
# BSRNN-causal: band-split RNN with shared band GRU + within-frame band BiGRU
# ----------------------------------------------------------------------------
BAND_EDGES_DEFAULT = [0, 2, 4, 6, 10, 14, 18, 24, 32, 40, 48, 60, 72, 84, 96, 112, 129]


class CausalBSRNN(nn.Module):
    def __init__(self, cfg: CandidateConfig = CandidateConfig(), hidden: int = 64,
                 band_edges: List[int] = None):
        super().__init__()
        self.cfg = cfg
        self.basis = STFTBasis(cfg.n_fft, cfg.hop)
        self.n_bins = cfg.n_bins
        self.spk = SpeakerMLP(cfg.spk_dim, cfg.cond_dim)
        self.feats = SpectralFeatures(cfg.feat_mean, cfg.feat_std)
        edges = band_edges or BAND_EDGES_DEFAULT
        self.edges = edges
        self.n_bands = len(edges) - 1
        self.hidden = hidden

        self.in_proj = nn.ModuleList()
        self.out_proj = nn.ModuleList()
        self.band_emb = nn.Parameter(torch.zeros(self.n_bands, hidden))
        for b in range(self.n_bands):
            w = edges[b + 1] - edges[b]
            self.in_proj.append(nn.Linear(3 * w, hidden))
            lin = nn.Linear(hidden, 2 * w)
            # identity mask at initialisation (logits = 0 -> mask = 1 + 0j)
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
            self.out_proj.append(lin)

        self.band_film = FiLM(cfg.cond_dim, hidden)
        self.band_gru = nn.GRU(hidden, hidden, num_layers=1, batch_first=True)
        self.band_gru_film = FiLM(cfg.cond_dim, hidden)
        self.band_proj = nn.Linear(hidden, hidden)
        self.band_norm = nn.LayerNorm(hidden)

        self.frame_film = FiLM(cfg.cond_dim, hidden)
        self.frame_gru = nn.GRU(hidden, hidden // 2, num_layers=1, batch_first=True,
                                bidirectional=True)
        self.frame_proj = nn.Linear(hidden, hidden)

        self.pre = CausalTFBlock(3, hidden, cfg.cond_dim, kt=3, kf=3)
        self.post = CausalTFBlock(hidden, hidden, cfg.cond_dim, kt=3, kf=3)
        self.band_gain = nn.Parameter(torch.zeros(self.n_bands, hidden))
        self.act = nn.PReLU()

    def forward_full(self, mix: torch.Tensor, emb: torch.Tensor):
        re, im = self.basis.analysis_frames(mix)
        mag, feat = self.feats(re, im)  # [B,3,T,F]
        cond = self.spk(emb)
        B, T, Fb = re.shape
        # per-band features
        bands = []
        for b in range(self.n_bands):
            lo, hi = self.edges[b], self.edges[b + 1]
            fb = feat[:, :, :, lo:hi].permute(0, 2, 1, 3).reshape(B, T, 3 * (hi - lo))
            bands.append(fb)
        xb = torch.stack([self.in_proj[b](bands[b]) for b in range(self.n_bands)], dim=2)  # [B,T,Bn,H]
        # FiLM expects channel dim=1: use [B, H, T, Bn]
        xc = xb.permute(0, 3, 1, 2)
        xc = self.act(self.band_film(_chan_ln(xc), cond))
        xb = xc.permute(0, 2, 3, 1)  # back to [B,T,Bn,H]
        # shared band GRU over time for each band
        xr = xb + self.band_emb[None, None, :, :]
        xr = xr.reshape(B * self.n_bands, T, self.hidden)
        gb, _ = self.band_gru(xr)
        gb = self.band_proj(gb).reshape(B, self.n_bands, T, self.hidden).permute(0, 2, 1, 3)
        xc = (xb + gb).permute(0, 3, 1, 2)
        xc = self.act(self.band_gru_film(_chan_ln(xc), cond))
        xb = xc.permute(0, 2, 3, 1)
        # within-frame band BiGRU
        xc = self.frame_film(xb.permute(0, 3, 1, 2), cond).permute(0, 2, 3, 1)  # [B,T,Bn,H]
        xf = xc.reshape(B * T, self.n_bands, self.hidden)
        gf, _ = self.frame_gru(xf)
        gf = self.frame_proj(gf.reshape(B, T, self.n_bands, self.hidden))
        xb = self.act(xc + gf)
        # band-split output -> mask logits [B,T,F]
        logits = torch.zeros(B, T, 2, Fb, device=mix.device, dtype=xb.dtype)
        for b in range(self.n_bands):
            lo, hi = self.edges[b], self.edges[b + 1]
            lo_out = self.out_proj[b](xb[:, :, b, :]).reshape(B, T, 2, hi - lo)
            logits[:, :, :, lo:hi] = lo_out
        logit_re = logits[:, :, 0]
        logit_im = logits[:, :, 1]
        m_re = 1.0 + torch.tanh(logit_re)
        m_im = torch.tanh(logit_im)
        est_re = re * m_re - im * m_im
        est_im = re * m_im + im * m_re
        est_wave = self.basis.synthesis_frames(est_re, est_im, mix.shape[1])
        return est_wave, est_re, est_im, m_re, m_im


# ----------------------------------------------------------------------------
# GTCRN-style: ERB subband encoder/decoder with causal grouped conv + GRU
# ----------------------------------------------------------------------------
def _erb_matrix(n_bins: int = 129, n_bands: int = 32, sr: int = 16000, n_fft: int = 256):
    """Fixed triangular ERB-like band matrix [n_bands, n_bins]."""
    import math
    def hz2erb(f):
        return 21.4 * math.log10(1.0 + f / 229.0)
    def erb2hz(e):
        return 229.0 * (10.0 ** (e / 21.4) - 1.0)
    emax = hz2erb(sr / 2)
    edges = [erb2hz(emax * i / n_bands) for i in range(n_bands + 1)]
    freqs = [k * sr / n_fft for k in range(n_bins)]
    M = torch.zeros(n_bands, n_bins)
    for b in range(n_bands):
        lo, ce, hi = edges[b], 0.5 * (edges[b] + edges[b + 1]), edges[b + 1]
        for k, f in enumerate(freqs):
            if lo <= f <= ce and ce > lo:
                M[b, k] = (f - lo) / (ce - lo)
            elif ce < f <= hi and hi > ce:
                M[b, k] = (hi - f) / (hi - ce)
        s = M[b].sum()
        if s > 0:
            M[b] /= s
    return M


class CausalGTCRN(nn.Module):
    def __init__(self, cfg: CandidateConfig = CandidateConfig(),
                 erb_bands: int = 32, hidden: int = 48):
        super().__init__()
        self.cfg = cfg
        self.basis = STFTBasis(cfg.n_fft, cfg.hop)
        self.n_bins = cfg.n_bins
        self.spk = SpeakerMLP(cfg.spk_dim, cfg.cond_dim)
        self.feats = SpectralFeatures(cfg.feat_mean, cfg.feat_std)
        self.register_buffer("erb_mat", _erb_matrix(cfg.n_bins, erb_bands))
        self.n_bands = erb_bands

        # ERB domain encoder: 32 -> 16 -> 8 (freq stride 2), channels 3->24->32->48
        c0, c1, c2 = 24, 32, hidden
        self.enc0 = CausalTFBlock(3, c0, cfg.cond_dim, kt=3, kf=3)
        self.enc1 = CausalTFBlock(c0, c1, cfg.cond_dim, kt=3, kf=3, stride_f=2)
        self.enc2 = CausalTFBlock(c1, c2, cfg.cond_dim, kt=3, kf=3, stride_f=2)
        fb = erb_bands // 4  # 8
        self.fb = fb
        self.bot_film = FiLM(cfg.cond_dim, c2)
        self.gru = nn.GRU(c2 * fb, 96, num_layers=1, batch_first=True)
        self.gru_proj = nn.Linear(96, c2 * fb)
        # decoder: 8 -> 16 -> 32
        self.dec1 = CausalTFBlock(c2 + c1, c1, cfg.cond_dim, kt=3, kf=3)
        self.dec0 = CausalTFBlock(c1 + c0, c0, cfg.cond_dim, kt=3, kf=3)
        self.up1 = nn.ConvTranspose2d(c2, c2, (1, 4), stride=(1, 2), padding=(0, 1))
        self.up0 = nn.ConvTranspose2d(c1, c1, (1, 4), stride=(1, 2), padding=(0, 1))
        self.head = nn.Conv2d(c0, 2, (3, 1), padding=(0, 0))
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        # NOTE: keep refine non-zero-initialised, otherwise its zero weights
        # block the gradient to `head` and the whole model stays at identity.
        self.refine = CausalTFConv(2, 2, kt=3, kf=5, groups=1)
        n_ref = self.refine.conv.out_channels * self.refine.conv.in_channels * 3 * 5
        nn.init.normal_(self.refine.conv.weight, mean=0.0, std=(1.0 / n_ref) ** 0.5 * 0.1)
        nn.init.zeros_(self.refine.conv.bias)
        self.act = nn.PReLU()

    def forward_full(self, mix: torch.Tensor, emb: torch.Tensor):
        re, im = self.basis.analysis_frames(mix)
        mag, feat = self.feats(re, im)  # [B,3,T,129]
        cond = self.spk(emb)
        # ERB compression: [B,3,T,129] @ [129,32] -> [B,3,T,32]
        h = feat @ self.erb_mat.transpose(0, 1)
        h0 = self.enc0(h, cond)
        h1 = self.enc1(h0, cond)
        h2 = self.enc2(h1, cond)
        B, C, T, Fb = h2.shape
        hb = self.bot_film(_chan_ln(h2), cond)
        seq = hb.permute(0, 2, 1, 3).reshape(B, T, C * Fb)
        g, _ = self.gru(seq)
        g = self.gru_proj(g).reshape(B, T, C, Fb).permute(0, 2, 1, 3)
        h2 = h2 + g
        # decoder with skips (freq upsample x2 each)
        d = self.up1(h2)
        d = self.dec1(torch.cat([d, h1], dim=1), cond)
        d = self.up0(d)
        d = self.dec0(torch.cat([d, h0], dim=1), cond)
        logits_erb = self.head(F.pad(self.act(d), (0, 0, 2, 0)))  # [B,2,T,32]
        # decode ERB mask logits to bins: [B,2,T,32] @ [32,129]
        logits = logits_erb @ self.erb_mat  # [B,2,T,129]
        logits = self.refine(logits)  # extra causal refinement (pads time internally)
        m_re = 1.0 + torch.tanh(logits[:, 0])
        m_im = torch.tanh(logits[:, 1])
        est_re = re * m_re - im * m_im
        est_im = re * m_im + im * m_re
        est_wave = self.basis.synthesis_frames(est_re, est_im, mix.shape[1])
        return est_wave, est_re, est_im, m_re, m_im


# ----------------------------------------------------------------------------
def build_candidate(name: str, cfg: CandidateConfig, **kwargs) -> nn.Module:
    name = name.lower()
    if name == 'voice_mask_window':
        from .voice_window import VoiceMaskWindow
        return VoiceMaskWindow(cfg)
    if name == 'voice_mask_long':
        from .voice_mask_plus import VoiceMaskLong
        return VoiceMaskLong(cfg)
    if name == 'voice_mask_plus':
        from .voice_mask_plus import VoiceMaskPlus
        return VoiceMaskPlus(cfg)
    if name == 'voice_mask':
        from .voice_mask import VoiceMask
        return VoiceMask(cfg)
    if name == 'voice_solo':
        from .voice_solo import VoiceSolo
        return VoiceSolo(cfg)
    if name == 'solo':
        from .solo import Solo
        return Solo(cfg)
    if name == "pdccrn":
        return CausalPDCCRN(cfg, **kwargs)
    if name == "pdcattunet":
        return CausalPDCAttUNet(cfg)
    if name == "bsrnns":
        return CausalBSRNN(cfg)
    if name == "gtcrn":
        return CausalGTCRN(cfg)
    raise ValueError(f"unknown candidate model: {name}")
