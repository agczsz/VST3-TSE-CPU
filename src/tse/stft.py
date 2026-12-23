"""Causal (streaming-compatible) STFT / ISTFT implemented with fixed basis matrices.

Design
------
* Frame length N = 256 (16 ms @ 16 kHz), hop H = 64 (4 ms), Hann window.
* Analysis frames are *causal*: a frame ending at block m is
      concat(history of N-H samples, current block of H samples)
  so no future samples are ever touched.
* Synthesis uses overlap-add with an explicit carry state of length N-H.
* Identity reconstruction yields `y_pad = [zeros(N-H), x]`, i.e. a fixed
  algorithmic delay of D = N - H = 192 samples (12 ms @ 16 kHz).
* Offline (full-sequence) and streaming (block-by-block) code paths share the
  same basis buffers and are numerically identical up to floating-point noise.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn


class STFTBasis(nn.Module):
    def __init__(self, n_fft: int = 256, hop: int = 64):
        super().__init__()
        assert n_fft % hop == 0, "n_fft must be an integer multiple of hop"
        self.n_fft = n_fft
        self.hop = hop
        self.n_bins = n_fft // 2 + 1
        self.overlap = n_fft // hop  # number of overlap blocks (4 for 256/64)
        self.delay = n_fft - hop

        window = torch.hann_window(n_fft, periodic=True)
        n = torch.arange(n_fft, dtype=torch.float64)
        k = torch.arange(self.n_bins, dtype=torch.float64)
        ang = 2.0 * math.pi * k[:, None] * n[None, :] / n_fft

        # analysis basis: real and imag parts of rfft of a windowed frame
        anal_re = torch.cos(ang) * window.to(torch.float64)[None, :]
        anal_im = -torch.sin(ang) * window.to(torch.float64)[None, :]
        anal_basis = torch.cat([anal_re, anal_im], dim=0).to(torch.float32)  # [2F, N]

        # inverse basis: irfft of each unit spectrum component
        inv_rows = []
        for i in range(self.n_bins):
            spec = torch.zeros(self.n_bins, dtype=torch.complex128)
            spec[i] = 1.0
            inv_rows.append(torch.fft.irfft(spec, n=n_fft))
        for i in range(self.n_bins):
            spec = torch.zeros(self.n_bins, dtype=torch.complex128)
            spec[i] = 1.0j
            inv_rows.append(torch.fft.irfft(spec, n=n_fft))
        inv_basis = torch.stack(inv_rows, dim=0).to(torch.float32)  # [2F, N]

        # COLA normalization so that overlap-adding analysis*synthesis gives 1.
        w2 = (window.to(torch.float64) ** 2)
        cola = torch.zeros(n_fft, dtype=torch.float64)
        for m in range(self.overlap):
            cola += torch.roll(w2, shifts=m * hop)
        # cola is constant for Hann with hop = N/4 (except tiny boundary wrap)
        cola_const = cola.mean()
        synth_window = window * (1.0 / cola_const)

        inv_basis_windowed = (inv_basis * synth_window[None, :]).to(torch.float32)
        self.register_buffer("anal_basis", anal_basis)
        self.register_buffer("inv_basis", inv_basis_windowed)

    # ------------------------------------------------------------------
    # Offline (full-sequence causal) helpers
    # ------------------------------------------------------------------
    def analysis_frames(self, x: torch.Tensor):
        """x: [B, T] (T multiple of hop) -> (re, im): [B, Tf, F] causal frames."""
        b, t = x.shape
        assert t % self.hop == 0, f"sequence length {t} must be a multiple of hop {self.hop}"
        pad = torch.zeros(b, self.delay, device=x.device, dtype=x.dtype)
        x_pad = torch.cat([pad, x], dim=1)
        tf = t // self.hop
        frames = x_pad.unfold(dimension=1, size=self.n_fft, step=self.hop)  # [B, Tf, N]
        spec = frames @ self.anal_basis.transpose(0, 1)  # [B, Tf, 2F]
        re, im = spec.split(self.n_bins, dim=-1)
        return re, im

    def synthesis_frames(self, re: torch.Tensor, im: torch.Tensor, length: int):
        """re/im: [B, Tf, F] -> y_delayed: [B, length] (first `length` OLA samples)."""
        b, tf, f = re.shape
        spec = torch.cat([re, im], dim=-1)  # [B, Tf, 2F]
        frames = spec @ self.inv_basis  # [B, Tf, N]
        return self.ola_frames(frames, length)

    def ola_frames(self, frames: torch.Tensor, length: int):
        """frames: [B, Tf, N] -> overlap-added signal, first `length` samples."""
        b, tf, n_fft = frames.shape
        h = self.hop
        k = self.overlap
        chunks = frames.reshape(b, tf, k, h)  # [B, Tf, K, H]
        n_blocks = tf + k - 1
        out = torch.zeros(b, n_blocks, h, device=frames.device, dtype=frames.dtype)
        for j in range(k):
            out[:, j : j + tf, :] += chunks[:, :, j, :]  # [B, Tf, H]
        y = out.reshape(b, n_blocks * h)
        return y[:, :length]

    # ------------------------------------------------------------------
    # Streaming (one block of hop samples per step) helpers
    # ------------------------------------------------------------------
    def step_analysis(self, block: torch.Tensor, hist: torch.Tensor):
        """block: [B, H], hist: [B, N-H] -> re/im [B, F], new_hist [B, N-H]."""
        frame = torch.cat([hist, block], dim=-1)  # [B, N]
        spec = frame @ self.anal_basis.transpose(0, 1)  # [B, 2F]
        re, im = spec[:, : self.n_bins], spec[:, self.n_bins :]
        new_hist = frame[:, self.hop :]  # last N-H samples
        return re, im, new_hist

    def step_synthesis(self, re: torch.Tensor, im: torch.Tensor, carry: torch.Tensor):
        """re/im: [B, F], carry: [B, (K-1)*H] -> out_block [B, H], new_carry."""
        b = re.shape[0]
        h = self.hop
        k = self.overlap
        spec = torch.cat([re, im], dim=-1)  # [B, 2F]
        frame = spec @ self.inv_basis  # [B, N]
        s = frame.reshape(b, k, h)  # chunks j=0..K-1
        out = carry[:, :h] + s[:, 0, :]
        # shift pending blocks one hop left, then add chunks 1..K-1
        shifted = torch.cat([carry[:, h:], torch.zeros_like(carry[:, :h])], dim=1)
        new_carry = shifted + s[:, 1:, :].reshape(b, (k - 1) * h)
        return out, new_carry
