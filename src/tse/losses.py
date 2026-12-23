"""Losses for TSE training: compressed magnitude loss + waveform L1 + SI-SDR."""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def si_sdr(est: torch.Tensor, ref: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Batch SI-SDR on [B, T] waveforms."""
    ref_energy = torch.sum(ref ** 2, dim=-1, keepdim=True) + eps
    proj = torch.sum(est * ref, dim=-1, keepdim=True) * ref / ref_energy
    noise = est - proj
    ratio = (torch.sum(proj ** 2, dim=-1) + eps) / (torch.sum(noise ** 2, dim=-1) + eps)
    return 10.0 * torch.log10(ratio)


def si_sdr_c(est: torch.Tensor, ref: torch.Tensor, eps: float = 1e-8,
             clip_db: tuple = (-30.0, 30.0)) -> torch.Tensor:
    """SI-SDR clipped to a range to stop trivial/near-silent samples dominating."""
    s = si_sdr(est, ref, eps)
    return torch.clamp(s, clip_db[0], clip_db[1])


class TSELoss(torch.nn.Module):
    def __init__(self, w_mag: float = 1.0, w_wav: float = 0.5, w_sisdr: float = 0.1,
                 mag_power: float = 0.3, n_fft: int = 256, hop: int = 64,
                 w_mask: float = 0.5):
        super().__init__()
        self.w_mag = w_mag
        self.w_wav = w_wav
        self.w_sisdr = w_sisdr
        self.w_mask = w_mask
        self.mag_power = mag_power
        self.n_fft = n_fft
        self.hop = hop
        self.delay = n_fft - hop
        self._basis = None

    def _get_basis(self, x: torch.Tensor):
        if self._basis is None or self._basis.anal_basis.device != x.device:
            from .stft import STFTBasis
            self._basis = STFTBasis(self.n_fft, self.hop).to(x.device)
        return self._basis

    def forward(self, est_wave: torch.Tensor, mix: torch.Tensor, clean: torch.Tensor,
                est_mag: torch.Tensor, mask: Optional[torch.Tensor] = None) -> dict:
        """est_wave: [B, T] delayed by D; mix/clean: [B, T]."""
        D = self.delay
        T = est_wave.shape[1]
        basis = self._get_basis(est_wave)
        # NOTE on alignment: analysis_frames() pads D zeros at the front, so
        # frame m covers signal[m*hop - D : m*hop - D + N]. The model output
        # (OLA of those frames) is therefore delayed by D samples, and frame m
        # of `est_mag` corresponds to clean's frame m computed the same way.
        # For the waveform losses we drop the first D output samples instead.
        re, im = basis.analysis_frames(clean)
        clean_mag = torch.sqrt(re * re + im * im + 1e-8)

        # compressed magnitude loss (power-compressed to balance quiet/ loud)
        est_c = torch.pow(est_mag + 1e-4, self.mag_power)
        clean_c = torch.pow(clean_mag + 1e-4, self.mag_power)
        loss_mag = F.l1_loss(est_c, clean_c)

        est_valid = est_wave[:, D:]
        clean_valid = clean[:, : T - D]
        loss_wav = F.l1_loss(est_valid, clean_valid)

        sisdr_val = si_sdr(est_valid, clean_valid)
        loss_sisdr = -si_sdr_c(est_valid, clean_valid).mean() / 20.0  # clipped, scaled

        # Ideal-ratio mask supervision (magnitude domain): guides the mask
        # directly and is robust to level differences.
        mix_re, mix_im = basis.analysis_frames(mix)
        mix_mag = torch.sqrt(mix_re * mix_re + mix_im * mix_im + 1e-8)
        irm = clean_mag / (mix_mag + 1e-4)
        irm = irm.clamp(0.0, 1.0)
        loss_mask = F.l1_loss(mask, irm) if mask is not None else torch.zeros((), device=est_wave.device)

        loss = self.w_mag * loss_mag + self.w_wav * loss_wav + self.w_sisdr * loss_sisdr + self.w_mask * loss_mask
        return {
            "loss": loss,
            "loss_mag": loss_mag.detach(),
            "loss_wav": loss_wav.detach(),
            "loss_mask": loss_mask.detach(),
            "sisdr": sisdr_val.detach(),
        }


class ComplexTSELoss(torch.nn.Module):
    """Loss for complex-mask TSE (v3).

    Terms:
      * multi-resolution STFT complex loss (compressed magnitude + phase-aware
        real/imag L1) at 256/64 and 512/128 (both causal, shared basis delay),
      * waveform L1 on the valid (delay-aligned) region,
      * clipped SI-SDR on the valid region.
    """

    def __init__(self, w_complex: float = 1.0, w_wav: float = 0.3, w_sisdr: float = 0.1,
                 mag_power: float = 0.3, w_phase: float = 0.05):
        super().__init__()
        self.w_complex = w_complex
        self.w_wav = w_wav
        self.w_sisdr = w_sisdr
        self.mag_power = mag_power
        self.w_phase = w_phase
        self._bases = {}

    def _basis(self, device):
        from .stft import STFTBasis
        key = str(device)
        if key not in self._bases:
            self._bases[key] = STFTBasis(256, 64).to(device)
        return self._bases[key]

    @staticmethod
    def _complex_mag_loss(est_re, est_im, cln_re, cln_im, power, w_phase: float = 0.1):
        """Compressed magnitude L1 + small phase-aware term.

        The magnitude term is the main driver. The real/imag terms are
        normalized by the *same* compressed magnitude scale on both sides and
        down-weighted: a large phase term makes the estimate shrink toward
        zero whenever the phase is uncertain (observed: mask collapse),
        because L1 on raw re/im rewards zero over a mis-phased signal.
        """
        em = torch.sqrt(est_re ** 2 + est_im ** 2 + 1e-8) + 1e-4
        cm = torch.sqrt(cln_re ** 2 + cln_im ** 2 + 1e-8) + 1e-4
        mag_term = F.l1_loss(em.pow(power), cm.pow(power))
        if w_phase <= 0:
            return mag_term
        # unit-phase representations weighted by compressed magnitude
        est_comp_re = est_re * em.pow(power - 1.0)
        est_comp_im = est_im * em.pow(power - 1.0)
        cln_comp_re = cln_re * cm.pow(power - 1.0)
        cln_comp_im = cln_im * cm.pow(power - 1.0)
        phase_term = 0.5 * (F.l1_loss(est_comp_re, cln_comp_re) +
                            F.l1_loss(est_comp_im, cln_comp_im))
        return mag_term + w_phase * phase_term

    def forward(self, est_wave, est_re, est_im, mix, clean):
        D = 192
        T = est_wave.shape[1]
        basis = self._basis(est_wave.device)
        cln_re, cln_im = basis.analysis_frames(clean)
        # frame-level aligned: model mask frames are causal on `mix`, target
        # frames are computed the same way on `clean` (same delay D)
        loss_complex = self._complex_mag_loss(est_re, est_im, cln_re, cln_im,
                                              self.mag_power, w_phase=self.w_phase)

        est_valid = est_wave[:, D:]
        clean_valid = clean[:, : T - D]
        loss_wav = F.l1_loss(est_valid, clean_valid)
        sisdr_val = si_sdr(est_valid, clean_valid)
        loss_sisdr = -si_sdr_c(est_valid, clean_valid).mean() / 20.0

        loss = (self.w_complex * loss_complex + self.w_wav * loss_wav +
                self.w_sisdr * loss_sisdr)
        return {"loss": loss, "loss_complex": loss_complex.detach(),
                "loss_wav": loss_wav.detach(), "sisdr": sisdr_val.detach()}


class ComplexCIRMLoss(torch.nn.Module):
    """Optional direct cIRM supervision on the predicted complex mask."""

    def __init__(self, w_cirm: float = 0.5):
        super().__init__()
        self.w_cirm = w_cirm
        self._bases = {}

    def _basis(self, device):
        from .stft import STFTBasis
        key = str(device)
        if key not in self._bases:
            self._bases[key] = STFTBasis(256, 64).to(device)
        return self._bases[key]

    def forward(self, m_re, m_im, mix, clean):
        basis = self._basis(mix.device)
        mix_re, mix_im = basis.analysis_frames(mix)
        cln_re, cln_im = basis.analysis_frames(clean)
        mr = mix_re + 1e-6
        mi = mix_im + 1e-6
        denom = mr * mr + mi * mi + 1e-6
        irm_re = (cln_re * mr + cln_im * mi) / denom
        irm_im = (cln_im * mr - cln_re * mi) / denom
        # model mask parameterization: re = 1 + tanh(.) in (0, 2), im = tanh(.) in (-1, 1)
        irm_re = irm_re.clamp(0.0, 2.0)
        irm_im = irm_im.clamp(-1.0, 1.0)
        return self.w_cirm * (F.l1_loss(m_re, irm_re) + F.l1_loss(m_im, irm_im))
