"""Reference fixed-speaker TSE training script.

This is a compact, dataset-agnostic example of the staged training approach used
for the CPU VST3 models. It expects dry, 16 kHz-compatible mono speech folders
and trains a causal voice-mask checkpoint that can be exported by
`vst3/prepare_cpu.py`.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.tse.models_candidates import CandidateConfig, build_candidate

SR = 16000
HOP = 64


def audio_files(path: Path) -> list[Path]:
    files = sorted(
        p for p in path.rglob("*") if p.suffix.lower() in {".wav", ".flac"}
    )
    if not files:
        raise FileNotFoundError(f"no WAV/FLAC files found under {path}")
    return files


def read_audio(path: Path) -> np.ndarray:
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    if rate != SR:
        divisor = math.gcd(int(rate), SR)
        mono = resample_poly(mono, SR // divisor, int(rate) // divisor)
    if not np.isfinite(mono).all():
        raise ValueError(f"non-finite samples in {path}")
    return mono.astype(np.float32)


class Bank:
    def __init__(self, files: list[Path], length: int, device: torch.device):
        waves = []
        for path in files:
            wave = read_audio(path)
            if len(wave) < length:
                wave = np.tile(wave, math.ceil(length / len(wave)))[:length]
            waves.append(wave)
        self.lengths = torch.tensor(
            [len(wave) for wave in waves], device=device, dtype=torch.long
        )
        self.starts = self.lengths.cumsum(0) - self.lengths
        self.wave = torch.from_numpy(np.concatenate(waves)).to(device)
        self.segment = length
        self.device = device

    def sample(self, count: int) -> torch.Tensor:
        ids = torch.randint(len(self.lengths), (count,), device=self.device)
        span = self.lengths[ids] - self.segment + 1
        offsets = (torch.rand(count, device=self.device) * span).long()
        indexes = (
            self.starts[ids] + offsets
        )[:, None] + torch.arange(self.segment, device=self.device)
        return self.wave[indexes]

    def optional(self, count: int) -> torch.Tensor | None:
        return self.sample(count) if self is not None else None


def unit(x: torch.Tensor) -> torch.Tensor:
    return x / x.square().mean(1, keepdim=True).sqrt().clamp_min(1e-7)


def rand(count: int, device: torch.device) -> torch.Tensor:
    return torch.rand(count, 1, device=device)


def make_batch(
    target: Bank,
    interferer: Bank,
    noise: Bank | None,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if batch_size % 4:
        raise ValueError("batch size must be divisible by four")
    device = target.device
    length = target.segment
    k = batch_size // 4
    target_wave = target.sample(batch_size)
    other_wave = interferer.sample(batch_size)

    # Four equally weighted cases: target only, interferer only, overlap, turns.
    other_wave[:k] = 0
    target_wave[k : 2 * k] = 0
    t = torch.arange(length, device=device)[None]
    edge = length * (0.2 + 0.6 * rand(k, device))
    width = torch.where(rand(k, device) < 0.7, 1.0, 64 + 384 * rand(k, device))
    direction = torch.where(rand(k, device) < 0.5, 1.0, -1.0)
    delta = (t - edge) * direction
    target_wave[3 * k :] *= (delta / width).clamp(0, 1)
    other_wave[3 * k :] *= ((-delta) / width).clamp(0, 1)

    other_wave *= 10 ** ((4 - 16 * rand(batch_size, device)) / 20)
    mix = target_wave + other_wave
    if noise is not None:
        bg = unit(noise.sample(batch_size) + torch.randn_like(mix) * 0.25 * rand(batch_size, device))
        mix += bg * mix.square().mean(1, keepdim=True).sqrt() * 10 ** (-0.4 - 1.2 * rand(batch_size, device)) * (rand(batch_size, device) < 0.5)

    scale = 10 ** (-2 + 1.2 * rand(batch_size, device)) / mix.square().mean(1, keepdim=True).sqrt().clamp_min(0.1)
    return mix * scale, target_wave * scale, other_wave * scale


def supervision(
    mix: torch.Tensor,
    target: torch.Tensor,
    interferer: torch.Tensor,
    offset: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    def power(x: torch.Tensor) -> torch.Tensor:
        return x.reshape(len(x), -1, HOP).square().mean(-1)

    target_power = power(target)
    other_power = power(interferer)
    context = F.avg_pool1d(target_power[:, None], 7, 1, 3)[:, 0]
    other_context = F.avg_pool1d(other_power[:, None], 7, 1, 3)[:, 0]
    keep = (context > other_context * 0.012) & (
        context > target_power.amax(1, keepdim=True) * 1e-5
    )
    inactive = (target_power == 0) & (other_power > 1e-10)
    boundary = F.max_pool1d(F.pad(inactive.float()[:, None], (1, 6)), 8, 1)[:, 0] > 0
    labels = keep & ~boundary
    strength = power(unit(mix)).sqrt().clamp_max(3.0)
    weight = (0.5 + strength) * (1 + 1.8 * inactive + 3 * (boundary & keep))
    return labels[:, :-offset].float(), weight[:, :-offset]


def objective(
    model: torch.nn.Module,
    mix: torch.Tensor,
    target: torch.Tensor,
    interferer: torch.Tensor,
) -> torch.Tensor:
    re, im, mask, logits = model.masks(mix)
    look = model.look
    target_re, target_im = model.basis.analysis_frames(target)
    target_re, target_im = target_re[:, :-look], target_im[:, :-look]

    voice = (target_re.square() + target_im.square() + 1e-9).sqrt()
    other = ((re - target_re).square() + (im - target_im).square() + 1e-9).sqrt()
    ideal = voice.square() / (voice.square() + other.square() + 1e-7)
    energy = (voice + other).detach()
    relative = energy / energy.mean((1, 2), keepdim=True).clamp_min(1e-6)

    loss = 4 * (((mask - ideal).square()) * relative.clamp_max(60).sqrt()).mean()
    residual = (mask * re - target_re).square() + (mask * im - target_im).square()
    ratio = residual.mean((1, 2)) / (re.square() + im.square()).mean((1, 2)).clamp_min(1e-7)
    loss = loss + 0.16 * (ratio + 0.001).log().mean() + 0.16 * ratio.sqrt().mean()

    labels, weight = supervision(mix, target, interferer, model.detector.offset)
    pred = logits[:, model.detector.offset :]
    loss = loss + 0.18 * (F.binary_cross_entropy_with_logits(pred, labels, reduction="none") * weight).mean()
    if hasattr(model, "guard"):
        guard_labels, guard_weight = supervision(
            mix, target, interferer, model.guard.offset
        )
        guard_pred = model.guard(mix)[:, model.guard.offset :]
        loss = loss + 0.25 * (F.binary_cross_entropy_with_logits(guard_pred, guard_labels, reduction="none") * guard_weight).mean()
    return loss


def save(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-dir", type=Path, required=True)
    parser.add_argument("--interferer-dir", type=Path, required=True)
    parser.add_argument("--noise-dir", type=Path)
    parser.add_argument("--val-target-dir", type=Path)
    parser.add_argument("--val-interferer-dir", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "train")
    parser.add_argument("--model", default="voice_mask_long", choices=["voice_mask", "voice_mask_plus", "voice_mask_long"])
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    length = max(HOP * 32, int(round(args.seconds * SR / HOP)) * HOP)

    target = Bank(audio_files(args.target_dir), length, device)
    interferer = Bank(audio_files(args.interferer_dir), length, device)
    noise = Bank(audio_files(args.noise_dir), length, device) if args.noise_dir else None

    cfg = CandidateConfig(n_fft=512, hop=HOP, n_bins=257, spk_dim=192, cond_dim=256)
    model = build_candidate(args.model, cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.lr * 0.1)
    start_epoch = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"])
        start_epoch = int(checkpoint.get("epoch", 0))

    validation = None
    if args.val_target_dir and args.val_interferer_dir:
        validation = make_batch(
            Bank(audio_files(args.val_target_dir), length, device),
            Bank(audio_files(args.val_interferer_dir), length, device),
            noise,
            args.batch_size,
        )

    args.out.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    for epoch in range(start_epoch + 1, args.epochs + 1):
        model.train()
        total = 0.0
        for _ in range(args.steps):
            mix, target_wave, other_wave = make_batch(
                target, interferer, noise, args.batch_size
            )
            loss = objective(model, mix, target_wave, other_wave)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach())
        scheduler.step()

        model.eval()
        if validation is None:
            metric = total / args.steps
        else:
            with torch.no_grad():
                metric = float(objective(model, *validation))
        payload = {
            "model_name": args.model,
            "cfg": vars(cfg),
            "model": {k: v.cpu() for k, v in model.state_dict().items()},
            "epoch": epoch,
            "loss": metric,
            "args": vars(args),
        }
        save(args.out / "last.pt", payload)
        if metric < best:
            best = metric
            save(args.out / "best.pt", payload)
        print(f"epoch={epoch} loss={metric:.5f} best={best:.5f}", flush=True)


if __name__ == "__main__":
    main()
