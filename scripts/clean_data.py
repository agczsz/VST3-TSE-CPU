"""Sanitized reference data-cleaning pipeline for fixed-speaker TSE.

The script is intentionally dataset-agnostic. It converts speech to 16 kHz mono,
removes DC offset, optionally runs energy-based VAD, splits long recordings into
bounded segments, rejects silent/clipped/non-finite audio, and writes a JSON
manifest suitable for inspection before mixing.

Example:
    python scripts/clean_data.py --input data/raw --output data/clean
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus"}


def find_audio(input_dir: Path) -> list[Path]:
    files = sorted(
        path
        for path in input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
    )
    if not files:
        raise FileNotFoundError(f"no audio files found under {input_dir}")
    return files


def resample(x: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate == target_rate:
        return x
    divisor = math.gcd(int(source_rate), int(target_rate))
    up = target_rate // divisor
    down = int(source_rate) // divisor
    return resample_poly(x, up, down).astype(np.float32)


def decode_with_ffmpeg(path: Path, target_rate: int, ffmpeg: str | None) -> np.ndarray:
    if not ffmpeg:
        raise RuntimeError(
            f"cannot decode {path}; install ffmpeg or set FFMPEG_BIN"
        )
    command = [
        ffmpeg,
        "-v",
        "error",
        "-i",
        str(path),
        "-ac",
        "1",
        "-ar",
        str(target_rate),
        "-f",
        "f32le",
        "-",
    ]
    raw = subprocess.check_output(command)
    return np.frombuffer(raw, dtype=np.float32).copy()


def load_audio(path: Path, target_rate: int, ffmpeg: str | None) -> np.ndarray:
    try:
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
        mono = audio.mean(axis=1)
        mono = resample(mono.astype(np.float32), int(rate), target_rate)
    except Exception:
        mono = decode_with_ffmpeg(path, target_rate, ffmpeg)
    if mono.ndim != 1 or len(mono) < 64:
        raise ValueError("empty or invalid waveform")
    if not np.isfinite(mono).all():
        raise ValueError("contains NaN or Inf")
    return mono.astype(np.float32)


def energy_vad(
    x: np.ndarray,
    sample_rate: int,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
    relative_threshold: float = 0.08,
    absolute_floor_db: float = -50.0,
    min_speech_ms: float = 120.0,
    min_silence_ms: float = 250.0,
    pad_ms: float = 60.0,
) -> list[tuple[int, int]]:
    """Return speech regions using a small dependency-free energy VAD."""
    frame = int(sample_rate * frame_ms / 1000)
    hop = int(sample_rate * hop_ms / 1000)
    if len(x) < frame:
        return []
    count = 1 + (len(x) - frame) // hop
    windows = np.lib.stride_tricks.sliding_window_view(x, frame)[::hop][:count]
    energy = np.mean(windows ** 2, axis=1) + 1e-12
    energy_db = 10 * np.log10(energy)
    threshold_db = max(float(np.percentile(energy_db, 95)) - 35.0, absolute_floor_db)
    p95 = float(np.percentile(energy, 95))
    active = (energy_db > threshold_db) & (energy > relative_threshold * p95)

    def fill_runs(mask: np.ndarray, value: bool, min_length: int) -> None:
        index = 0
        while index < len(mask):
            if mask[index] != value:
                index += 1
                continue
            end = index
            while end < len(mask) and mask[end] == value:
                end += 1
            if value is False and index > 0 and end < len(mask) and end - index < min_length:
                mask[index:end] = True
            elif value is True and end - index < min_length:
                mask[index:end] = False
            index = end

    fill_runs(active, False, max(1, int(min_silence_ms / hop_ms)))
    fill_runs(active, True, max(1, int(min_speech_ms / hop_ms)))

    regions: list[tuple[int, int]] = []
    pad = int(sample_rate * pad_ms / 1000)
    index = 0
    while index < len(active):
        if not active[index]:
            index += 1
            continue
        end = index
        while end < len(active) and active[end]:
            end += 1
        start_sample = max(0, index * hop - pad)
        end_sample = min(len(x), (end - 1) * hop + frame + pad)
        if end_sample > start_sample:
            if regions and start_sample <= regions[-1][1]:
                regions[-1] = (regions[-1][0], max(regions[-1][1], end_sample))
            else:
                regions.append((start_sample, end_sample))
        index = end
    return regions


def rms_db(x: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9))


def peak_db(x: np.ndarray) -> float:
    return float(20 * np.log10(np.max(np.abs(x)) + 1e-9))


def clean_segments(
    x: np.ndarray,
    sample_rate: int,
    min_seconds: float,
    max_seconds: float,
    keep_silence: bool,
) -> list[np.ndarray]:
    regions = [(0, len(x))] if keep_silence else energy_vad(x, sample_rate)
    minimum = int(min_seconds * sample_rate)
    maximum = max(minimum, int(max_seconds * sample_rate))
    segments: list[np.ndarray] = []
    for start, end in regions:
        position = start
        while position < end:
            chunk = x[position : min(end, position + maximum)]
            if len(chunk) >= minimum:
                segments.append(chunk.copy())
            position += maximum
    return segments


def speaker_name(path: Path, input_dir: Path, use_parent: bool) -> str:
    if not use_parent:
        return "default"
    relative = path.relative_to(input_dir)
    return relative.parts[0] if len(relative.parts) > 1 else "default"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="raw audio directory")
    parser.add_argument("--output", type=Path, required=True, help="cleaned WAV directory")
    parser.add_argument("--manifest", type=Path, help="manifest JSON path (default: output/manifest.json)")
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--min-seconds", type=float, default=0.8)
    parser.add_argument("--max-seconds", type=float, default=10.0)
    parser.add_argument("--min-rms-db", type=float, default=-50.0)
    parser.add_argument("--max-peak-db", type=float, default=-0.1)
    parser.add_argument("--keep-silence", action="store_true", help="disable energy VAD")
    parser.add_argument("--no-speaker-from-parent", action="store_true")
    parser.add_argument("--subtype", default="PCM_16", help="soundfile WAV subtype (PCM_16 or FLOAT)")
    parser.add_argument("--ffmpeg", default=None, help="ffmpeg executable for MP3/M4A/AAC inputs")
    args = parser.parse_args()

    input_dir = args.input.expanduser().resolve()
    output_dir = args.output.expanduser().resolve()
    manifest_path = (args.manifest or output_dir / "manifest.json").expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg = args.ffmpeg or shutil.which("ffmpeg")
    files = find_audio(input_dir)
    manifest: list[dict] = []
    rejected = {"decode": 0, "silent": 0, "clipped": 0, "duplicate": 0}
    seen: set[str] = set()
    use_parent = not args.no_speaker_from_parent

    for file_index, path in enumerate(files, 1):
        speaker = speaker_name(path, input_dir, use_parent)
        speaker_dir = output_dir / speaker
        speaker_dir.mkdir(parents=True, exist_ok=True)
        try:
            audio = load_audio(path, args.sample_rate, ffmpeg)
        except Exception as error:
            rejected["decode"] += 1
            print(f"skip decode {path}: {error}")
            continue

        # Remove DC offset only. Avoid per-file loudness normalization so the
        # training pipeline sees natural level variation.
        audio = audio - float(audio.mean())
        for segment_index, segment in enumerate(
            clean_segments(audio, args.sample_rate, args.min_seconds, args.max_seconds, args.keep_silence)
        ):
            if rms_db(segment) < args.min_rms_db:
                rejected["silent"] += 1
                continue
            if peak_db(segment) > args.max_peak_db:
                rejected["clipped"] += 1
                continue
            digest = hashlib.sha256(segment.astype(np.float32).tobytes()).hexdigest()
            if digest in seen:
                rejected["duplicate"] += 1
                continue
            seen.add(digest)

            output_path = speaker_dir / f"{path.stem}_{segment_index:04d}.wav"
            sf.write(output_path, segment, args.sample_rate, subtype=args.subtype)
            manifest.append(
                {
                    "path": output_path.as_posix(),
                    "source": path.as_posix(),
                    "speaker": speaker,
                    "duration": round(len(segment) / args.sample_rate, 4),
                    "sample_rate": args.sample_rate,
                    "rms_db": round(rms_db(segment), 3),
                    "peak_db": round(peak_db(segment), 3),
                }
            )
        if file_index % 50 == 0:
            print(f"processed {file_index}/{len(files)} files, kept {len(manifest)} clips", flush=True)

    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        "input_files": len(files),
        "output_clips": len(manifest),
        "speakers": len({item["speaker"] for item in manifest}),
        "total_seconds": round(sum(item["duration"] for item in manifest), 2),
        "rejected": rejected,
    }
    (manifest_path.parent / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
