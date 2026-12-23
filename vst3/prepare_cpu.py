"""Export a fixed-speaker checkpoint to a grouped streaming CPU ONNX model.

The VST3 wrapper calls the model once per 20 ms group (five 4 ms hops) while
keeping all recurrent state as explicit ONNX inputs and outputs.  The script
also compares the grouped graph with repeated one-hop calls before exporting.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import onnx
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.tse.models_candidates import CandidateConfig, build_candidate

GROUP_HOPS = 5
HOP = 64
WINDOW = 512
BINS = 257
HIST = WINDOW - HOP
GROUP_SAMPLES = GROUP_HOPS * HOP


class Group(nn.Module):
    """Run five recurrent hops in one ONNX call while preserving exact state."""

    def __init__(self, model: nn.Module, names: list[str]):
        super().__init__()
        self.m = model
        self.names = names

    def forward(self, x: torch.Tensor, emb: torch.Tensor, *args: torch.Tensor):
        state = dict(zip(self.names, args))
        m = self.m

        def recurrent(prefix: str):
            return tuple(
                state[prefix + key].transpose(0, 1).contiguous()
                for key in ("_h", "_c")
            )

        # Keeping the embedding input in the graph makes the runtime ABI fixed.
        signal = torch.cat((state["hist"], x + emb[:, :1] * 0), 1)
        frames = torch.stack(
            [signal[:, HOP * j : HOP * j + WINDOW] for j in range(GROUP_HOPS)], 1
        )
        re, im = (frames @ m.basis.anal_basis.T).split(BINS, -1)
        feat = (re[..., 1:].abs() + im[..., 1:].abs() + 1e-4).log()
        feat = feat - feat.mean(-1, keepdim=True)

        detector, (dh, dc) = m.detector.rnn(m.detector.front(feat), recurrent("id"))
        guard = None
        if hasattr(m, "guard"):
            guard, (gh, gc) = m.guard.rnn(m.guard.front(feat), recurrent("guard"))

        hidden, (sh, sc) = m.rnn(m.encode(feat), recurrent("sep"))
        fifo = torch.cat((state["past"], torch.cat((feat, hidden, re, im), -1)), 1)
        skip, re_skip, im_skip = fifo[:, :GROUP_HOPS].split((WINDOW, BINS, BINS), -1)
        context = torch.cat((hidden, detector), -1)
        if hasattr(m, "future"):
            near = torch.cat((state["near"], context), 1)
            context = m.fuse(near[:, :GROUP_HOPS], context)
            state["near"] = near[:, GROUP_HOPS:]

        mask = m.decode(torch.cat((skip, context), -1)).sigmoid().pow(m.mask_power)
        waves = torch.cat((re_skip * mask, im_skip * mask), -1) @ m.basis.inv_basis

        carry = state["carry"]
        outputs = []
        for j in range(GROUP_HOPS):
            frame = waves[:, j]
            outputs.append(frame[:, :HOP] + carry[:, :HOP])
            carry = torch.cat(
                (
                    frame[:, HOP:HIST] + carry[:, HOP:],
                    frame[:, HIST:],
                ),
                1,
            )

        def smooth(logits: torch.Tensor, detector_module: nn.Module, key: str):
            gains = torch.cat(
                (state[key], detector_module.gain(detector_module.head(logits).squeeze(-1))),
                1,
            )
            state[key] = gains[:, GROUP_HOPS:]
            return sum(gains[:, j : j + GROUP_HOPS] for j in range(5)) * 0.2

        gains = smooth(detector, m.detector, "smooth")
        if guard is not None:
            gains = torch.minimum(gains, smooth(guard, m.guard, "guard_gain"))

        out = (torch.stack(outputs, 1) * gains.unsqueeze(-1)).reshape(1, GROUP_SAMPLES)
        state.update(
            hist=signal[:, GROUP_SAMPLES:],
            carry=carry,
            past=fifo[:, GROUP_HOPS:],
            sep_h=sh.transpose(0, 1),
            sep_c=sc.transpose(0, 1),
            id_h=dh.transpose(0, 1),
            id_c=dc.transpose(0, 1),
        )
        if guard is not None:
            state.update(guard_h=gh.transpose(0, 1), guard_c=gc.transpose(0, 1))
        return (out,) + tuple(state[name] for name in self.names)


def default_output(checkpoint: Path) -> Path:
    stem = checkpoint.stem
    if stem.endswith("_best"):
        stem = stem[:-5]
    return ROOT / "vst3" / "build" / "onnx" / f"{stem.lower()}_cpu.onnx"


@torch.no_grad()
def export(checkpoint: Path, output: Path, opset: int) -> None:
    checkpoint = checkpoint.expanduser().resolve()
    output = output.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")

    # Only load checkpoints from a source you trust.
    loaded = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not {"model_name", "cfg", "model"}.issubset(loaded):
        raise ValueError("checkpoint must contain model_name, cfg and model")

    cfg = CandidateConfig(**loaded["cfg"])
    model = build_candidate(loaded["model_name"], cfg)
    model.load_state_dict(loaded["model"])
    model.eval()

    if model.basis.n_fft != WINDOW or model.basis.hop != HOP:
        raise ValueError("the CPU wrapper expects a 512/64 STFT basis")
    if getattr(model, "cfg").spk_dim != 192:
        raise ValueError("the VST3 ABI expects a 192-dimensional speaker embedding")
    if model.output_delay % HOP:
        raise ValueError("model output delay must be a multiple of 64 samples")
    if hasattr(model, "guard"):
        assert torch.equal(model.guard.basis, model.basis.anal_basis)

    specs = [
        (name, shape)
        for name, shape in model.init_state_specs()
        if name != "guard_hist"
    ]
    names = [name for name, _ in specs]
    wrapper = Group(model, names).eval()
    embedding = torch.zeros(1, 192)
    state = model.init_states()
    last = state.copy()

    # Verify that grouped execution is numerically equivalent to one-hop steps.
    torch.manual_seed(23)
    max_error = 0.0
    for _ in range(32):
        block = torch.randn(1, GROUP_SAMPLES) * 0.08
        out, *new_state = wrapper(
            block, embedding, *[last[name] for name in names]
        )
        last = dict(zip(names, new_state))
        reference = []
        for chunk in block.split(HOP, 1):
            value, state = model.step(chunk, embedding, state)
            reference.append(value)
        max_error = max(
            max_error, float((out - torch.cat(reference, 1)).abs().max())
        )
    print(
        f"{loaded['model_name']}: max abs grouped-vs-step error = {max_error:.3e}",
        flush=True,
    )
    if max_error >= 2e-5:
        raise RuntimeError("grouped export does not match streaming execution")

    output.parent.mkdir(parents=True, exist_ok=True)
    example_states = [torch.zeros(shape) for _, shape in specs]
    torch.onnx.export(
        wrapper,
        (block, embedding, *example_states),
        str(output),
        input_names=["mix_block", "emb"] + names,
        output_names=["out_block"] + [name + "_new" for name in names],
        opset_version=opset,
        dynamo=False,
    )

    graph = onnx.load(output)
    for prop in list(graph.metadata_props):
        if prop.key == "delay_samples":
            graph.metadata_props.remove(prop)
    graph.metadata_props.add(key="delay_samples", value=str(model.output_delay))
    onnx.checker.check_model(graph)
    onnx.save(graph, output)
    print(f"exported {output} (delay={model.output_delay} samples)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="output ONNX path (default: vst3/build/onnx/<name>_cpu.onnx)",
    )
    parser.add_argument("--opset", type=int, default=18)
    args = parser.parse_args()
    output = args.output or default_output(args.checkpoint)
    torch.set_num_threads(1)
    export(args.checkpoint, output, args.opset)


if __name__ == "__main__":
    main()
