"""Build the Win64 CPU VST3 plugins with Zig's C compiler.

The build intentionally keeps model weights and runtime binaries out of this
repository. Provide either compatible checkpoints or pre-exported ONNX models
and an ONNX Runtime 1.23.2 Windows x64 DLL.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import onnx

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ORT_RUNTIME_NAME = "StreamTSE_ort_1232.dll"
MODELS = {
    "burst": ("Burst", "0x610f6252"),
    "channel": ("Channel", "0x610f6253"),
}


def find_zig(explicit: str | None) -> Path:
    candidates = [
        explicit,
        os.environ.get("ZIG"),
        shutil.which("zig"),
    ]
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate).expanduser()
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(
        "Zig was not found. Pass --zig, set ZIG, or add zig to PATH."
    )


def find_ort_dll(explicit: str | None, root: str | None) -> Path:
    candidates: list[Path] = []
    for value in (explicit, os.environ.get("ONNXRUNTIME_DLL")):
        if value:
            candidates.append(Path(value).expanduser())
    for value in (root, os.environ.get("ONNXRUNTIME_ROOT")):
        if not value:
            continue
        base = Path(value).expanduser()
        candidates.extend(
            [
                base,
                base / "onnxruntime.dll",
                base / "capi" / "onnxruntime.dll",
                base / "lib" / "onnxruntime.dll",
                base / "bin" / "onnxruntime.dll",
            ]
        )
        if base.is_dir():
            candidates.extend(sorted(base.rglob("onnxruntime.dll")))
    for path in candidates:
        if path.is_file() and path.name.lower() == "onnxruntime.dll":
            return path.resolve()
    raise FileNotFoundError(
        "onnxruntime.dll was not found. Pass --onnxruntime-dll or "
        "--onnxruntime pointing to an ONNX Runtime 1.23.2 Windows x64 package."
    )


def c_array(values) -> str:
    return json.dumps(values).replace("[", "{").replace("]", "}")


def export_if_needed(
    model: str,
    checkpoint_dir: Path,
    onnx_dir: Path,
    opset: int,
) -> Path:
    onnx_path = onnx_dir / f"{model}_cpu.onnx"
    checkpoint = checkpoint_dir / f"{model}_best.pt"
    exporter = HERE / "prepare_cpu.py"
    needs_export = not onnx_path.is_file()
    if checkpoint.is_file() and onnx_path.is_file():
        needs_export = onnx_path.stat().st_mtime < max(
            checkpoint.stat().st_mtime, exporter.stat().st_mtime
        )
    if needs_export:
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"missing {onnx_path}. Provide {checkpoint} or a pre-exported ONNX file."
            )
        onnx_path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                sys.executable,
                str(exporter),
                "--checkpoint",
                str(checkpoint),
                "--output",
                str(onnx_path),
                "--opset",
                str(opset),
            ],
            cwd=ROOT,
            check=True,
        )
    return onnx_path


def build_model(
    model_key: str,
    *,
    zig: Path,
    ort_dll: Path,
    checkpoint_dir: Path,
    onnx_dir: Path,
    build_dir: Path,
    output_dir: Path,
    opset: int,
    diagnostic: bool,
) -> Path:
    model, class_suffix = MODELS[model_key]
    onnx_path = export_if_needed(model_key, checkpoint_dir, onnx_dir, opset)

    graph = onnx.load(onnx_path)
    inputs = [item.name for item in graph.graph.input]
    outputs = [item.name for item in graph.graph.output]
    if inputs[:2] != ["mix_block", "emb"]:
        raise ValueError(f"unexpected model inputs in {onnx_path}")
    expected_outputs = ["out_block"] + [name + "_new" for name in inputs[2:]]
    if outputs != expected_outputs:
        raise ValueError(f"unexpected model outputs in {onnx_path}")

    shapes = [
        [dim.dim_value for dim in item.type.tensor_type.shape.dim]
        for item in graph.graph.input
    ]
    if not all(
        item.type.tensor_type.elem_type == 1
        for item in [*graph.graph.input, *graph.graph.output]
    ):
        raise ValueError("all model inputs and outputs must be float32 tensors")
    if not all(0 < len(shape) <= 3 and min(shape) > 0 for shape in shapes):
        raise ValueError("all model shapes must be static and non-empty")

    try:
        delay = int(
            next(
                prop.value
                for prop in graph.metadata_props
                if prop.key == "delay_samples"
            )
        )
    except StopIteration as exc:
        raise ValueError("ONNX model is missing delay_samples metadata") from exc
    if delay % 64:
        raise ValueError("delay_samples must be a multiple of 64")

    counts = [math.prod(shape) for shape in shapes]
    if counts[0] % 64 or shapes[0] != [1, counts[0]] or shapes[1] != [1, 192]:
        raise ValueError("unexpected mix_block or emb shape")
    output_shape = [
        dim.dim_value for dim in graph.graph.output[0].type.tensor_type.shape.dim
    ]
    if output_shape != shapes[0]:
        raise ValueError("out_block shape must match mix_block")

    work = build_dir / model
    work.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    resources = output_dir / "Resources"
    resources.mkdir(parents=True, exist_ok=True)

    name = f"Stream TSE {model}"
    model_header = f'''#define MODEL_DELAY {delay}
#define GROUP_SIZE {counts[0]}
#define CLASS_SUFFIX {class_suffix}
#define NAME "{name}"
#define MODEL_FILE L"{model}.onnx"
#define NUM_INPUTS {len(inputs)}
#define STATE_SIZE {sum(counts[2:])}
static const char *input_names[]={c_array(inputs)},*output_names[]={c_array(outputs)};
static const int64_t shapes[][3]={c_array(shapes)};
static const int ranks[]={c_array(list(map(len, shapes)))},element_count[]={c_array(counts)};
'''
    (work / "model.h").write_text(model_header, encoding="utf-8")

    target = work / f"{name}.vst3"
    command = [
        str(zig),
        "cc",
        "-std=c11",
        "-target",
        "x86_64-windows-gnu",
        "-O3",
        "-ffp-contract=fast",
        "-fno-math-errno",
        "-shared",
        "-lwinmm",
        "-lavrt",
        "-luser32",
        "-lgdi32",
        "-s",
        "-Wall",
        "-Werror=incompatible-pointer-types",
        *(["-DSTREAM_TSE_TEST=1"] if diagnostic else []),
        "-I",
        str(work),
        str(HERE / "plugin.c"),
        "-o",
        str(target),
    ]
    subprocess.run(command, cwd=work, check=True)

    final_plugin = output_dir / target.name
    shutil.copyfile(target, final_plugin)
    for stray in (work / "plugin.lib", work / f"{name}.lib"):
        if stray.exists():
            stray.unlink()

    shutil.copyfile(onnx_path, resources / f"{model}.onnx")
    shutil.copyfile(ort_dll, resources / ORT_RUNTIME_NAME)
    for source, destination in (
        (ROOT / "third_party" / "onnxruntime" / "LICENSE", "ONNX-LICENSE.txt"),
        (
            ROOT / "third_party" / "onnxruntime" / "ThirdPartyNotices.txt",
            "ThirdPartyNotices.txt",
        ),
        (HERE / "vendor" / "vst3_c_api" / "LICENSE.txt", "VST3-LICENSE.txt"),
    ):
        if not source.is_file():
            raise FileNotFoundError(f"missing third-party notice: {source}")
        shutil.copyfile(source, resources / destination)

    print(final_plugin, flush=True)
    return final_plugin


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=sorted(MODELS),
        default=list(MODELS),
        help="models to build (default: burst channel)",
    )
    parser.add_argument("--zig", help="path to zig.exe (or set ZIG)")
    parser.add_argument(
        "--onnxruntime",
        help="ONNX Runtime 1.23.2 root directory or onnxruntime.dll",
    )
    parser.add_argument("--onnxruntime-dll", help="explicit onnxruntime.dll path")
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=ROOT / "checkpoints",
        help="directory containing burst_best.pt and channel_best.pt",
    )
    parser.add_argument(
        "--onnx-dir",
        type=Path,
        default=HERE / "build" / "onnx",
        help="directory for CPU ONNX exports",
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=HERE / "build",
        help="temporary compiler work directory",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=HERE / "dist" / "Stream TSE",
        help="output plugin package directory",
    )
    parser.add_argument("--opset", type=int, default=18)
    parser.add_argument(
        "--diagnostic",
        action="store_true",
        help="compile with STREAM_TSE_TEST instrumentation",
    )
    args = parser.parse_args()

    zig = find_zig(args.zig)
    ort_dll = find_ort_dll(args.onnxruntime_dll, args.onnxruntime)
    checkpoint_dir = args.checkpoint_dir.expanduser().resolve()
    onnx_dir = args.onnx_dir.expanduser().resolve()
    build_dir = args.build_dir.expanduser().resolve()
    output_dir = args.output.expanduser().resolve()

    for key in args.models:
        build_model(
            key,
            zig=zig,
            ort_dll=ort_dll,
            checkpoint_dir=checkpoint_dir,
            onnx_dir=onnx_dir,
            build_dir=build_dir,
            output_dir=output_dir,
            opset=args.opset,
            diagnostic=args.diagnostic,
        )


if __name__ == "__main__":
    main()
