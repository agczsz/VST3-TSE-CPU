# Stream TSE CPU VST3

这是 `VST3-TSE-CPU` 的原生 Win64 VST3 实现。插件本身不包含 Python 运行时；它通过 ONNX Runtime CPU C API 加载同级 `Resources` 目录中的 ONNX 模型和运行库。

## 文件

- `plugin.c`：VST3 组件、控制器、参数持久化和实时处理接口。
- `engine.h`：ONNX Runtime CPU 会话、异步推理线程、重采样、AGC/门控与 CPU 亲和性调度。
- `editor.h`：原生 Win32 面板。
- `prepare_cpu.py`：把固定说话人 checkpoint 导出为 5-hop（20 ms）分组的流式 ONNX。
- `build.py`：校验 ONNX、生成 `model.h` 并调用 Zig 编译插件。
- `vendor/`：VST3 C API 和 ONNX Runtime C API 头文件。

## 构建

```powershell
python vst3/prepare_cpu.py --checkpoint checkpoints/burst_best.pt
python vst3/prepare_cpu.py --checkpoint checkpoints/channel_best.pt
python vst3/build.py --onnxruntime C:\tools\onnxruntime-1.23.2 --zig C:\tools\zig\zig.exe
```

`build.py` 也支持通过 `--checkpoint-dir` 自动导出，或通过 `--onnx-dir` 使用已有 ONNX。模型必须是 512/64 STFT、192 维说话人嵌入、`mix_block`/`emb` 输入和 `out_block` 输出，并带有 `delay_samples` 元数据。

## 参数

- `Wet`：0–100%，默认 100%。
- `Output`：-24–+6 dB，默认 0 dB。
- `Bypass`：默认关闭；开启后输出对齐延迟后的干声。

## 限制

- 仅支持 Windows x64 VST3。
- 模型权重、训练数据和 ONNX Runtime DLL 不随仓库发布。
- 固定说话人模型不是通用降噪器，也不适合直接当作隐私静音开关。
- 不保证混响场景或未训练说话人的效果。

## 第三方许可证

- VST3 C API：`vendor/vst3_c_api/LICENSE.txt`
- ONNX Runtime：`../third_party/onnxruntime/LICENSE` 与 `../third_party/onnxruntime/ThirdPartyNotices.txt`
