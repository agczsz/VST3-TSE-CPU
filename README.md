# VST3-TSE-CPU

面向 **固定说话人目标语音提取（Target Speaker Extraction, TSE）** 的 Windows x64 纯 CPU VST3 插件源码。

本仓库只包含源代码、模型定义、训练/导出脚本和构建说明。**不包含个人声纹权重、录音、训练数据、ONNX 模型、ONNX Runtime DLL 或已编译插件**。发布者或使用者需要自行准备合法授权的数据、模型权重和第三方运行库。

## 功能

- `Stream TSE Burst` 与 `Stream TSE Channel` 两款 VST3 插件，用于从麦克风输入中保留指定说话人并抑制其他说话人。
- 全程本地 CPU 推理，不需要 Python、CUDA、网络或音频桥接程序。
- 内置 Win32 参数面板：`Wet`、`Output`、`Bypass`。
- 内部 16 kHz 模型，4 ms 帧级状态，20 ms（320 样本）分组推理。
- 实时线程与音频回调解耦；音频过载时丢弃过期结果，不会用未处理原声补帧。
- 尊重宿主进程 CPU 亲和性，并优先选择 Windows CPU Sets 中 `EfficiencyClass` 更高的性能核；不修改宿主进程亲和性。

## 延迟与适用场景

- 在 48 kHz 采样率、宿主最大块长 256 样本的参考配置下，`Burst` 报告延迟约 179 ms，`Channel` 约 107 ms。插件报告延迟包含模型、重采样及异步缓冲，不含声卡、宿主和其他插件延迟。
- 设计目标是**干声、单人专属声纹**场景，不针对混响、环境噪声做保证。
- 效果取决于训练数据与模型权重；本仓库不附带模型，因此不对固定 30 dB 抑制或任何具体指标作保证。

## 训练思路

训练脚本见 `scripts/train.py`，使用同一说话人的干声作为目标语音，其他说话人的干声作为干扰语音，可选低电平背景噪声作为鲁棒性正则。核心方法是：

1. 以 16 kHz 单声道音频构造四类场景：仅目标、仅干扰、两人同时说、轮流说话/打断。
2. 用因果 512/64 STFT 和复数时频掩码提取目标语音。
3. 同时训练频谱掩码、残差能量、目标存在性分类器；`voice_mask_long` 额外使用独立 guard 分类器抑制旁人误放。
4. 在验证集上选择最佳 checkpoint，并用 `vst3/prepare_cpu.py` 导出为带显式循环状态的 ONNX 模型。

示例：

```powershell
python scripts/train.py `
  --target-dir data/target `
  --interferer-dir data/interferers `
  --noise-dir data/noise `
  --model voice_mask_long `
  --out checkpoints/train
```

训练脚本是最小可复现参考实现，不包含发布者私有的数据清洗、分阶段微调和筛选细节。

## 导出与构建 VST3

构建依赖：

- Python 3.11 及 `requirements.txt` 中的依赖
- Zig 0.14.x（用于 `zig cc` 交叉编译 Windows x64 DLL）
- ONNX Runtime **1.23.2 Windows x64** 的 `onnxruntime.dll`
- 两个兼容 checkpoint：`burst_best.pt`、`channel_best.pt`，或预先导出的 ONNX 文件

将 checkpoint 放到 `checkpoints/`，或在命令行指定路径：

```powershell
python vst3/build.py `
  --checkpoint-dir checkpoints `
  --onnxruntime C:\tools\onnxruntime-1.23.2 `
  --zig C:\tools\zig\zig.exe `
  --output vst3\dist\Stream TSE
```

如果已有 ONNX，可跳过导出，将 `burst_cpu.onnx`、`channel_cpu.onnx` 放到 `vst3/build/onnx/` 并指定 `--onnx-dir`。构建产物结构：

```text
Stream TSE/
  Stream TSE Burst.vst3
  Stream TSE Channel.vst3
  Resources/
    Burst.onnx
    Channel.onnx
    StreamTSE_ort_1232.dll
    ONNX-LICENSE.txt
    ThirdPartyNotices.txt
    VST3-LICENSE.txt
```

## 安装

将整个 `Stream TSE` 文件夹复制到：

```text
C:\Program Files\Common Files\VST3\
```

不要在宿主中同时扫描源码目录中的多个构建/发布目录，避免重复插件 ID。宿主中选择麦克风轨并依次挂载 `Stream TSE Burst` 或 `Stream TSE Channel`，二者选一个，不要串联。

## 许可证与声明

- 项目代码：MIT，见 `LICENSE`。
- VST3 C API：见 `vst3/vendor/vst3_c_api/LICENSE.txt`。
- ONNX Runtime：见 `third_party/onnxruntime/LICENSE` 与 `ThirdPartyNotices.txt`。

请勿将个人录音、声纹权重、训练数据或云端会话信息提交到公开仓库。
