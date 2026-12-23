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

## 建议的公开训练数据

优先选择**多说话人、干净干声、许可清晰**的语料，再自行混合目标与干扰说话人。以下链接和许可信息请以数据发布页的最新说明为准：

| 数据 | 语言/用途 | 建议用法 | 许可与链接 |
|---|---|---|---|
| AISHELL-1 | 中文多说话人 | 中文目标说话人与干扰池 | Apache-2.0，[OpenSLR 33](https://www.openslr.org/33/) |
| AISHELL-3 | 中文多说话人 | 中文目标说话人与干扰池，适合更丰富的说话人覆盖 | Apache-2.0，[OpenSLR 93](https://www.openslr.org/93/) |
| THCHS-30 | 中文多说话人 | 中文补充训练/验证集 | Apache-2.0，[OpenSLR 18](https://www.openslr.org/18/) |
| LibriSpeech | 英文多说话人 | 英文目标与干扰池，规模大、便于按说话人切分 | CC BY 4.0，[OpenSLR 12](https://www.openslr.org/12/) |
| LibriTTS | 英文多说话人 | 比 LibriSpeech 更干净的朗读干声，适合作为主训练集 | CC BY 4.0，[OpenSLR 60](https://www.openslr.org/60/) |
| Hi-Fi TTS | 英文多说话人 | 高质量干声，适合目标声纹与保真度训练 | CC BY 4.0，[OpenSLR 109](https://www.openslr.org/109/) |
| VCTK | 英文多说话人 | 多口音补充说话人池 | 以官方页面为准，[Edinburgh DataShare](https://datashare.ed.ac.uk/handle/10283/3443) |
| LibriMix | 英文混合基准 | 快速验证分离流程与基线指标；训练时优先使用 clean 子集 | MIT 代码/派生数据，需同时遵守 LibriSpeech 与 WHAM! 条款，[GitHub](https://github.com/JorisCos/LibriMix) |
| MUSAN | 噪声/音乐/语音 | 可选的低电平背景噪声正则；本插件主要关注说话人分离 | CC BY 4.0，[OpenSLR 17](https://www.openslr.org/17/) |

建议的数据组织方式：

- 同一说话人的所有语句只出现在 train、val、test 其中一个集合，避免说话人或句子泄漏。
- 目标说话人建议先准备 10–30 分钟干净干声；干扰说话人建议至少 50–100 人，并覆盖不同音高、语速和口音。
- 统一转为 16 kHz 单声道；训练时随机混合 `target-only`、`interferer-only`、重叠说话、轮流说话/打断四类场景。
- 目标是个人专属声纹时，不要直接把含混响、背景噪声或多人交谈的语料作为主训练集；它们更适合作为少量鲁棒性补充。
- 数据集许可不等于可任意再分发，商用或公开权重前请逐个核对官方许可与署名要求。

## 数据清洗脚本

`scripts/clean_data.py` 是一个脱敏后的公开参考实现，适合先清洗 AISHELL、LibriTTS 等公开语料，再交给 `scripts/train.py`。它不会下载数据，也不会修改原始文件，主要做：

- 统一转为 16 kHz 单声道，支持 WAV/FLAC 以及可选的 FFmpeg 解码。
- 去除 DC 偏移，保留自然音量差异，不强制做响度归一化。
- 能量 VAD 去除静音，按 `--max-seconds` 切分长录音。
- 过滤过短、过低电平、削波和重复片段。
- 按输入目录的第一层作为说话人分组，输出 `manifest.json` 与 `summary.json`。

示例：

```powershell
python scripts/clean_data.py `
  --input data/raw `
  --output data/clean `
  --min-seconds 0.8 `
  --max-seconds 10
```

MP3/M4A/AAC 输入需要系统 PATH 中有 `ffmpeg`，或通过 `--ffmpeg` 指定可执行文件。数据划分仍应遵守“同一说话人只进入一个 split”的原则，可在清洗后的 manifest 基础上按 `speaker` 分组划分 train/val/test。

## 建议的基座模型

本项目实际采用的基座是 **`CausalPDCCRN`（pDCCRN 的因果 STFT 版本）**，定义在 `src/tse/models_candidates.py`。后续训练链路是：

```text
CausalPDCCRN
  -> Solo / VoiceSolo（固定说话人检测器）
  -> VoiceMask（因果复数时频掩码）
  -> VoiceMaskPlus / VoiceMaskLong（独立 guard、较长 lookahead）
```

仓库内当前 checkpoint 对应的最终结构：

- `burst_best.pt`：`voice_mask_long`，对应 `Stream TSE Burst`。
- `channel_best.pt`：`voice_mask_plus`，对应 `Stream TSE Channel`。

可作为替代或继续实验的基座：

| 基座 | 特点 | 建议 |
|---|---|---|
| **CausalPDCCRN** | 复数卷积循环网络，因果、流式友好，CPU 成本可控 | **本项目采用的基座**，优先沿用；参考 DCCRN（[arXiv:2008.06010](https://arxiv.org/abs/2008.06010)）和 pDCCRN（[arXiv:2110.09625](https://arxiv.org/abs/2110.09625)） |
| CausalGTCRN | 轻量 ERB 子带网络，CPU 推理成本较低 | 适合追求更低延迟/更低算力的场景，需要重新训练和验证旁人误放 |
| CausalBSRNN | 频带拆分 RNN，频域建模能力较强 | 适合作为更强的离线/高算力对照，实时延迟和 CPU 占用需重新评估 |
| CausalPDCAttUNet | 注意力 U-Net 结构，模型容量较大 | 更适合作为效果上界实验，200 ms 内实时 CPU 部署需谨慎验证 |
| VoiceMaskLong | 本项目的因果掩码与 100 ms lookahead 精调结构 | 不是外部通用基座，适合作为固定说话人 TSE 的最终精调头 |

选型建议：优先保持 `CausalPDCCRN -> VoiceSolo -> VoiceMaskLong/VoiceMaskPlus` 这条已验证链路；如果目标是进一步降低 CPU 占用，再尝试 `CausalGTCRN`。基座本身不会自动带来 30 dB 抑制，固定说话人数据、旁人单独出现的负样本、guard 分类器和最终阈值标定同样关键。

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
感谢LINUX.DO社区 https://linux.do 与NODESEEK社区 https://nodeseek.com 的支持


请勿将个人录音、声纹权重、训练数据或云端会话信息提交到公开仓库。
