# 显卡兼容

[返回使用文档](README.md)

当前环境固定使用 Windows 64 位、Python 3.11 和 PyTorch 2.11.0。安装脚本按显卡计算能力选择 CUDA 版本。

| 显卡架构 | PyTorch 安装包 | 数值计算方式 | 实测情况 |
| --- | --- | --- | --- |
| Maxwell 5.x，例如 M40 | CUDA 12.6 | FP32、数学注意力后端、普通 AdamW | 已做选择策略测试，尚无 M40 实机记录 |
| Pascal 6.x | CUDA 12.6 | FP32 | 尚未实机测试 |
| Volta 7.0 | CUDA 12.6 | 支持时使用 FP16 | 尚未实机测试 |
| Turing 7.5 | CUDA 12.8 | FP16 | 尚未实机测试 |
| Ampere / Ada 8.x | CUDA 12.8 | 支持时使用 BF16 / TF32 | 尚未实机测试 |
| Blackwell，例如 RTX 5070 Laptop | CUDA 12.8 | 支持时使用 BF16 / TF32 | 已完成本机运行检查 |

M40 不支持 BF16、TF32 和 Flash Attention。脚本会使用旧架构对应的计算方式，并在目标机器上执行实际前向、反向和同步检查。驱动由用户安装，脚本不修改系统驱动。

架构检查允许同一主版本的兼容内核，例如使用 `sm_50` 覆盖 M40 的 `sm_52`。如果安装包没有可用内核，运行检查会报错并停止配置。

## 已完成的检查

- Windows 本机环境：依赖安装、独立检查器、339 项回归测试（338 项通过、1 项按环境条件跳过）、MERT 真实权重、官谱小节对齐与反事实约束、完整 0.6 训练步、拟人评分及 CPU/GPU 诊断通过。
- RTX 5070 Laptop：基线 CUDA 前向与反向、权重加载、音频特征提取、Qt/QML 和中文字体检查通过。
- 完整部署包：解压到新目录后，配置库导入和上述本机运行诊断通过；使用的是已有 Python 依赖环境。
- 已完成单首完整生成及独立规则检查，该次使用了预先提供的段落标签。

全新 NVIDIA 环境的一键安装、辅助模型首次下载、其他显卡及 Python 3.12/3.14 尚未完成整套实机验证。机器记录见 [compatibility-summary.json](../checks/compatibility-summary.json)。

## 手动检查

在项目根目录打开 PowerShell：

~~~powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe tools\doctor.py --require-cuda --output checks\doctor.local.json
~~~

诊断覆盖 Python、PyTorch、CUDA 内核、基线模型、音频解码、Qt、独立检查器和配置库状态。添加 `--download-models` 可以检查音频辅助模型下载。

运行回归测试：

~~~powershell
.\.venv\Scripts\python.exe -m unittest discover -s work -p "test_*.py"
~~~

## 运行依赖

PyTorch 与 torchaudio 使用相同版本及 CUDA 构建。其余依赖包括 NumPy、SciPy、librosa、SoundFile 和 PySide6。音频结构分析还使用独立的辅助权重及推理兼容代码，具体见[第三方依赖](THIRD_PARTY_NOTICES.md)。

安装包依据：[PyTorch 版本表](https://pytorch.org/get-started/previous-versions/)、[CUDA 12.6 旧架构维护说明](https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432)。
