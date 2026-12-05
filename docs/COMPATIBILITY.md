# 显卡兼容

[安装与启动](INSTALLATION.md) · [本次更新](CHANGELOG.md)

一键安装面向 Windows x64、Python 3.11 x64 和 NVIDIA GPU。PyTorch 与 TorchAudio 使用相同版本和 CUDA 构建。安装程序读取显卡的计算能力，既检查 wheel 中的内核，也在当前显卡上实际运行基线模型的前向、反向及 CUDA 同步。

| NVIDIA 架构 | PyTorch 2.11.0 构建 | 训练路径 | 实测范围 |
| --- | --- | --- | --- |
| Maxwell 5.x，例如 Tesla M40（5.2） | CUDA 12.6 | FP32、数学注意力后端、普通 AdamW | 已覆盖选择策略，待目标机实测 |
| Pascal 6.x，例如 GTX 10 系 | CUDA 12.6 | FP32、数学注意力后端、普通 AdamW | 待目标机实测 |
| Volta 7.0，例如 V100 | CUDA 12.6 | 支持时启用混合精度 | 待目标机实测 |
| Turing 7.5，例如 RTX 20 系 | CUDA 12.8 | 支持时启用混合精度 | 待目标机实测 |
| Ampere / Ada 8.x，例如 RTX 30 / 40 系 | CUDA 12.8 | 支持时启用 BF16 和 TF32 | 待目标机实测 |
| Blackwell，例如 RTX 5070 Laptop | CUDA 12.8 | 支持时启用 BF16 和 TF32 | 本机已实际执行 CUDA 训练、检查点保存、Fit 导出和预览链路 |

CUDA 构建由官方 PyTorch wheel 提供，驱动需支持所选运行时。Tesla M40 等旧卡应沿用 CUDA 12.6 路径。CUDA 12.8 构建面向较新的架构，即便 pip 能完成安装，也要以当前机器的内核检查和真实运算结果为准。 [PyTorch 正式构建表](https://pytorch.org/get-started/previous-versions/) · [NVIDIA 旧架构计算能力](https://developer.nvidia.com/cuda/gpus/legacy) · [NVIDIA 当前架构计算能力](https://developer.nvidia.com/cuda/gpus)

## 兼容与实测怎么区分

- **脚本支持**表示能够识别该计算能力并选中匹配的安装包。
- **本机 CUDA 诊断通过**表示当前驱动、wheel 和 GPU 可以完成实际的测试运算。
- **训练和导出实测通过**表示在具体机器和样本上跑通了缓存、训练、检查点保存和导出。长训练、整库吞吐和不同显存配置还要分别看自己的数据与任务。

无 CUDA 的机器可跑 CPU 诊断和回归测试。NVIDIA 一键安装和 Transformer 训练以所选 GPU 的 CUDA 实测结果为准。M40 首次部署建议先跑小批量，并留意 FP32 的显存使用。

## 手动核对

在项目根目录打开 PowerShell。

```powershell
nvidia-smi --query-gpu=index,name,compute_cap,driver_version --format=csv
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe tools\doctor.py --require-cuda --output checks\doctor.local.json
```

诊断会记录 Python、PyTorch、CUDA 运行时、当前 GPU、基线模型、音频、Qt、独立检查器和配置库状态。加上 `--require-library` 可将配置库作为必须项，并用 `--prepare-mert` 提前准备并试跑 MERT。

```powershell
.\.venv\Scripts\python.exe tools\doctor.py --require-cuda --require-library --prepare-mert
.\.venv\Scripts\python.exe -m unittest discover -s work -p "test_*.py"
```

| 诊断现象 | 从哪里查 |
| --- | --- |
| CUDA 不可用 | 用 `nvidia-smi` 确认驱动能看到设备，再核对 `setup.log` 里选择的 CUDA 构建和显卡编号 |
| `no kernel image` | wheel 缺少目标卡可执行的内核，按显卡编号重新运行安装，核对安装结果 |
| 找不到 Python 或 DLL | 检查 Python 3.11 x64 和本机运行库。跨机搬迁后在目标机重建项目环境 |
| 辅助权重下载失败 | 核对网络和项目的本地模型缓存。安装日志会给出失败步骤 |

测试覆盖见[更新记录](CHANGELOG.md)和[兼容性记录](../checks/compatibility-summary.json)。依赖来源见[第三方说明](THIRD_PARTY_NOTICES.md)。
