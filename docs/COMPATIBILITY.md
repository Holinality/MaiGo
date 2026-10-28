# 显卡兼容与运行库检查

支持范围以实测记录为准。此版本锁定 Windows x64、Python 3.11、PyTorch 2.11.0。Linux 桌面、Python 3.12/3.14 和其他平台尚未完整验收，不承诺开箱可用。

| GPU 类别 | 环境策略 | 训练数值策略 | 验证边界 |
|---|---|---|---|
| Maxwell 5.x，如 M40 | CUDA 12.6 legacy wheel | FP32、数学注意力、非 fused AdamW | 策略测试；M40 实机仍需预检 |
| Pascal 6.x | CUDA 12.6 legacy wheel | FP32 保守路径 | 未实机测试 |
| Volta 7.0 | CUDA 12.6 legacy wheel | 支持时使用 FP16，后端自动降级 | 未实机测试 |
| Turing 7.5 | CUDA 12.8 wheel | FP16，按可用后端选择 | 未实机测试 |
| Ampere / Ada 8.x | CUDA 12.8 wheel | 支持时 BF16 / TF32 | 未实机测试 |
| Blackwell，如 RTX 5070 Laptop | CUDA 12.8 wheel | 支持时 BF16 / TF32 | 本机实际检查 |

这里的“策略”不是每个型号都已训练成功。M40 不支持 BF16、TF32 或 Flash Attention；启用某个 PyTorch 后端开关也不代表所有 GPU 都能执行该后端。未来架构若不在 wheel 内核范围内，预检必须失败，不能直接宣称所有 N 卡通用。

CUDA cubin 对同一主版本的后续次版本可兼容，因此 `sm_50` 可以覆盖 M40 的 `sm_52`。预检不逐字要求 `sm_52`，但会检查架构范围并实际执行前向、反向和同步，而不只调用 `is_available()`。

## 检查命令

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe tools\doctor.py --require-cuda --output checks\doctor.local.json
.\.venv\Scripts\python.exe -m unittest discover -s work -p "test_*.py"
```

检查包括 Python、torch 与 CUDA 构建、可用内核、基线前向/反向、权重严格加载、音频解码、Qt 运行库、独立检查器和 400ms 策略、资源包是否就绪。`--download-models` 另检查结构辅助权重。缺配置库时会明确记录未就绪，不能把“环境可运行”当成“可以生成”。

完整生成还依赖音频格式、BPM、偏移、类型、定数附近的配置覆盖和逐谱验收。环境检查通过不保证所有歌曲可成功生成。

## 依赖分层

- 系统：NVIDIA 驱动、Windows 与 Python 自带/配套运行库；脚本不自动改显卡驱动。
- PyTorch：先从官方 CUDA index 安装匹配的 torch/torchaudio，再安装其余依赖，避免覆盖。
- Python 与 Qt：NumPy、SciPy、librosa、SoundFile、PySide6 等；通过实际导入和界面加载验证。
- 结构组件：保留使用中的 Python 兼容实现，包括推理型 NATTEN 接口和有限 torchaudio I/O 适配。这些不等于完整 NATTEN CUDA 扩展或完整 torchaudio API。
- 独立检查器：固定上游提交，首次从所有者仓库获取；不把未确认许可的源码直接当自有代码发布。

官方安装依据：[PyTorch 旧版本构建表](https://pytorch.org/get-started/previous-versions/)。CUDA 12.6 与旧架构维护边界见 [PyTorch 发布维护说明](https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432)。当前选择的是已固定版本，不追随最新 torch 自动升级。
