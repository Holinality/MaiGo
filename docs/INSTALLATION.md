# 安装与启动

[返回使用文档](README.md)

## 需要准备

- Windows 64 位。
- Python 3.11 64 位及 Python Launcher，安装后应能运行 `py -3.11`。
- NVIDIA 显卡及对应驱动。已验证和待验证的机型见[显卡兼容](COMPATIBILITY.md)。
- 可下载 Python 依赖、检查器和辅助模型的网络连接。

## 下载与解压

1. 下载[当前源码 ZIP](https://github.com/Holinality/MCT/archive/refs/heads/main.zip)，解压到本地。
2. 下载[配套配置库](https://github.com/Holinality/MCT/releases/download/v0.4.3-baseline-preview/MCT_baseline_assets_0.4.3.zip)，放在与 `启动MCT.cmd` 相同的文件夹，保持 ZIP 格式。

目录中应能看到：

```text
MCT/
├── 一键配置环境.cmd
├── 启动MCT.cmd
├── MCT_baseline_assets_0.4.3.zip
├── requirements.txt
├── configs/
├── models/
├── tools/
└── work/
```

完整部署包已包含配置库，解压后即可进入下一步。私有仓库的文件下载需要使用已获授权的 GitHub 账号。安装脚本还会下载并逐文件校验 MiaView Web 播放器；完成后预览资源保存在 `work/vendor/MiaView_Web/player`，不会在每次浏览时访问外部站点。

## 配置环境

双击 `一键配置环境.cmd`。脚本会在项目目录创建 `.venv`，检测显卡并安装对应的 PyTorch 和其他依赖，然后导入配置库、下载检查器及音频辅助模型，最后执行运行检查。

出现错误时窗口会保留，详细记录在根目录的 `setup.log`。看到配置成功后，双击 `启动MCT.cmd`。

## 手动选项

以下命令在项目根目录的 PowerShell 中运行。

指定第二张显卡及其他位置的配置库：

```powershell
powershell -ExecutionPolicy Bypass -File .\tools\setup_environment.ps1 -GpuIndex 1 -BankPackage "D:\Downloads\MCT_baseline_assets_0.4.3.zip"
```

暂缓下载音频辅助模型：

```powershell
powershell -ExecutionPolicy Bypass -File .\tools\setup_environment.ps1 -SkipModelDownload
```

完成辅助模型下载前，相关音频分析功能仍需要联网准备模型。单独运行诊断或重新导入配置库的方法见[常见问题](TROUBLESHOOTING.md)。

## 日常使用

以后直接运行 `启动MCT.cmd`。换电脑后重新配置环境，保留所需的模型、配置库和用户数据即可。

生成成功的谱面包统一输出 `track.mp3`。MP3 输入直接复制，其他格式在导出时转码并校验解码后的时间轴。

### 可选的推理加速

CUDA 模式会在可用时通过 CuPy/NVRTC 将三类静态判定合并为一次双精度 CUDA 调用。常规安装使用 PyTorch，生成日志的 `harness.static_backend` 记录本次实际后端。

基线配置规划器支持 `--planner-backend tensorrt`。它使用独立的 CUDA 流和 FP32 TensorRT 引擎。首次运行会构建引擎，后续运行从本机用户缓存读取。缓存按权重、网络结构、设备和运行时版本区分。在桌面启动器的父进程设置 `MCT_PLANNER_BACKEND=tensorrt` 也可选择此后端。该路径需要兼容的 TensorRT 11 Python 运行时。TensorRT 与 PyTorch 的浮点输出可能存在细微差异。

`--prefix-workers` 支持 1–12 个并行动态判定进程。默认取可用逻辑 CPU 数的一半，范围为 1–4。桌面运行可通过 `MCT_PREFIX_WORKERS` 设置。多首并发时，各首歌分别使用自己的快照协调器。

实验性的 CUDA 动态回放需要 MaiMuriDX 所用的 Python 环境安装可用的 CuPy/NVRTC。使用 `--device cuda` 并设置 `MCT_DYNAMIC_GPU=full` 可启用它。开关与验收选项见 [Planning Harness](PLANNING_HARNESS.md#本地-cuda-动态判定实验)。
