# 安装与启动

[项目首页](../README.md) · [显卡兼容](COMPATIBILITY.md) · [常见问题](TROUBLESHOOTING.md)

## 下载两个文件

1. 登录有仓库访问权限的 GitHub 账号，下载[当前源码 ZIP](https://github.com/Holinality/MaiGo/archive/refs/heads/main.zip)，解压到本机有写入权限的目录。
2. 下载[配套配置库 ZIP](https://github.com/Holinality/MaiGo/releases/download/v0.4.3-baseline-preview/MCT_baseline_assets_0.4.3.zip)。保留 `MCT_baseline_assets_0.4.3.zip` 文件名及 ZIP 格式，放到项目根目录。安装程序也会在当前用户的下载目录寻找同名文件。

解压后的目录应类似下面的结构。

```text
MaiGo-main/
├── 一键搭建并启动.cmd
├── 一键配置环境.cmd
├── 启动MaiGo.cmd
├── MCT_baseline_assets_0.4.3.zip
├── requirements.txt
├── models/
├── tools/
└── work/
```

配置库压缩包大小为 62,432,131 字节。工具会核对压缩包和内部文件的 SHA-256，再导入到本机。摘要见 [models/baseline/library.json](../models/baseline/library.json)。

## 双击搭建

| 要做的事 | 双击 |
| --- | --- |
| 第一次安装，配置后直接进入桌面界面 | `一键搭建并启动.cmd` |
| 第一次安装或重配环境，稍后启动 | `一键配置环境.cmd` |
| 平时启动已配置的桌面界面 | `启动MaiGo.cmd` |

首次安装前需要一个支持该显卡的 NVIDIA 驱动。脚本将 Python 项目依赖放在项目目录内的 `.venv`，按所选 GPU 安装 PyTorch 和 TorchAudio，并准备独立检查器和本机预览资源。没有 Python 3.11 x64 时，一键入口会尝试用 Winget 安装。没有 Winget 的机器可先安装 [Python 3.11 x64](https://www.python.org/downloads/) 再运行。显卡驱动由使用者通过 [NVIDIA 驱动下载页](https://www.nvidia.com/Download/index.aspx)安装。

安装结尾会执行 CUDA 运算、基线权重加载、音频解码、Qt 和检查器诊断。安装日志在根目录的 `setup.log`，诊断输出为 `checks/doctor.local.json`。脚本能在缺少配置库时完成界面环境搭建。生成需要配置库，待 ZIP 下载完成后重新运行一键配置即可导入。

## 指定显卡、Python 路径或配置库

在项目根目录打开 PowerShell。用下面的命令查看 GPU 编号，编号从 0 开始。

```powershell
nvidia-smi --query-gpu=index,name,compute_cap,driver_version --format=csv
```

例如，使用第二张 GPU，指定配置库路径并启动桌面界面。

```powershell
powershell -ExecutionPolicy Bypass -File .\tools\setup_environment.ps1 -GpuIndex 1 -BankPackage "D:\Downloads\MCT_baseline_assets_0.4.3.zip" -Launch
```

| 参数 | 用法 |
| --- | --- |
| `-GpuIndex` | 选择显卡，默认使用编号 0 |
| `-BankPackage` | 指定配置库 ZIP 的实际路径 |
| `-PythonExe` | 指定已安装的 64 位 Python 3.11 解释器 |
| `-InstallPython` | 缺少合适的解释器时尝试通过 Winget 安装 |
| `-SkipModelDownload` | 暂缓下载 All-In-One 和 Demucs 的辅助权重 |
| `-PrepareTraining` | 预先准备 MERT 权重并执行一次推理检查，适合准备 V5 Transformer 训练时运行 |
| `-Offline` | 使用已准备的本地文件，适合无法访问模型仓库或 PyPI 的机器 |
| `-Wheelhouse` | 提供目标平台和所选 CUDA 构建对应的 `.whl` 文件目录 |
| `-Launch` | 安装及诊断通过后打开桌面界面 |

已装好 Python 和依赖，想提前准备 MERT 时，可以这样执行。

```powershell
powershell -ExecutionPolicy Bypass -File .\tools\setup_environment.ps1 -PrepareTraining
```

在远程机上使用网页界面时，在项目目录执行下列命令。网页服务绑定本机回环地址。

```powershell
.\启动MaiGo.cmd --web
```

## 准备训练定数目录

官谱定数要求两家目录一致，同时核对本地目标难度的谱面内容和初始时间参数。`--official-source` 应指向已确认来源的官谱导出目录，含自制谱的训练目录填在 `--source`。输出应使用新的 `output-mct-v4\catalog-*` 目录。

```powershell
.\.venv\Scripts\python.exe .\work\chart_catalog.py --source "D:\训练谱面" --official-source "D:\可信官谱" --output ".\output-mct-v4\catalog-verified"
```

缺少匹配指纹时，有有效本地等级的谱面仍可作为 Transformer 训练的弱标签。旧目录快照也可用于这一流程。重建配置库需要新版核对报告。既有检查点续训使用原任务的核对快照。

## 离线搭建与换机

离线安装所需的 Python、显卡驱动和 wheel 请先在联网环境准备。用 `-Wheelhouse` 指向兼容的 wheel 目录，`-BankPackage` 指向本地配置库 ZIP。独立检查器和需要的辅助权重也应提前下载到相应的项目目录。已经在同一台机器完成配置时，可以直接复用该项目的本地资源。

```powershell
powershell -ExecutionPolicy Bypass -File .\tools\setup_environment.ps1 -Offline -Wheelhouse "D:\MaiGo-Wheels" -BankPackage "D:\MaiGo-Assets\MCT_baseline_assets_0.4.3.zip"
```

换电脑时带上自己的数据、需要的检查点和配置库，并在目标机重新创建 `.venv`。CUDA wheel、Python 路径和运行时配置应匹配目标机，检查点使用时还要满足原任务所需的缓存与数据源。

## 安装后检查

1. 若安装失败，先查看 `setup.log` 中最后一次报错，区分驱动、依赖下载、模型下载和配置库导入。
2. 若界面提示配置库未就绪，检查 ZIP 的文件名、存放位置和 SHA-256。登录 GitHub 后从同一个 Release 重新下载。
3. 若需要重新验证环境，在项目目录执行语法如下的命令。

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe tools\doctor.py --require-cuda --require-library --output checks\doctor.local.json
```

生成成功的谱面包统一附带 `track.mp3`。MP3 输入可直接复制，其他格式会转码并检查导出音频的时间轴。

## 可选的推理加速

常规安装使用 PyTorch。使用可用的 CuPy/NVRTC 时，生成器可将三类静态判定合并为一次双精度 CUDA 调用。生成日志的 `harness.static_backend` 记录实际后端。

基线配置规划器支持 `--planner-backend tensorrt`。首次使用会按模型、显卡和运行时版本构建 FP32 TensorRT 引擎，后续读取本机缓存。桌面启动时也可在父进程中设置 `MCT_PLANNER_BACKEND=tensorrt`。此选项需要另外安装兼容的 TensorRT Python 运行时。

`--prefix-workers` 支持 1–12 个并行动态判定进程。自动配置按可用逻辑 CPU 数计算，取值 1–4。桌面可通过 `MCT_PREFIX_WORKERS` 调整。实验动态 CUDA 回放需要 MaiMuriDX 的 Python 环境安装可用的 CuPy/NVRTC。 [增量判定与加速说明](PLANNING_HARNESS.md#本地-cuda-动态判定实验)
