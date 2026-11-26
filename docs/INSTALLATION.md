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
