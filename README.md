<div align="center">

<img src="work/assets/mct-logo.svg" alt="Mai Go!!!!!" width="72">

# Mai Go!!!!!

舞萌 / maimai 谱面生成与训练工具

v0.5.1 · Windows · NVIDIA

[下载源码](https://github.com/Holinality/MCT/archive/refs/heads/main.zip) · [下载配置库](https://github.com/Holinality/MCT/releases/download/v0.4.3-baseline-preview/MCT_baseline_assets_0.4.3.zip) · [使用文档](docs/README.md)

</div>

MCT 可以根据音频生成 simai 谱面，也可以保留原谱的采音，重新安排配置。支持标准谱和 DX 谱，提供桌面界面与网页界面。

当前附带 **V4 配置规划器基线**，共 142,705 个参数。模型预测配置特征，程序从参考配置库中选择片段，再根据节奏和前后文组合成谱面。v0.5.1 可继续用原来的基线配置库。Transformer 训练需自行准备数据与检查点。

## 安装

需要 Windows 64 位、Python 3.11 64 位（含 Python Launcher）和 NVIDIA 显卡驱动。首次配置需要联网。

1. 下载上方的源码 ZIP，解压到本地文件夹。
2. 下载 `MCT_baseline_assets_0.4.3.zip`，**保持 ZIP 格式**，放到与 `启动MCT.cmd` 相同的文件夹。
3. 双击 `一键配置环境.cmd`，等待依赖安装和运行检查完成。
4. 提示配置成功后，双击 `启动MCT.cmd`。

如果使用已带配置库的完整部署包，从第 3 步开始。以后直接运行 `启动MCT.cmd` 即可。

脚本会检测显卡并选择对应的 PyTorch 安装包，再导入配置库、下载独立检查器和音频辅助模型。多显卡选择和手动安装方法见[安装说明](docs/INSTALLATION.md)。

## 生成谱面

| 模式 | 需要的文件 | 用途 |
| --- | --- | --- |
| Audio · 音频生成 | 音频 | 分析节奏并生成新谱 |
| Fit · 保留采音（V4 默认） | 音频、原谱 `maidata.txt` | 保留原谱时间轴，重新安排配置 |

在“谱面生成 / 修改”中选择文件、模式、谱面类型、难度类别和定数，然后开始生成。BPM 和乐曲偏移可以留空，由程序分析或从原谱读取。

V4 的默认规划方式为「重音优先」，可切换到联合规划或其他模式。难度类别指 `EXPERT`、`MASTER` 等栏目；定数指 `12.0`、`13.7` 这样的难度数值，两者分别填写。详细说明见[使用文档](docs/README.md)。

导出目录包含 `maidata.txt`、音频和检查报告。音频同目录的 `bg.png` 或 `bg.jpg` 会一并写入，MP3 的内嵌封面也可作为背景。导出通过验收后，点击「MiaView 实时预览」即可播放、拖动进度并查看键位轨迹。详细轨道可用「在 MiaCode 打开」，将 MiaCode 解压到项目的 `tools` 或通过 `MIACODE_EXE` 指定其可执行文件。

v0.5.1 在候选排序中考虑左右手占用、快速移手和配置间的衔接。Transformer 的新训练和微调会从实际谱面学习短时间的键位变化、切片交界处的接法及小节间的配置变化。原检查点断点续训沿用记录的训练目标。实现参考了 [ChroMAI 手顺评估](https://github.com/baiqieji233/ChroMAI/blob/main/src/maichart/composer_v2/hand_flow.py) 和 [maimai Chart Studio 的移动偏好](https://github.com/HuaHuaOfficial/maimai-chart-studio/blob/main/src/chart_runtime/harness/sampling.py#L307-L352)。

生成页面显示谱面评分，Fit 另显示与原谱的配置重合比例。评分细项见 [生成与训练](docs/MCT_050.md)。

## 界面预览

![MCT 桌面界面](docs/images/baseline-gui.png)

图中状态为示例数据。

## 项目目录

| 目录 | 内容 |
| --- | --- |
| `configs/` | 默认配置 |
| `docs/` | 安装、原理、训练及排错说明 |
| `models/baseline/` | 基线权重与配置库信息 |
| `tools/` | 安装、启动和环境检查脚本 |
| `work/` | 界面、训练、生成与检查代码 |
| `checks/` | 测试记录 |

## 文档

- [安装与启动](docs/INSTALLATION.md)
- [使用方法与术语](docs/README.md)
- [模型和生成原理](docs/ARCHITECTURE.md)
- [训练流程](docs/TRAINING.md)
- [显卡兼容](docs/COMPATIBILITY.md)
- [常见问题](docs/TROUBLESHOOTING.md)
- [仓库与版本发布](docs/PRIVATE_RELEASE.md)
- [第三方依赖](docs/THIRD_PARTY_NOTICES.md)

## 测试情况

Windows 云端环境已完成依赖安装和回归检查：191 项测试中，188 项通过，3 项跳过。本机另已完成 RTX 5070 Laptop 的 CUDA、模型加载、音频处理和 Qt 运行检查，以及完整部署包的新目录导入检查。其他显卡的实测范围见[兼容说明](docs/COMPATIBILITY.md)。

项目不附带原始训练歌曲、完整训练谱面或切片缓存。配套配置库保留了用于生成的参考谱面片段，重新训练需要另外准备数据。
