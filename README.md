<div align="center">

<img src="work/assets/maigo-wordmark.png" alt="MaiGo!!!!!" width="360">

# MaiGo!!!!!

舞萌 / maimai 谱面生成与训练工具

v0.6.1 · V5 核心 · Windows x64

[当前源码](https://github.com/Holinality/MaiGo/archive/refs/heads/main.zip) · [配套配置库](https://github.com/Holinality/MaiGo/releases/download/v0.4.3-baseline-preview/MCT_baseline_assets_0.4.3.zip) · [更新记录](docs/CHANGELOG.md)

</div>

MaiGo!!!!! 能从音频分析节奏并生成 simai 谱面，也能保留原谱的采音，重新安排按键、长条、Touch 和滑轨。支持标准谱和 DX 谱，提供桌面与本机网页界面。

这次更新调整了主副歌的配置表达、双押分布和乐句接缝。训练时分别学习落点数量和同拍额外物件的安排，再结合已生成谱面的评分明细，增加对薄弱维度的训练关注。采音也加入了整段起音延迟比较，减少把鼓点的慢起音误听成三连音的情况。

## 首次安装

1. 下载当前源码 ZIP，解压到可写目录。
2. 下载 `MCT_baseline_assets_0.4.3.zip`，保持 ZIP 格式，放在解压后的项目根目录。文件名沿用配置库首次发布时的版本。
3. 双击 `一键搭建并启动.cmd`。机器已有 Python 3.11 x64 时会直接使用，缺少时会尝试通过 Windows 程序包管理器安装。脚本按 NVIDIA 显卡选择 PyTorch，安装依赖、导入配置库并运行检查，通过后打开桌面界面。
4. 以后双击 `启动MaiGo.cmd`。想先装环境、稍后再开界面时，运行 `一键配置环境.cmd`。

首次联网配置前先装好显卡驱动。换显卡、选择第二张 GPU 或准备离线安装时，按[安装说明](docs/INSTALLATION.md)操作。Tesla M40 走 CUDA 12.6 兼容路径。各型号的实测范围见[显卡兼容](docs/COMPATIBILITY.md)。

## 生成第一张谱

| 模式 | 要准备的文件 | 输出依据 |
| --- | --- | --- |
| **Audio** | MP3、WAV 或 FLAC | 从音乐估计节拍、段落和采音，再安排配置 |
| **Fit** | 音频和原谱 `maidata.txt` | 保留原谱选定难度的采音时间轴，重新安排配置 |

在「谱面生成 / 修改」选择文件、标准谱或 DX 谱，再设置难度类别和定数。例如 `MASTER` 是难度类别，`12.0` 是定数。BPM 和乐曲偏移通常留空。Audio 模式会分析音频，Fit 模式会读取原谱。

**V5 配置规划器 · 基线**适合首次使用。仓库附带规划器权重，导入配套配置库后即可生成。规划器先根据音频、定数和谱面类型估计配置分布，再从参考片段中选取候选。**V5 Transformer · MERT 双流**还需要兼容的训练检查点，生成时结合 MERT 音乐语义、80 维原生音频特征、谱面前文和持续动作状态。两个入口均使用独立检查器验收整谱。 [生成原理](docs/ARCHITECTURE.md)

通过验收的目录包含 `maidata.txt`、`track.mp3` 和检查报告。音频目录的 `bg.png`、`bg.jpg` 或 MP3 内嵌封面可以随谱面导出。可在界面打开实时预览，或交给已安装的 MiaCode 编辑。 [界面使用说明](docs/README.md)

## 训练

准备包含音频和 `maidata.txt` 的歌曲目录，给需要训练的难度补齐谱面类型与定数。训练工作台提供三条入口。

| 操作 | 权重与缓存 |
| --- | --- |
| 从零训练 | 新建模型。已有同一数据源的 MERT 缓存可以复用，新数据应先切片 |
| 微调 | 从兼容检查点加载权重，重新建立优化器，使用本次选中的数据和训练目标 |
| 断点续训 | 恢复权重、优化器、训练策略和进度，沿用该检查点的训练数据契约 |

双流训练面板提供高速（8 × 3）、均衡（4 × 6）和省显存（2 × 12）三档。没有定数库时，可勾选「使用本地等级」，按谱面的近似等级训练。全曲规划器支持单独训练，并可合并新增 DX 谱面的特征。详见[训练提速、环境准备与增量训练](docs/TRAINING_SPEED.md)。

V5 MERT 训练需要同时包含 MERT 语义和原生小节特征的缓存。已有完整 MERT 缓存时，可以选择检查点后使用「微调」学习本次的新目标。增删或替换歌曲后，用新目录重切片。切片报告会记录因语法或标签问题未纳入的谱面。安装时可选 `-PrepareTraining` 提前下载并试载 MERT。 [训练和验收流程](docs/TRAINING.md)

新训练会读取近期通过发布校验的生成评分，查看采音、手顺、乐句衔接和配置重复与变化中哪些维度偏弱，再为同谱种、相近定数和 BPM 的真人训练片段计算小幅权重调整。训练记录和检查点保存评分反馈快照，界面的断点续训会继续使用当时的目标与快照。各项分数的含义见[评分说明](docs/SCORING.md)。

## 文档与仓库

模型名称与软件版本分别记录。首个命名模型使用 **Anon**，同一名称可以保留多个修订版。训练得到的权重先作为候选；通过歌曲隔离的测试集和 Audio／Fit 生成对照后，才能设为默认模型。仓库目前附带的仍是配置规划器基线，未包含 Anon 权重。[命名模型与验证](docs/NAMED_MODELS.md)

- [安装、离线部署和多显卡](docs/INSTALLATION.md)
- [显卡兼容和诊断](docs/COMPATIBILITY.md)
- [本次更新内容](docs/CHANGELOG.md)
- [谱面评分](docs/SCORING.md)
- [常见问题](docs/TROUBLESHOOTING.md)
- [第三方依赖](docs/THIRD_PARTY_NOTICES.md)
- [运行问题核查与修复](docs/AUDIT_20261211.md)

项目名称统一为 **MaiGo!!!!!**，GitHub 地址为 [Holinality/MaiGo](https://github.com/Holinality/MaiGo)。GitHub 的仓库名称采用可用于地址的 `MaiGo`。

仓库中的 `models/baseline/` 保存基线权重及配置库清单，推理用的参考片段随独立配置库分发。训练歌曲、完整训练谱和切片缓存由使用者在本机准备。
