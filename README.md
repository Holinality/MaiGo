<div align="center">

# MCT · Mai Chart Transformer

**先听清节奏，再考虑怎么写谱。**

面向舞萌 / maimai 的音频条件配置规划与 simai 生成工具

`0.4.3 · Private Preview` · `Windows x64` · `NVIDIA CUDA` · `Audio / Fit`

</div>

MCT 是一个还在打磨的制谱辅助项目。它把音频分析、配置规划、片段检索和独立规则检查接起来，让一段音频走到可导入制谱器的 `maidata.txt`。目标不是给每个音符随机找位置，而是让配置、速度、前后文和谱面类型共同参与选择。

**此发布版只自带「V4 配置规划器 · 基线」：142,705 参数的 MLP 规划器与风险头，不是预训练 Transformer。** 仓库名称保留项目名，不能据此把默认模型当成大语言模型或完全原创的端到端写谱模型。Transformer 实验源码保留，但不附带 Transformer、旧 M40 或 V3 模型权重。

## 可以做什么

- **Audio**：分析音频节奏，按谱面类型和定数选配置；优先采用 4 / 8 / 12 / 16 / 24 分网格，并避开可确认的静音尾段。
- **Fit**：保留原谱采音时间轴，重选完整配置；衔接搜索考虑相邻段落与持续动作，不只看当前一小段。
- **标准 / DX**：分别过滤候选，不把 Touch 配置直接塞进标准谱。
- **D8 空间变化**：提供八键旋转、镜像候选；不强行镜像整首，相同配置换方向仍计重复。
- **导出验收**：语法、配置分布、独立 MaiMuriDX 检查、文本整理及谱面与音频发布回执。
- **桌面与网页**：Qt/QML GUI 与 Web 面板共用后端，显示资源占用、任务进度与失败原因。

## 先看边界

![基线发布界面](docs/images/baseline-gui.png)

界面示例；状态为演示数据，不作为性能或生成效果证据。

默认链路是 **音频条件规划 + 配置检索 + 前后文搜索**。配置几何来自参考库；换方向不等于学会新配置。主副歌识别是估计，不保证每首都正确；自动 BPM 和偏移也可能有半速、倍速或首拍歧义，允许手动修正或导入段落标签。

“检查通过”只表示通过当前规则，不等于有音乐性、手感良好或达到官谱水平。不通过时保留拒绝原因，不删掉 Slide 冒充成功。正式使用前仍需在制谱器中试听、试玩和审谱。

## 快速开始

首次使用需要联网安装环境，并非免安装 EXE。完整部署包已经带上配套配置库；如果只下载 GitHub 源码，则需要另外下载资源包。

1. 准备 Windows x64、Python **3.11 x64** 与 Python Launcher（`py -3.11`），以及兼容驱动。脚本不自动安装或改动显卡驱动。
2. 下载源码和配套私有 Release 的 `MCT_baseline_assets_0.4.3.zip`，把资源包放在仓库根目录。源码只携带小型基线权重，较大的配置数据库单独管理。
3. 双击 **`一键配置环境.cmd`**。它会检测显卡、建立项目 `.venv`、安装匹配的 PyTorch 与运行库、导入校验过的配置库、获取固定版本的检查器，并执行实际 CUDA 前向和反向测试。
4. 双击 **`启动MCT.cmd`**，进入“谱面生成 / 修改”。默认模型即“V4 配置规划器 · 基线”。

默认会准备结构识别与分轨组件的辅助权重，需要联网。它们是运行依赖，不是自带的 MCT 谱面模型。需要晚些下载：

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_environment.ps1 -SkipModelDownload
```

多显卡与自定义资源包路径：

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_environment.ps1 -GpuIndex 1 -BankPackage "D:\Downloads\MCT_baseline_assets_0.4.3.zip"
```

选择音频、Audio / Fit、标准 / DX、难度槽和定数；Fit 还需原谱。BPM 与偏移留空自动分析或读取原谱，可导入 JSON / CSV / LAB 段落标注。检查最终包中的谱面、音频、`composition.json` 与验证报告，而不只是看“生成完成”。

## 不包含什么

不含原始训练歌曲、完整训练谱面、音频特征切片、历史日志、视频、其他模型权重或开发机虚拟环境。

**推理配置库仍含从参考谱面提取的配置片段。** 它不是音频训练集，也不是“不含任何训练衍生素材”的空白资源。只按获准范围用于当前私有项目，不能未经授权改作公开数据集。推理库去掉了训练音频特征、风险训练表和原始文件路径，不能拿它当完整训练库续训。

## 文档

- [工作原理与真实模型边界](docs/ARCHITECTURE.md)
- [训练、验证与后训练流程](docs/TRAINING.md)
- [显卡兼容与运行库检查](docs/COMPATIBILITY.md)
- [部署排错](docs/TROUBLESHOOTING.md)
- [私有仓库与 Release 管理](docs/PRIVATE_RELEASE.md)
- [第三方依赖与素材边界](THIRD_PARTY_NOTICES.md)
- [验证记录](checks/compatibility-summary.json)

