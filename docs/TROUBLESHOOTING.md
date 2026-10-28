# 部署排错

**找不到 `py -3.11`**：先安装 Python 3.11 x64 与 Python Launcher。此脚本负责项目环境，不偷偷改系统 Python 或显卡驱动。

**CUDA 不可用 / no kernel image / cuDNN 不支持架构**：查看 `setup.log` 中 GPU 能力和 wheel。M40/Pascal 使用 cu126 legacy；50 系使用包含 Blackwell 的构建。不要从任意教程安装另一个 torch 覆盖。检查驱动是否足够运行所选 CUDA。

**pip check 通过，仍有 ImportError 或 DLL 错误**：依赖元数据通过不等于二进制可用。运行 doctor，看实际 torch、SoundFile、PySide6 与模型测试。不要跨机器直接复制 `.venv`，也不要混装不同 CUDA 的 torch/torchaudio。

**资源库未就绪、生成按钮不可点**：下载配套私有 Release 资源 ZIP，放根目录重跑环境脚本，或执行 `python tools/import_assets.py 路径`。只含权重不能替代配置库。导入器不覆盖未知非空目录，不忽略摘要错误。

**第一次结构分析很久**：分轨和歌曲结构是生成前处理，不是 Transformer 训练。可以提前下载辅助权重，或提供人工确认的 JSON/CSV/LAB 段落标签。不能因服务能启动就认定模型文件已经下载完毕。

**启动时已有端口 / 打开了另一个项目后台**：关闭旧实例，或设置 `MCT_PORT` 再启动。新发布版会核对服务根目录，防止把当前 GUI 接到别的 MCT 副本。运行在不同端口时，网页也要使用相同端口。

**Fit 提示 BPM 不一致**：Fit 保留原谱时间轴，手填 BPM 不能当作重写原谱变速的方式。核对源谱 `first` 和 BPM 控制。Audio 的自动估计可能半速/倍速，需要人工复核。

**候选被拒绝 / 达到重试上限**：查看 `composition.json` 和独立检查报告。定数范围缺候选、速度不兼容、碰撞、持续动作或分布偏离都可能导致失败。失败不是成功，也不会自动删 Slide 或跳过检查器。保留日志用于复现，但不要把个人绝对路径和歌曲上传到仓库。

**基线只有十几万参数，为什么项目名有 Transformer**：这是项目名称与发布模型的区别。默认基线是 MLP 规划器加检索；本发布版不带 Transformer 权重。不要拿实验模型的参数量替默认基线宣传。
