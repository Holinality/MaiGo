# 常见问题

[返回使用文档](README.md)

## 找不到 Python 3.11

`一键搭建并启动.cmd` 会先查找 Python 3.11 x64，缺少时尝试通过 Winget 安装。没有 Winget 时先手动安装 Python 3.11 x64，或通过安装脚本的 `-PythonExe` 参数指定解释器。显卡驱动请先在系统中装好。

## CUDA 不可用，或提示 `no kernel image`

查看根目录的 `setup.log`，确认检测出的显卡和 CUDA 安装包。M40、Pascal 使用 CUDA 12.6，50 系显卡使用包含 Blackwell 内核的版本。同时检查 NVIDIA 驱动是否支持所选 CUDA 版本。

## 出现 `ImportError` 或 DLL 加载错误

先运行[环境诊断](COMPATIBILITY.md#手动核对)，查看是 PyTorch、SoundFile、Qt 还是其他组件加载失败。换电脑后重新运行环境配置脚本。`.venv` 需要在目标机重建。

## 提示配置库未就绪，生成按钮不可用

把配套的 `MCT_baseline_assets_0.4.3.zip` 放在项目根目录，重新运行 `一键配置环境.cmd`。也可以手动导入：

~~~powershell
.\.venv\Scripts\python.exe tools\import_assets.py .\MCT_baseline_assets_0.4.3.zip
~~~

如果提示摘要不匹配，重新下载当前版本的资源包。遇到已有非空目录冲突时，先备份原配置库再处理。

## 第一次生成等待较久

程序可能正在下载辅助权重，或进行分轨和歌曲结构分析。进度与错误信息会记录在日志中。已确认歌曲段落时，也可以导入 JSON、CSV 或 LAB 标签。

## 提示端口被占用，或界面连接了另一份 MaiGo!!!!!

关闭旧实例后重试，或设置其他端口启动：

~~~powershell
$env:MCT_PORT='5071'
.\启动MaiGo.cmd
~~~

网页界面需要使用相同的端口。

## Fit 提示 BPM 不一致

Fit 沿用原谱时间轴。核对原谱的 BPM 控制和 `first` 偏移；通常可以将界面的 BPM 留空。Audio 模式出现半速或倍速识别时，可手动指定 BPM。

## 生成达到重试上限

查看输出目录中的 `composition.json` 和检查报告。候选不足、BPM 不合适、配置衔接困难或碰撞都可能导致失败。可根据报告调整定数、模式或原谱后重试。

反馈问题时，附上模式、定数、BPM、检查点名称和相关报错。分享日志前检查其中的个人路径与歌曲信息。
