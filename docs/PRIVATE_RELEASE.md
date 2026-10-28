# 私有仓库与发布

本次发布仓库为 [Holinality/MCT](https://github.com/Holinality/MCT)，由所有者创建并确认为 **Private**。源码与资源按下面的范围分开管理；不要为方便下载而改成公开。

项目简介：

> 面向舞萌 / maimai 的音频条件配置规划与 simai 生成工具。提供 Audio/Fit、标准/DX、D8 变换及独立规则检查；当前分发为配置规划器基线。

## 内容划分

普通 Git：源码、Qt/QML 与网页 GUI、部署脚本、文档、测试、第三方许可与小型基线权重。

私有 Release：`MCT_baseline_assets_0.4.3.zip` 推理配置库。它含参考配置片段，但不含音频特征训练数据；未经确认不要公开分发。运行时下载的结构模型、分轨权重和检查器也不进入提交。

不提交 `.venv`、原始音频、完整谱面数据集、切片、数据库、日志、视频、密钥、局域网地址或运行态配置。`.gitignore` 是防线，不是检查的替代。

推送前执行 `python tools/release_audit.py`，核对模型清单仅有 `models/baseline/planner.pt`，再检查 `git diff --cached`。资源 ZIP 与文件摘要见 `models/baseline/library.json`。

## 仓库访问与协作

协作者通过仓库邀请取得访问，Release 资源也维持同样的私有范围。新设备在 GitHub 连接中只授权需要的仓库。不要把 token 写进 remote URL、脚本、README 或截图。

此目录尚未获得一个对所有内容通用的开源许可证；私有不等于素材可以任意再分发。决定公开前，重新确认自有代码许可、第三方代码、辅助模型和配置素材的权利，不能简单把所有文件统称 MIT。
