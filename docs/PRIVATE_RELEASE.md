# 仓库与版本发布

[返回使用文档](README.md)

仓库地址为 [Holinality/MaiGo](https://github.com/Holinality/MaiGo)。当前为私有仓库，协作者需要获得访问邀请。

## 文件放在哪里

| 位置 | 内容 |
| --- | --- |
| Code | 源码、界面、安装脚本、文档、测试与小型基线权重 |
| Releases | `MCT_baseline_assets_0.4.3.zip` 配置库，或已带该资源的完整部署包 |
| 使用者本机 | Python 环境、辅助权重、检查器、训练数据、切片缓存、日志和导出文件 |

目前的[基线预览版](https://github.com/Holinality/MaiGo/releases/tag/v0.4.3-baseline-preview)提供独立配置库。GitHub 自动生成的 Source code ZIP 包含该标签对应的源码。

## 发布前检查

在项目根目录运行 `python tools/release_audit.py`，检查待提交文件。当前分发的模型清单应只有 `models/baseline/planner.pt`，配置库的摘要记录在 `models/baseline/library.json`。

训练资料、切片、虚拟环境、日志和密钥不进入源码提交。配置库仍含参考谱面片段，分发范围需与素材授权一致。

## 更新版本

源码更新提交到分支，打包完成后创建对应标签和 Release，填写变更说明，再上传资源附件。已发布标签用于记录该版源码。只改首页说明时，更新分支即可。

GitHub 连接、仓库邀请和 Release 下载均使用各自的账号权限。凭据交给 GitHub 登录流程管理，避免写入脚本和仓库地址。

项目尚未选定覆盖自有代码的公开许可证。第三方组件的原始许可见[第三方依赖](THIRD_PARTY_NOTICES.md)。
