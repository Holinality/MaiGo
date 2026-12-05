# 第三方依赖

[返回使用文档](README.md)

以下组件按各自的许可证使用。MaiGo!!!!! 自有代码的公开许可尚未选定，当前仓库用于私有协作。

- [PyTorch](https://github.com/pytorch/pytorch)、NumPy、SciPy、librosa、SoundFile、PySide6 等通过运行环境安装，各依其自身许可。
- [MERT-v1-330M](https://huggingface.co/m-a-p/MERT-v1-330M) 用于只读音乐特征提取，固定 revision `5240c2708a5acaee1007f43fb9735c7dcd0b78c9`。上游模型卡标注为 **CC BY-NC 4.0**；本项目不重新许可该权重，也不得把该权重或其派生服务用于商业用途而未另行取得授权。模型权重由运行时从 Hugging Face 获取，仓库不打包权重。
- [ChroMAI](https://github.com/baiqieji233/ChroMAI) 用于研究连续事件训练、MERT 适配和歌曲级验证流程。其完整源码不随本项目分发；使用和再分发时以上游 `LICENSE`、`LICENSE_SCOPE.md` 与 `THIRD_PARTY_NOTICES.md` 为准。
- [All-In-One](https://github.com/mir-aidj/all-in-one) 为 MIT 项目；所用版本 1.1.0 的许可文本随 vendored 元数据保留。模型权重的使用范围应独立核实。
- [Demucs](https://github.com/facebookresearch/demucs) 与相关 Python 依赖保留各自许可；分轨权重由运行时从上游获取。
- 项目包含用于结构推理的 NATTEN 兼容函数和有限的 torchaudio 音频读写适配，支持范围小于官方完整 API。
- [MaiMuriDX](https://github.com/Minepig/MaiMuriDX) 作为独立检查器。当前未确认可适用于其全部源码的再分发许可证，因此不将检查器源码纳入本 Git 提交；部署脚本从所有者固定提交获取并校验。
- MiaCode、Majdata、simai 资料及其他相关项目用于研究参考，本仓库未分发其完整应用、皮肤、音乐或私有源码包。
- 推理配置库含参考谱面片段，分发时需核对素材授权。本项目不附带原始训练歌曲和完整训练谱面。

原始许可文件保存在 `work/vendor-structure` 的 `.dist-info/licenses` 等目录中，连同作者版权声明一并保留。
