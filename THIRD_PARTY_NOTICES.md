# 第三方依赖与素材边界

MCT 自有代码的公开许可尚未由所有者选定，本目录按私有协作准备，不宣称已经整体开源。已有第三方权利与许可不因私有仓库而消失。

- [PyTorch](https://github.com/pytorch/pytorch)、NumPy、SciPy、librosa、SoundFile、PySide6 等通过运行环境安装，各依其自身许可。
- [All-In-One](https://github.com/mir-aidj/all-in-one) 为 MIT 项目；所用版本 1.1.0 的许可文本随 vendored 元数据保留。模型权重的使用范围应独立核实。
- [Demucs](https://github.com/facebookresearch/demucs) 与相关 Python 依赖保留各自许可；分轨权重由运行时从上游获取。
- 本目录含为结构推理服务的 NATTEN 兼容函数和有限 torchaudio I/O 适配，不等同于官方完整 API。兼容代码的存在必须在依赖与方法说明中披露。
- [MaiMuriDX](https://github.com/Minepig/MaiMuriDX) 作为独立检查器。当前未确认可适用于其全部源码的再分发许可证，因此不将检查器源码纳入本 Git 提交；部署脚本从所有者固定提交获取并校验。
- MiaCode、Majdata、simai 资料及其他相关项目可作为研究参考，不代表它们为 MCT 背书或共同开发。本目录不包含对方完整应用、皮肤、音乐、训练压缩包或私有源码包。
- 推理数据库含参考谱面的配置片段，虽不带原始歌曲与训练音频特征，仍不应称作没有素材权利问题。仅按获准范围私有使用，公开前另行确认。

`work/vendor-structure` 中的 `.dist-info/licenses` 等原始许可文件应保留。不得删除原作者版权声明，也不得用一个新 LICENSE 覆盖不属于自己的内容。
