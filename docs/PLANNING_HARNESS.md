# 增量可行掩码

`generate_mct_v4.py` 使用 snapshot → candidate mask → commit 接口选择完整配置。原模型、候选来源、D8 变换、评分、定数质量门和发布协议不变；检查范围仅为 MCT 当前的 MaiMuriDX，不引入外部 HARD/QUALITY、手序或接触预算。

## 选择与提交

首先保留原算法的初始方案：若原有质量门和 MaiMuriDX 检查通过，直接复用同一方案。拒绝时复用已经计算的 shortlist 和音频目标，将初始方案的 `reference_slides` 传回原有重选评分，在可行空间中维持原来的组成约束。

`mct_harness/static_masks.py` 将 MaiMuriDX 的 `Overlap / TapOnSlide / SlideHeadTap` 原谓词编译为 float64 分块张量掩码，包括 Hold、连续轨道和 WiFi 三尾；阈值和几何由当前 MaiMuriDX 提供。批量传输直接复用 `tensor_pack.py`，掩码在与规划器相同的 CPU/CUDA 设备上计算，再交给原评分选择。

规则适配器 `mct_harness/native_state.py` 使用 MaiMuriDX 原生 parser、动作转换及 `JudgeManager.tick`。通过静态掩码的候选从已通过方案的状态快照分叉，只推进尚未判定的历史及新增配置；拒绝的分支不写回父状态。已结束的历史不重新回放，未结束的 Hold、Track、Touch、Pad 状态及其动作来源完整保留。

静态掩码拒绝的候选不进入动态推进；其余候选执行到自身所有物件结束。缓存保存的是片段边界两秒前的检查点，用于追加配置后重新计算原生 head/Touch/Slide 动作归属；这不是跳过候选尾部检查。原生激活窗口之前不可能受新配置影响的判定结果直接复用。遇到显式时值伸入已结算历史的输入，改用原生初始状态，不能推测兼容。

快照以完整前缀的原生物件语义、实际浮点时刻和时值绑定，改变过去的几何就不能借用旧状态。静态可行掩码另以实际活动物件及当前候选的几何、时值绑定；无关的已结束历史不影响该掩码，活动 Hold 或 Track 改变则必须重算。这里缓存的是 MaiMuriDX 自身的判定，不是按 donor ID 永久禁用某种配置。

终端路径必须具有完整候选的通过记录，并满足原有质量门和 Slide 保留比例。最后由原 `publish_candidate` 在独立进程中对格式化后的字节做一次完整 MaiMuriDX 验收，检查原有语法和 Audio/Fit 时间契约，并绑定发布回执。候选掩码和快照都不是发布许可。

## 执行边界

规划器继续使用原来的 `--device auto/cpu/cuda`；静态可行掩码复用同一设备，不增加 CuPy 或 CUDA 编译器依赖。原生动态适配使用配置中的 MaiMuriDX Python 环境，常驻进程持有可复用状态，返回结果保持候选原顺序。一次生成只进入一次 `compose` 事务和一次最终发布，不再随机重生、导出、拒绝整首歌。

`--attempts` 保留为现有调用方的资源预算单位，每单位允许 256 次新的规则评估（默认 24 即 6,144）。已知可行掩码的缓存命中不重复计算、不消耗新的评估次数，实际查询、状态复用及判定 tick 数分别记录。缓存有容量上限，请求有超时；Windows 清理整个本任务检查器进程树，包含可能持有管道的虚拟环境启动器子进程。预算耗尽、检查器故障或没有可行配置时停止，不放宽规则，不删除物件冒充成功。

任务附带 `planning-harness.json`，记录新评估量、掩码命中、快照复用、实际推进 tick 数、预算和原方案是否复用。`composition.json` 及原有发布回执区分规划失败与已经发布的输出。

## 回归入口

`work/test_planning_harness.py` 验证掩码事务、跨段 Hold、作用域、预算、管道超时、组成参考传递及渲染一致性。`work/test_mct_static_masks.py` 将 CPU/CUDA 谓词计数对照原版静态检查，覆盖边界、补齐和分块。`work/test_mct_harness_state.py` 将增量结果逐项对照原版从头检查，覆盖分支回退、WiFi、Touch Hold、多 Track、BPM 变化和小数偏移。测试使用合成谱面，不携带歌曲或配置库。
