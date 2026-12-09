# 增量可行掩码

`generate_mct_v4.py` 使用 snapshot → candidate mask → commit 接口选择完整配置。原模型、候选来源、D8 变换、评分、定数质量门和发布协议不变；检查范围仅为 MaiGo!!!!! 当前的 MaiMuriDX，不引入外部 HARD/QUALITY、手序或接触预算。

## 选择与提交

初始方案通过配置质量、MaiMuriDX 和拟人质量检查后直接复用。拒绝时复用已经计算的 shortlist 和音频目标，将已有初始方案的 `reference_slides` 传回重选评分。首轮在衔接处走入死路时，有界搜索会重新考虑前面的乐句。一个候选无法渲染时，其余候选仍可继续判定。第一批结尾均未通过时，可在当前前缀的候选中再检查最多 32 个结尾，保留末尾休止。所有结尾共用本次检查预算。默认最多对 16 个通过物理检查的完整候选做拟人质量评审，包含初始方案。

失败时可以从 `planning-harness.json` 查看 `original_rejection`（首次方案）、`local_backtracks`（回溯片段）、`render_errors`（无法渲染的原因样例）、`reserve_endings`（进入备用评审的结尾数）和 `finalist_rejected`（拟人评审结果）。最终仍由独立发布流程检查谱面和音频。

普通 Audio 模式在选第一句前统计各段候选的采音数、物件数上下限，并留出后续段落能承接的数量。静音段的容量为零。后续可用范围很窄时，规划器会提前从可变化的片段补足全曲密度。末段再按全曲文档的计拍长度，以及 Slide、Hold、Touch、Break、EACH 的实际分母比较目标。Fit 和锁定 WHEN 保留输入指定的采音时刻。`composition.json` 的 `audio_count_budget` 记录各段候选独立可提供的总数范围和目标范围，实际可衔接的组合还须通过物理检查。

`mct_harness/static_masks.py` 将 MaiMuriDX 的 `Overlap / TapOnSlide / SlideHeadTap` 原谓词编译为 float64 分块张量掩码，包括 Hold、连续轨道和 WiFi 三尾；阈值和几何由当前 MaiMuriDX 提供。批量传输直接复用 `tensor_pack.py`，掩码在与规划器相同的 CPU/CUDA 设备上计算，再交给原评分选择。

规则适配器 `mct_harness/native_state.py` 使用 MaiMuriDX 原生 parser、动作转换及 `JudgeManager.tick`。通过静态掩码的候选从已通过方案的状态快照分叉，只推进尚未判定的历史及新增配置；拒绝的分支不写回父状态。已结束的历史不重新回放，未结束的 Hold、Track、Touch、Pad 状态及其动作来源完整保留。

静态掩码拒绝的候选不进入动态推进；其余候选执行到自身所有物件结束。缓存保存的是片段边界两秒前的检查点，用于追加配置后重新计算原生 head/Touch/Slide 动作归属；这不是跳过候选尾部检查。原生激活窗口之前不可能受新配置影响的判定结果直接复用。遇到显式时值伸入已结算历史的输入，改用原生初始状态，不能推测兼容。

快照以完整前缀的原生物件语义、实际浮点时刻和时值绑定，改变过去的几何就不能借用旧状态。静态可行掩码另以实际活动物件及当前候选的几何、时值绑定；无关的已结束历史不影响该掩码，活动 Hold 或 Track 改变则必须重算。这里缓存的是 MaiMuriDX 自身的判定，不是按 donor ID 永久禁用某种配置。

终端路径必须具有完整候选的通过记录，并满足原有质量门和 Slide 保留比例。最后由原 `publish_candidate` 在独立进程中对格式化后的字节做一次完整 MaiMuriDX 验收，检查原有语法和 Audio/Fit 时间契约，并绑定发布回执。候选掩码和快照都不是发布许可。

## 执行边界

**配置选择必须在生成阶段完成。** Fit 和锁定 WHEN 先保留固定采音时间，再在 `compose` 事务内做候选筛选、跨段可行性判定及有界回退。最终验收的输入是唯一选定的谱面，`publish_candidate` 只做独立复验与发布判定。禁止在发布或最终验收阶段重选配置、触发整谱再生成、因验收失败删除物件，或把最终验收循环用作搜索预算。验收拒绝时记录报告并结束本次任务。

规划器继续使用原来的 `--device auto/cpu/cuda`。静态可行掩码复用同一设备，CUDA 上可用 CuPy/NVRTC 合并谓词，普通部署继续使用 PyTorch。动态判定由配置中的 MaiMuriDX Python 环境执行。常驻协调进程保存前缀状态并批量分发候选，返回结果保持候选原顺序。一次生成只进入一次 `compose` 事务和一次最终发布。

`--attempts` 保留为现有调用方的资源预算单位，每单位允许 256 次新的规则评估（默认 24 即 6,144）。已知可行掩码的缓存命中不重复计算、不消耗新的评估次数，实际查询、状态复用及判定 tick 数分别记录。缓存有容量上限，请求有超时；Windows 清理整个本任务检查器进程树，包含可能持有管道的虚拟环境启动器子进程。预算耗尽、检查器故障或没有可行配置时停止，不放宽规则，不删除物件冒充成功。

任务附带 `planning-harness.json`，记录新评估量、掩码命中、快照复用、实际推进 tick 数、预算和原方案是否复用。`composition.json` 及原有发布回执区分规划失败与已经发布的输出。

## 回归入口

`source-and-cpu-checks` 会运行 Harness 的确定性性能回归。用同一前缀和候选比较串行、多 worker 及从头判定，确认判定一致、共享路径命中前缀状态、实际模拟 tick 数低于从头判定。缓存渲染测试同时检查字节一致性和已缓存片段的重复渲染次数。改动热路径时保留这些约束。涉及 CUDA 性能的改动还需使用相同输入、种子、后端和预热条件对比旧版与新版，核对谱面、采音时间及 `planning-harness.json` 的缓存命中、规则评估和 tick 数。GitHub 的 CPU CI 不使用机器相关的绝对耗时阈值。

`work/test_planning_harness.py` 验证掩码事务、跨段 Hold、作用域、预算、管道超时、组成参考传递及渲染一致性。`work/test_mct_static_masks.py` 将 CPU/CUDA 谓词计数对照原版静态检查，覆盖边界、补齐和分块。`work/test_mct_harness_state.py` 将增量结果逐项对照原版从头检查，覆盖分支回退、WiFi、Touch Hold、多 Track、BPM 变化和小数偏移。测试使用合成谱面，不携带歌曲或配置库。

## 本地 CUDA 动态判定实验

在相同的 Daydream 设置下，CPU 批次可用 `--prefix-workers 4`、`8` 或 `12` 进行对照，自动值上限仍为 4。设置 `MCT_DYNAMIC_GPU=1` 并使用 `--device cuda` 启用实验后端。CuPy 在同一批 GPU 调用内处理多个候选的触点合并、触板覆盖和手数。MaiMuriDX 在 CPU 上继续生成原始动作、推进音符状态并报告违规。接近浮点阈值的帧使用 CPU 判定。独立的发布验收保持原流程。

另设 `MCT_DYNAMIC_GPU_AUDIT=1` 可逐候选用未经加速的原版 tick 复算，检查违规类型、发生时间、物件和来源以及提交快照。影子复算会增加耗时，性能对照时只启用 `MCT_DYNAMIC_GPU`。结果写入 `planning-harness.json` 的 `dynamic_backend` 和 `incremental_state`，记录候选数、批次数、临界帧数和各阶段耗时。

设置 `MCT_DYNAMIC_GPU=full` 可在同一实验中把音符状态推进也交给 CUDA。各候选并行运行，候选内部按 MaiMuriDX 的 tick 顺序处理触板事件。CPU 负责原生解析、动作轨迹采样、重建快照和违规报告。触点距离接近浮点阈值时，该候选回退到原生回放。独立整谱验收仍使用原版 MaiMuriDX。

完整回放为每个候选分配一个 warp。线程并行计算当帧的触板来源和抬手状态，主线程按 MaiMuriDX 顺序消费按下事件，再由各线程更新独立音符及其子状态。触点内核先提交，在它执行期间主机打包音符和稀疏事件。两个内核使用同一 CUDA 流，批末统一回读。候选回放完成后直接裁剪私有状态并移交快照，分叉时继续复制父快照。

`gpu_cpu_profile_seconds` 分别记录前缀分叉、原生动作准备、轨迹组装、输入打包、违规生成和快照重建。`gpu_contacts_kernel_seconds` 与 `gpu_note_kernel_seconds` 单独记录 CUDA event 耗时。`gpu_transfer_kernel_seconds` 是设备批次墙钟时间，包含并行的主机打包。`gpu_device_outside_pack_seconds` 排除该打包窗口。`gpu_overlap_completed_batches` 统计打包前触点内核未完成、打包后已完成的批次。
