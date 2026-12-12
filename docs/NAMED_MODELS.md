# 命名模型与验证

模型名称与应用版本、网络架构和缓存版本分别记录。首个名称为 **Anon**，同一模型可以有多个修订号，例如 `Anon / first`。不同名称以后可以使用不同的训练方案；名称本身不代表质量等级。

## 当前附带什么

源码仓库附带配置规划器基线及其配置库清单。Anon 的训练权重不在源码中，也不会把尚未完成验证的候选显示成默认基准。普通训练、微调和断点续训仍从训练工作台操作。

检查点的 `model_name`、`model_family`、`model_revision` 保存模型身份。命名模型注册表位于本机 `models/registry.json`，该文件不应随源码提交。GUI 会显示候选、已验证及默认状态，并保留用户主动选择的检查点。

## 注册与设为默认

命名与默认切换由 `work/model_registry.py` 提供 Python 接口。下面命令从项目根目录运行，只注册本机已有权重，不切换默认。

```powershell
.\.venv\Scripts\python.exe -c "import sys; from pathlib import Path; sys.path.insert(0,'work'); from model_registry import register_candidate; register_candidate(Path.cwd(),'Anon',Path('output-mct-v4/my-job/checkpoint.pt'),model_family='Anon',revision='first')"
```

将示例中的任务与权重路径换成实际文件。每个名称与修订号绑定一份权重摘要；权重改变时须使用新修订号，不能覆盖原版本冒充同一模型。

设为默认之前，需要同时完成两类评测。

1. **独立留出集。** 旧、新权重使用相同的完整数据、统计目标、音频策略和批次布局。按歌曲与音频摘要核对分组隔离，记录配置、采音、主副歌差值、手顺和多样性。组合误差须至少改善 1%，关键项不能明显退化。部分窗口诊断不能用于提升默认模型。
2. **实际生成对照。** 至少六首未参与训练的歌曲，覆盖标准谱、DX 谱、Audio 和 Fit。旧、新模型使用相同歌曲、种子与参数，全部输出须有独立整谱检查和内容绑定的发布回执，再核对评分和手顺等明细。

`work/baseline_evaluation.py` 执行留出集评测，`work/train_named_baseline.py --job <任务目录>` 串联已经准备好的 Anon 微调任务与对照。后者是高级入口，需要任务配置、基准计划和生成用例清单，不能直接把普通训练目录当成已准备好的命名基准任务。

完整比较报告的 schema 为 `maigo-baseline-comparison-1`。`promote(root,'Anon',report_path,revision='first')` 会核对候选、初始模型、旧基准和报告的摘要，以及两类评测是否通过，再原子切换默认项。旁车文件自行写入 `is_default` 不会获得默认资格。

`rollback(root)` 可恢复上一个已验证的命名默认模型。第一次命名模型切换前的回退目标是配置规划器。已有权重和配置库会保留。

自动分数与合法性检查只能作为发布门槛，不能代替人工预览、听感判断和试玩。
