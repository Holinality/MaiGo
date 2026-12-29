# AnonSong v1 全曲规划模型

此版本为 MaiGo 0.6.1 的 DX 候选模型，支持难度槽 2 至 6。选择主界面中的双流 Transformer 生成引擎，再选 AnonSong。旧版检查点继续使用原推理路径。使用新代码后若旧进程仍未显示该项，请重新打开 MaiGo。

## 模型怎样工作

- 冻结原生音频和 MERT 的小节编码器、手顺解码器等已有参数。训练数据每份谱面只读取一次小节序列，整首歌作为一个样本，不把同一份规划目标重复分给每个局部切片。
- 新分支有 690,748 个可训练参数，输入为两路冻结特征、112 维小节音频、按十六分拍汇总的起音强度等 48 维描述、定数、难度、速度和全曲位置。源谱的按键不进入该分支。Fit 用原谱时钟。训练缓存只提供小节起止时间，小节内部等分近似在变速小节可能出现偏差。Fit 推理额外使用完整变速表。
- 全曲注意力结合局部卷积、声学段落汇总、段内相对进度和远距离呼应。相同声学角色连续出现时会并段。模型训练时从谱面学习段内与跨段变化，并从较远处小节的配置和节奏相似度获得辅助监督。推理只由音频和难度预测，无需先给出已写好的前一句。
- 模型同时预测 12 维配置和 16 格节奏分布。按同一目标对比局部误差、段落平均、1 / 2 / 4 小节变化、节奏交叉熵和呼应关系。按验证集总损失选择权重，测试集不参与选轮次。归一化只用训练集。缓存按音频摘要隔离，并保留来源目录的难度标签。
- 生成日志应出现 `transformer_song_plan` 和 `passes=1`。整曲规划推理没有 12 秒预测拼接。后续听谱提示、配置库检索、手顺搜索和验谱依旧生效。模型只改变规划分支，真实操作的舒适度仍需试玩确认。

## 训练与复现

以下示例从完整的本地 MERT 训练快照开始。保留同名 JSON、原 DX 缓存和定数审核快照。请在项目根目录使用 MaiGo 的 Python 环境，调整示例里的文件路径。该流程独立于常规训练的 active.json。为防止误覆盖，每次训练、对照和模型导出使用新目录或新名称。

```powershell
$base = 'path/to/checkpoint-original.pt'
$cache = 'path/to/cache'
$audit = 'path/to/source-audit.json'
python work/prepare_song_features.py --base $base --cache $cache --audit $audit --out trial/features.pt
python work/train_song_planner.py --features trial/features.pt --out trial/fold --epochs 18 --patience 4 --batch-size 32 --lr 0.0005 --seed 42
python work/song_plan_baseline.py --base $base --cache $cache --audit $audit --out trial/baseline
python work/evaluate_song_planner.py --features trial/features.pt --head trial/fold/best.pt --baseline trial/baseline --split validation --out trial/validation.json
python work/evaluate_song_planner.py --features trial/features.pt --head trial/fold/best.pt --baseline trial/baseline --split test --out trial/test.json
python work/song_window_probe.py --features trial/features.pt --head trial/fold/best.pt --cache $cache --baseline trial/baseline --out trial/boundaries.json
python work/song_checkpoint.py --base $base --head trial/fold/best.pt --out models/AnonSong-v1/checkpoint-AnonSong-v1.pt
```

导出的 .pt 同时包含冻结底座和新分支，仍依赖 MaiGo 的配置库、音频分析工具和 MERT 环境。保留配套 .json。该文件用于生成，不包含优化器或随机数状态，不能用作旧训练器的续训点。重新训练全曲分支使用上面的独立入口。单独运行旧的事件解码入口不会读取全曲规划头，请从主界面或 generate_mct_v4.py 生成。

在另一台安装相同代码的电脑上，先将权重和 JSON 放在 models/AnonSong-v1，再从项目根目录注册候选。注册不会替换已验证的默认模型或继承底座的生成许可。

```powershell
python -c "import sys; sys.path.insert(0,'work'); from model_registry import register_candidate; register_candidate('.', 'AnonSong', 'models/AnonSong-v1/checkpoint-AnonSong-v1.pt', revision='v1')"
```

## 评估说明

`metrics` 表保留旧模型原始输出，`range_matched` 对旧模型应用与新模型相同的非负、比例和物件数范围。主要结论采用后一种。测试只在固定时钟下读取两个模型的神经网络输出，双方都关闭参考谱片段、历史谱面和编辑提示。每首歌权重相同。节奏只评价有起键的有效小节。配置变化误差用相邻预测差与原谱对应差的绝对误差，分段取连续有效的相同声学角色。不能从离线误差直接推导出实机手感、导出通过率或玩家喜好。
