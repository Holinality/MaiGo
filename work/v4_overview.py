"""Do not label the released MLP baseline as a pretrained Transformer."""
import json
from pathlib import Path

def overview(base):
    root=Path(base).parent
    if not (root/'models/baseline/planner.json').is_file():
        from transformer_overview import overview as original
        return original(base)
    info=json.loads((root/'models/baseline/planner.json').read_text(encoding='utf-8'))
    return dict(model=dict(name='V4 配置规划器 · 基线',architecture=info['architecture'],parameters=info['parameters'],
        input_features=246,hidden_width=256,plan_outputs=16,risk_inputs=28,risk_hidden='96 / 64',precision='FP32 / 按硬件检测',
        checkpoint=str(root/'models/baseline/planner.pt'),profile='音频条件 MLP + 配置检索 + 独立规则验收',
        generation_note='此发布版只包含配置规划器基线，不含 Transformer 权重，不自由生成字符谱面。'),data=dict(splits={}))
