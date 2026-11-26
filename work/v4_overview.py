"""Do not label the released MLP baseline as a pretrained Transformer."""
import json
from pathlib import Path
from core_version import CORE_VERSION

def overview(base):
    root=Path(base).parent
    metadata=root/'models/baseline/planner.json'
    if metadata.is_file():
        info=json.loads(metadata.read_text(encoding='utf-8'))
        checkpoint=root/'models/baseline/planner.pt'
        parameters=info.get('parameters')
        architecture=info.get('architecture','audio-conditioned MLP phrase planner')
    else:
        ready_files=sorted(Path(base).glob('*/ready.json'),key=lambda p:p.stat().st_mtime,reverse=True)
        ready={};checkpoint=None
        for candidate in ready_files:
            try:value=json.loads(candidate.read_text(encoding='utf-8'))
            except (OSError,ValueError):continue
            path=Path(value.get('checkpoint',''))
            if value.get('trained') and path.is_file():
                ready=value;checkpoint=path;break
        parameters=ready.get('parameters')
        architecture='audio-conditioned MLP phrase planner + learned risk gate'
    return dict(model=dict(name=f'{CORE_VERSION} 配置规划器 · 基线',architecture=architecture,parameters=parameters,
        input_features=246,hidden_width=256,plan_outputs=16,risk_inputs=28,risk_hidden='96 / 64',precision='FP32 / 按硬件检测',
        checkpoint=str(checkpoint) if checkpoint else '',profile='音频条件 MLP + 配置检索 + 独立规则验收',
        generation_note='仅列出实际存在且可运行的模型；没有 Transformer 检查点时不显示该引擎。'),data=dict(splits={}))
