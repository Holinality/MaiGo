"""V5 UI metadata. Never fill missing fields with legacy model statistics."""
import json
from checkpoint_store import records
from core_version import CORE_VERSION
TRANSFORMER_SCHEMA='mct-context-event-transformer-0.4.3-multiscale'
LEGACY_TRANSFORMER_SCHEMA='mct-context-event-transformer-0.4.1-semantic'

def read(path):
    try:return json.loads(path.read_text(encoding='utf-8'))
    except (OSError,ValueError):return {}

def overview(base):
    candidates=[]
    for folder in base.iterdir():
        if folder.is_dir():
            candidates.extend((item,folder) for item in records(folder)
                              if item.get('schema') in (TRANSFORMER_SCHEMA,LEGACY_TRANSFORMER_SCHEMA))
    selected=max(candidates,key=lambda pair:(pair[0].get('schema')==TRANSFORMER_SCHEMA,
                                              pair[0].get('updates',0),pair[0].get('saved_at',0))) if candidates else None
    record,file=(selected[0],selected[1]) if selected else ({},None)
    metadata=read(file/'metadata.json') if file else {}
    progress=read(file/'progress.json') if file else {}
    config=metadata.get('model_config',{})
    version='0.4.3 多尺度' if record.get('schema')==TRANSFORMER_SCHEMA else '0.4.1 旧权重' if record else '0.4.3 待训练'
    model=dict(name=f'MCT {version}上下文 Transformer',d_model=384,nhead=8,encoder_layers=3,
               decoder_layers=8,dim_ff=1536,**{})
    model.update(config)
    model.update(parameters=metadata.get('parameters'),
                 precision='BF16 / FP16 AMP',profile='真实歌曲结构监督 · 尚未验收生成' if record else '0.4.3 尚无训练权重',
                 checkpoint=record.get('path',''),
                 generation_note=f'{CORE_VERSION} Transformer 已与官谱连续配置规划器联合接入 Audio / Fit；逐谱严格验收，不再自由字符续写。')
    return dict(model=model,data=dict(splits=dict(train=progress.get('train_samples'),
                                                 validation=progress.get('validation_samples'))))
