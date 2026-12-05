"""Optional independent chart annotations, bound to preprocessed chart content."""
import hashlib
import json
import math
from pathlib import Path
from chart_schema_v2 import read_text

def apply_source_quality(report,source):
    from section_labels_v043 import snapshot
    annotated = snapshot(report['charts'])
    if annotated:
        report['section_annotations'] = annotated
    annotation=Path(source)/'mct_quality.json'
    if not annotation.is_file():return report
    data=json.loads(annotation.read_text(encoding='utf-8'))
    if data.get('schema')!='mct-quality-v1' or not isinstance(data.get('charts'),list):
        raise ValueError('mct_quality.json 格式无效')
    indexed={(str(Path(r['chart']).resolve()).casefold(),r['difficulty']):r for r in report['charts']}
    seen=set()
    for label in data['charts']:
        path=Path(label['chart']);path=(Path(source)/path).resolve() if not path.is_absolute() else path.resolve()
        key=(str(path).casefold(),label['difficulty'])
        if key in seen or key not in indexed:raise ValueError('质量标注重复或不属于当前训练集：'+str(path))
        seen.add(key)
        weight=label['weight']
        if isinstance(weight,bool) or not isinstance(weight,(int,float)) or not math.isfinite(weight) or not 0<=weight<=4:
            raise ValueError('质量权重必须在 0 到 4 之间')
        digest=hashlib.sha256((str(path)+str(label['difficulty'])+read_text(path)).encode('utf-8')).hexdigest()
        if digest!=label.get('cache_plan_sha256'):raise ValueError('质量标注已过期：'+str(path))
        indexed[key]['quality_weight']=float(weight)
    if not any(r.get('quality_weight',1)>0 and r['status'] in ('verified','weak') for r in report['charts']):
        raise ValueError('质量标注排除了所有可训练谱面')
    report['quality_annotations']=dict(path=str(annotation),sha256=hashlib.sha256(annotation.read_bytes()).hexdigest(),charts=len(seen))
    return report
