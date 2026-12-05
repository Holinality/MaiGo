"""Read editable whole-song section labels without importing UI dependencies."""
import csv
import hashlib
import json
import math
from pathlib import Path

LABELS={'unknown','start','end','intro','outro','break','bridge','inst','solo','verse','chorus'}
ALIASES={'主歌':'verse','副歌':'chorus','前奏':'intro','尾奏':'outro','间奏':'inst',
         '桥段':'bridge','独奏':'solo','休止':'break','乐器':'inst'}
SIDECAR = 'mct_sections.json'


def adjacent(path):
    label = Path(path).parent / SIDECAR
    return label if label.is_file() else None


def snapshot(charts):
    """Freeze explicit per-song labels when creating the training job."""
    result = {}
    for chart in dict.fromkeys(Path(row['chart']).resolve() for row in charts):
        path = adjacent(chart)
        if path is None:
            continue
        try:
            raw = path.read_bytes()
            segments = normalize(json.loads(raw.decode('utf-8-sig')), math.inf)
        except (UnicodeError, ValueError) as exc:
            raise ValueError(f'{path} 的段落标注无效：{exc}') from exc
        result[str(chart).casefold()] = dict(sha256=hashlib.sha256(raw).hexdigest(), segments=segments)
    return result


def normalize(items,duration):
    if isinstance(items,dict):items=items.get('segments')
    if not isinstance(items,list) or not items:raise ValueError('段落标注必须包含非空 segments 列表')
    result=[]
    for index,item in enumerate(items,1):
        if not isinstance(item,dict):
            raise ValueError(f'第 {index} 段必须包含起点、终点和标签')
        try:
            start=float(item.get('start_seconds',item.get('start')))
            end=float(item.get('end_seconds',item.get('end')))
            label=ALIASES.get(str(item['label']).strip(),str(item['label']).strip().lower())
        except (KeyError,TypeError,ValueError) as exc:
            raise ValueError(f'第 {index} 段缺少起点、终点或标签') from exc
        if not math.isfinite(start) or not math.isfinite(end) or not 0<=start<end<=duration+.1:
            raise ValueError(f'第 {index} 段时间超出音频或非递增')
        if label not in LABELS:raise ValueError(f'第 {index} 段标签不支持：{label}')
        result.append(dict(start_seconds=start,end_seconds=end,label=label))
    result.sort(key=lambda item:item['start_seconds'])
    if any(left['end_seconds']>right['start_seconds']+1e-6 for left,right in zip(result,result[1:])):
        raise ValueError('段落标注有重叠')
    return result


def load(path,duration):
    path=Path(path);suffix=path.suffix.lower()
    if suffix=='.json':return normalize(json.loads(path.read_text(encoding='utf-8-sig')),duration)
    if suffix not in ('.csv','.lab'):
        raise ValueError('段落标注只支持 JSON、CSV 或 Sonic Visualiser/Sonic Annotator 的 LAB')
    rows=list(csv.reader(path.read_text(encoding='utf-8-sig').splitlines(),delimiter='\t' if suffix=='.lab' else ','))
    if not rows:raise ValueError('段落标注文件为空')
    header=[value.strip().lower() for value in rows[0]]
    if any(value in header for value in ('start','start_seconds','time')):
        positions={name:index for index,name in enumerate(header)}
        start_key=next((key for key in ('start_seconds','start','time') if key in positions),None)
        end_key=next((key for key in ('end_seconds','end') if key in positions),None)
        duration_key=next((key for key in ('duration','length') if key in positions),None)
        label_key=next((key for key in ('label','name') if key in positions),None)
        if not start_key or not label_key or not (end_key or duration_key):
            raise ValueError('CSV/LAB 表头需要 start、end（或 duration）、label')
        items=[]
        for row in rows[1:]:
            if not row:continue
            start=float(row[positions[start_key]])
            end=float(row[positions[end_key]]) if end_key else start+float(row[positions[duration_key]])
            items.append(dict(start=start,end=end,label=row[positions[label_key]]))
    else:
        items=[dict(start=row[0],end=row[1],label=row[2]) for row in rows if len(row)>=3]
    return normalize(items,duration)
