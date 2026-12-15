"""Look up completed local analyses by content, without running a chart model."""
from pathlib import Path
import json
import math

from generation_permits import sha256
from music_guidance import load_guidance
from section_labels_v043 import adjacent


def _local_file(path):
    if not path:
        raise ValueError('请先选择本地文件')
    path = Path(path).expanduser()
    if str(path.absolute()).startswith(('\\\\','//')) or not path.is_file():
        raise ValueError('请检查选择的本地音频或谱面文件')
    return path.resolve()


def analysis_key(values):
    audio = _local_file(values['audio'])
    mode = values['mode']
    key = dict(audio=sha256(audio),mode=mode,level=float(values['level']))
    if mode == 'fit':
        key.update(source=sha256(_local_file(values['source'])),difficulty=int(values['difficulty']))
    elif mode == 'audio':
        key.update(bpm=float(values.get('bpm') or 0))
        if values.get('offset') not in (None,''):
            key['offset'] = float(values['offset'])
    else:
        raise ValueError('请选择 Fit 或 Audio')
    sections = values.get('sections') or adjacent(audio)
    # Even ordinary analyses expose gesture targets adjusted by these edits.
    key['guidance'] = load_guidance(key['audio'])
    if values.get('use_dual'):
        from music_fusion import POLICY
        ck = _local_file(values['checkpoint'])
        stat = ck.stat()
        # Separate identical snapshot names in different training runs without
        # hashing hundreds of MB on each open or storing the full local path.
        key.update(checkpoint=ck.name,bytes=stat.st_size,modified=stat.st_mtime_ns,
                   file_id=f'{stat.st_dev}:{stat.st_ino}',
                   chart_type=values.get('chart_type','dx'),difficulty=int(values['difficulty']),
                   fusion=POLICY)
    elif values.get('mert'):
        key['mert'] = True
    if sections:
        key['sections'] = sha256(_local_file(sections))
    return key


def _valid_model(model,policy):
    if not isinstance(model,dict) or model.get('policy')!=policy:
        return False
    if type(model.get('updates')) is not int or model['updates']<0:
        return False
    bars = model.get('bars')
    if not isinstance(bars,list) or not bars:
        return False
    for bar in bars:
        meter,plan,rhythm = bar['meter'],bar['plan'],bar['rhythm']
        if not all(isinstance(values,list) and len(values)==width and all(map(math.isfinite,values))
                   for values,width in ((meter,17),(plan,12),(rhythm,16))):
            return False
        # The final bar may have zero-width padding after its last real grid cell.
        if (bar['start']!=meter[0] or bar['end']!=meter[-1] or meter[0]>=meter[-1]
                or any(a>b for a,b in zip(meter,meter[1:]))
                or min(rhythm)<0 or not math.isclose(sum(rhythm),1.,abs_tol=1.e-5)):
            return False
    return True


def _matches(data,key):
    """Reject malformed cached fields before creating any Qt widgets."""
    try:
        return _check_report(data,key)
    except (ValueError,TypeError,KeyError,AttributeError,OverflowError):
        return False


def _check_report(data,key):
    if not isinstance(data,dict) or data.get('policy')!='audio-events-v1':
        return False
    if data.get('audio_sha256')!=key['audio'] or data.get('mode')!=key['mode']:
        return False
    if data.get('guidance',[])!=key['guidance']:
        return False
    if 'checkpoint' in key:
        if not _valid_model(data.get('dual_stream'),key['fusion']):
            return False
    elif data.get('dual_stream') is not None:
        return False
    if data.get('analysis_key') is not None:
        if not isinstance(data['analysis_key'],dict) or {'guidance':[],**data['analysis_key']}!=key:
            return False
    else:
        # Older Fit reports lack the level field. Only reuse an unchanged
        # source clock when the report's fast-note flags match this level.
        if ('sections' in key or 'checkpoint' in key or 'mert' in key or key['guidance'] or key['mode']!='fit'
                or data.get('structure_source') in ('provided_section_annotation','adjacent_section_annotation')):
            return False
        from tempo_playability import recovery_seconds
        from itertools import pairwise
        limit = recovery_seconds(key['level']) + 1.e-6
        hits = data['anchors']
        rapid = set()
        for i,(a,b) in enumerate(pairwise(hits)):
            if b['seconds']-a['seconds']<=limit:
                rapid.update((i,i+1))
        if any(bool(p['rapid'])!=(i in rapid) for i,p in enumerate(hits)):
            return False
    timing = data.get('timing',{})
    if not math.isfinite(timing.get('bpm',0)) or not isinstance(timing.get('fit_input',{}),dict):
        return False
    if key['mode']=='fit':
        origin = data['timing']['fit_input']
        if (origin['source_sha256']!=key['source'] or origin['difficulty']!=key['difficulty']
                or origin['offset_delta']!=0 or len(data['anchors'])!=origin['attacks']
                or not isinstance(origin.get('title',''),str)):
            return False
    duration = data['seconds']
    if not math.isfinite(duration) or not 0<duration<=86400:
        return False
    if not all(isinstance(data[name],list) for name in ('anchors','landmarks','sections','groups')):
        return False
    for section in data['sections']:
        a,b = section['start_seconds'],section['end_seconds']
        if not (isinstance(section['label'],str) and math.isfinite(a) and math.isfinite(b) and a<b):
            return False
    for group in data['groups']:
        times = group['seconds']
        if not (isinstance(group['kind'],str) and isinstance(times,list) and times and all(map(math.isfinite,times))):
            return False
    for a,b in data.get('rests',[]):
        if not (math.isfinite(a) and math.isfinite(b) and a<b):
            return False
    for name in ('anchors','landmarks'):
        for p in data[name]:
            if not (math.isfinite(p['seconds']) and 0<=p['strength']<=1
                    and isinstance(p['tags'],list) and all(isinstance(t,str) for t in p['tags'])
                    and all(p.get(k) is None or isinstance(p[k],str) for k in ('section','group'))
                    and all(math.isfinite(p.get(k,0)) for k in ('target','drum','sustain'))):
                return False
    return True


def find_report(values,root,latest=None):
    """Never open audio paths taken from reports. Play the selected local file."""
    key = analysis_key(values)
    audio = _local_file(values['audio'])
    paths = []
    if latest:
        paths.append(Path(latest).with_suffix('.json'))
    folders = {Path(root)/'output-mct-v4'/'music-labels'}
    if values.get('output'):
        folders.add(Path(values['output']))
    for folder in folders:
        if folder.is_dir():
            paths.extend(sorted(folder.glob('labels-*/music-labels.json'),reverse=True)[:24])
    paths.append(audio.parent/'music-labels.json')
    for path in dict.fromkeys(paths):
        try:
            if path.stat().st_size > 32*1024*1024:
                continue
            data = json.loads(path.read_bytes())
            if _matches(data,key):
                return path,data
        except (OSError,ValueError,RecursionError):
            continue
    return None
