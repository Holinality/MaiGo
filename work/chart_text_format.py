"""Deterministic musical-bar layout, with a lossless timing/object contract."""
from collections import defaultdict
from fractions import Fraction
from math import lcm
import re
from chart_schema_v3 import parse_chart

FORMAT_VERSION='musical-bars-utf8-v1'
AUDIO_BAR_FORMAT_VERSION='constant-bpm-bar-grid-utf8-v1'


def signature(cells):
    return [(c['start'],c['end'],c['beat'],c['end_beat'],c['bpm'],c['objects']) for c in cells]


def _replace_body(text,difficulty,lines):
    body='\n'+'\n'.join(lines)+'\nE\n'
    pattern=rf'(?ms)(^&inote_{difficulty}=)([^&]*)(?=^&|\Z)'
    result,count=re.subn(pattern,lambda match:match[1]+body,text,count=1)
    if count!=1:raise ValueError('无法定位要整理的谱面难度')
    return result


def _general_layout(text,difficulty,cells,width):
    first=cells[0]
    prefix=re.match(r'^(?:(?:\([^)]*\))|(?:\{[^}]*\}))*',first['text'])[0]
    controls=first['controls']+prefix
    bpm=re.findall(r'\([^)]*\)',controls)[-1]
    division=re.findall(r'\{[^}]*\}',controls)[-1]
    active={'(':bpm,'{':division}
    lines=[bpm+division];line='    ';bar=0
    for index,cell in enumerate(cells):
        token=cell['text'][len(prefix):] if index==0 else cell['text']
        control_prefix=re.match(r'^(?:(?:\([^)]*\))|(?:\{[^}]*\}))*',token)[0]
        changes=[]
        for control in re.findall(r'\([^)]*\)|\{[^}]*\}',control_prefix):
            if active[control[0]]!=control:
                changes.append(control);active[control[0]]=control
        token=''.join(changes)+token[len(control_prefix):]
        if len(line)+len(token)>width and line.strip():
            lines.append(line.rstrip());line='        '
        line+=token
        end_bar=int(Fraction(cell['end_beat'])//4)
        if end_bar>bar:
            lines.append(line.rstrip());line='    '
            if end_bar//4>bar//4:lines.append('')
            bar=end_bar
    if line.strip():lines.append(line.rstrip())
    while lines and not lines[-1]:lines.pop()
    result=_replace_body(text,difficulty,lines)
    if signature(parse_chart(result,difficulty))!=signature(cells):
        raise ValueError('谱面整理改变音符或时值，拒绝导出')
    return result


def _bar_grid_lines(cells):
    # A local tempo override can encode a gap that the ordinary audio grid
    # cannot express compactly, so use the existing layout for such charts.
    first=cells[0]
    if any(c['bpm']!=first['bpm'] for c in cells):
        return None
    tempo=re.findall(r'\([^)]*\)',first['controls']+first['text'])[-1]
    end=Fraction(cells[-1]['end_beat'])
    events=defaultdict(list)
    for cell in cells:
        if cell['objects']:
            beat=Fraction(cell['beat'])
            bar=beat//4
            events[bar].append(((beat-bar*4)/4,'/'.join(o['text'] for o in cell['objects'])))
    lines=[tempo]
    previous_division=None
    for bar in range(-(-end//4)):
        if bar and bar%4==0:
            lines.append('')
        stop=Fraction(min(end,(bar+1)*4)-bar*4)/4
        local=events.get(bar,())
        division=lcm(stop.denominator,*(beat.denominator for beat,_ in local))
        if division>96:
            return None
        slots=['']*int(stop*division)
        for beat,token in local:
            slots[int(beat*division)]=token
        start='    '
        if division!=previous_division:
            marker=f'{{{division}}}'
            if previous_division is None:
                lines[0]+=marker
            else:
                start+=marker
            previous_division=division
        lines.append(start+','.join(slots)+',')
    return lines


def event_signature(cells):
    """Ignore empty-cell partitioning and retain every attack and the end."""
    return ([(c['start'],c['beat'],c['bpm'],c['objects']) for c in cells if c['objects']],
            cells[-1]['end'],cells[-1]['end_beat'])


def format_chart(text,difficulty,width=112,*,audio_bar_grid=False):
    cells=parse_chart(text,difficulty)
    if audio_bar_grid:
        lines=_bar_grid_lines(cells)
        if lines is not None:
            result=_replace_body(text,difficulty,lines)
            if event_signature(parse_chart(result,difficulty))==event_signature(cells):
                return result,AUDIO_BAR_FORMAT_VERSION
    return _general_layout(text,difficulty,cells,width),FORMAT_VERSION


def format_checked_chart(text,difficulty,width=112):
    return format_chart(text,difficulty,width)[0]


def cell_indices_at_positions(text,difficulty,coordinates):
    """Match the checker's raw inote coordinates, including indentation."""
    match=re.search(rf'(?ms)^&inote_{difficulty}=([^&]*)(?=^&|\Z)',text)
    if not match:return set()
    body=match[1];lines=body.splitlines(keepends=True);starts=[];position=0
    for line in lines:starts.append(position);position+=len(line)
    offsets=[starts[line-1]+column-1 for line,column in coordinates
             if 1<=line<=len(lines) and 1<=column<=len(lines[line-1])]
    masked=re.sub(r'\|\|[^\r\n]*',lambda m:' '*len(m[0]),body)
    cursor=0;selected=set()
    for index,comma in enumerate(re.finditer(',',masked)):
        if any(cursor<=offset<comma.end() for offset in offsets):selected.add(index)
        cursor=comma.end()
    return selected
