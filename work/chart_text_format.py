"""Deterministic musical-bar layout, with a lossless timing/object contract."""
from fractions import Fraction
import re
from chart_schema_v3 import parse_chart

FORMAT_VERSION='musical-bars-utf8-v1'


def signature(cells):
    return [(c['start'],c['end'],c['beat'],c['end_beat'],c['bpm'],c['objects']) for c in cells]


def format_checked_chart(text,difficulty,width=112):
    cells=parse_chart(text,difficulty)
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
    body='\n'+'\n'.join(lines)+'\nE\n'
    pattern=rf'(?ms)(^&inote_{difficulty}=)([^&]*)(?=^&|\Z)'
    result,count=re.subn(pattern,lambda match:match[1]+body,text,count=1)
    if count!=1:raise ValueError('无法定位要整理的谱面难度')
    if signature(parse_chart(result,difficulty))!=signature(cells):
        raise ValueError('谱面整理改变音符或时值，拒绝导出')
    return result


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
