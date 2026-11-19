"""Port of Studio's game-era rules for MCT's parsed Simai objects."""
from __future__ import annotations

from functools import lru_cache
import re

from chart_schema_v2 import discover_difficulties, field
from chart_schema_v3 import parse_chart, parse_object
from version_semantics import (
    DX_VERSION,
    FESTIVAL_VERSION,
    break_slide_track_enabled,
    multiple_slide_enabled,
    sanitize_slide_head_modifiers,
    slide_route_allowed,
    touch_hold_sensor_allowed,
    touch_sensor_allowed,
)

GAME_VERSIONS = (
    'maimai', 'maimai PLUS', 'GreeN', 'GreeN PLUS', 'ORANGE', 'ORANGE PLUS',
    'PiNK', 'PiNK PLUS', 'MURASAKi', 'MURASAKi PLUS', 'MiLK', 'MiLK PLUS',
    'FiNALE', 'でらっくす', 'でらっくす PLUS', 'Splash', 'Splash PLUS',
    'UNiVERSE', 'UNiVERSE PLUS', 'FESTiVAL', 'FESTiVAL PLUS',
    'BUDDiES', 'BUDDiES PLUS', 'PRiSM', 'PRiSM PLUS', 'CiRCLE', 'CiRCLE PLUS',
)
VERSION_NAMES = {name.casefold(): i for i, name in enumerate(GAME_VERSIONS)}
POLICY = 'studio-game-version-rules-v1'


def parse_game_version(value):
    key = str(value).strip().casefold()
    if key in VERSION_NAMES:
        return VERSION_NAMES[key]
    if key.isascii() and key.isdecimal() and 0 <= int(key) < len(GAME_VERSIONS):
        return int(key)
    raise ValueError(f'未知游戏版本 {value!r}；请输入版本名或 0–{len(GAME_VERSIONS)-1} 的编号')


def validate_version_type(version, chart_type):
    if version is not None and version < DX_VERSION and chart_type == 'dx':
        raise ValueError(f'{GAME_VERSIONS[version]} 不支持 DX；请选择标准谱')


@lru_cache(maxsize=65536)
def version_violation(token, bpm, version):
    """Return the first hard compatibility reason for this unchanged object."""
    obj = parse_object(token, bpm)
    kind = obj['kind']
    if kind in ('touch', 'touch_hold'):
        sensor = obj['text'].split('[', 1)[0].rstrip('bxfh')
        if not touch_sensor_allowed(version, sensor):
            return f'Touch 位置 {sensor} 不受支持'
        if kind == 'touch_hold' and not touch_hold_sensor_allowed(version, sensor):
            return f'Touch Hold 位置 {sensor} 不受支持'
        return None
    if kind == 'slide':
        flags = int(obj['head_break']) | (2 * int(obj['head_ex']))
        if sanitize_slide_head_modifiers(version, flags) != flags:
            return '星头 EX／Break 组合不受支持'
        if len(obj['branches']) > 1 and not multiple_slide_enabled(version):
            return '同头多轨不受支持'
        for branch in obj['branches']:
            route = ''.join(seg['shape'] + (str(seg['via']) if seg['via'] else '') + str(seg['end'])
                            for seg in branch['segments'])
            if not slide_route_allowed(version, obj['head'] - 1, route):
                return f'Slide 路线 {route} 不受支持'
            if branch['break_slide'] and not break_slide_track_enabled(version):
                return '轨道 Break 不受支持'
        return None
    modifiers = obj['text'].split('[', 1)[0]
    if version < DX_VERSION and 'x' in modifiers:
        return 'EX 不受支持'
    if kind == 'hold' and version < FESTIVAL_VERSION and 'b' in modifiers:
        return 'Break Hold 不受支持'
    return None


def phrase_supported(events, version):
    return all(version_violation(token, event['bpm'], version) is None
               for event in events for token in event['objects'])


def verify_chart_version(text, difficulty, version):
    """Audit all nonempty slots because the Simai version fields are file-wide."""
    version = parse_game_version(version)
    for key,value in (('versionid',str(version)),('version',GAME_VERSIONS[version])):
        if len(re.findall(rf'(?m)^&{key}=',text)) != 1 or field(text,key) != value:
            raise ValueError('导出的游戏版本字段与所选版本不一致或重复')
    slots = sorted({difficulty,*discover_difficulties(text)})
    for slot in slots:
        for cell in parse_chart(text,slot):
            for obj in cell['objects']:
                reason = version_violation(obj['text'], cell['bpm'], version)
                if reason:
                    raise ValueError(f'{GAME_VERSIONS[version]} 不兼容：难度槽 {slot}，'
                                     f'第 {cell["beat"]} 拍 {obj["text"]}，{reason}')
    return {'policy': POLICY, 'id': version, 'name': GAME_VERSIONS[version], 'slots': slots}
