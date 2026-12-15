"""Structured Simai normalization and lossless syntax tokens for NEW training.

No v2 slot/duration quantization. Stars without heads and cosmetic star flags
are deliberately excluded. Original files are never rewritten.
"""
from fractions import Fraction
import re
from chart_schema_v2 import chart_body, field, short_arc_shape, note_timing
from generation_contracts import slide_routes
from chart_schema_v2 import SHAPES

SCHEMA = 'simai-musical-v3.5'
ALPHABET = '0123456789ABCDEFG<>-pqvVwszbhxf[]():#.*{},/'
PAD, BOS, EOS = 0, 1, 2
VOCAB_SIZE = len(ALPHABET) + 3
TOKEN_BY_CHAR = {char: index + 3 for index, char in enumerate(ALPHABET)}
SHAPE_INDEX = {shape: index for index, shape in enumerate(SHAPES)}
_SLIDE_ROUTES = frozenset(slide_routes())

class ExcludedSyntax(ValueError):
    pass

def encode(text):
    try:
        return [TOKEN_BY_CHAR[c] for c in text] + [EOS]
    except KeyError as exc:
        raise ValueError(f'{exc.args[0]!r} is not in ALPHABET') from None

def decode(ids):
    chars = []
    for token in ids:
        if token == EOS:
            break
        if not 3 <= token < VOCAB_SIZE:
            raise ValueError('Unexpected padding/start/unknown token in target')
        chars.append(ALPHABET[token - 3])
    return ''.join(chars)

def numeric(value):
    try:
        result = Fraction(value)
    except (ValueError, ZeroDivisionError):
        raise ValueError(f'Invalid number: {value}') from None
    if result <= 0:
        raise ValueError(f'Expected positive number: {value}')
    return result

def timing(signature, bpm, *, allow_zero=False):
    if not re.fullmatch(r'[0-9.:#]+', signature):
        raise ValueError(f'Invalid timing: {signature}')
    return note_timing('[' + signature + ']', float(bpm),allow_zero=allow_zero)

def parse_track(text, start, bpm):
    trailing_break = text.endswith('b')
    slide_break = trailing_break
    if trailing_break:
        text = text[:-1]
    segments = []
    pos = 0
    current = start
    rendered = []
    while pos < len(text):
        match = re.match(r'(pp|qq|V[1-8]|[<>^szwvpq-])([1-8])(b?)(?:\[([^\]]+)\])?', text[pos:])
        if not match:
            raise ValueError(f'Unsupported slide segment: {text[pos:]}')
        shape, end, before_duration_break, signature = match.groups()
        if before_duration_break:
            if signature is None:
                raise ValueError('BREAK slide marker needs a duration')
            # Majdata's b[duration] is Simai's [duration]b. Neither changes
            # the head's independent BREAK flag.
            slide_break = True
        via = int(shape[1]) if shape.startswith('V') else 0
        shape = 'V' if via else shape
        end = int(end)
        if shape == '^':
            if (end-current)%8 in (0,4):
                reason='起终点相同' if end==current else '起终点相隔半圈'
                raise ValueError(f'Invalid caret route: {current}^{end}（{reason}）；Majdata 不支持此写法，需要原谱方向，不能自动猜成 < 或 >')
            shape = short_arc_shape(current, end)
        if (current, SHAPE_INDEX[shape], end, via) not in _SLIDE_ROUTES:
            raise ValueError(f'Invalid route: {current}{shape}{via or ""}{end}')
        if signature:
            timing(signature, bpm)
        segments.append(dict(start=current, shape=shape, via=via, end=end, timing=signature,
                             break_slide=bool(before_duration_break)))
        current = end
        pos += match.end()
    if not segments:
        raise ValueError('Empty slide branch')
    signatures = [seg['timing'] is not None for seg in segments]
    if all(signatures):
        timing_mode = 'per_segment'
    elif signatures[-1] and not any(signatures[:-1]):
        timing_mode = 'total'
    else:
        raise ValueError('Chain needs one total duration or a duration on EVERY segment')
    if len(segments) > 1 and any(seg['shape'] == 'w' for seg in segments):
        raise ValueError('Wifi chaining requires separate engine support; not flattened')
    if trailing_break:
        segments[-1]['break_slide']=True
    # Keep timing signatures intact: total duration is NOT divided equally,
    # and continuation segments do NOT create new heads or one-beat waits.
    # Canonical simai places the BREAK marker before its duration: -5b[8:1].
    # Inputs using the legacy trailing spelling are accepted but never emitted.
    rendered=[seg['shape']+(str(seg['via']) if seg['via'] else '')+str(seg['end'])+
              ('b' if seg['break_slide'] else '')+
              ('['+seg['timing']+']' if seg['timing'] else '') for seg in segments]
    return dict(segments=segments, timing_mode=timing_mode, break_slide=slide_break,
                text=''.join(rendered))

def parse_object(text, bpm=120):
    if any(c in text for c in '$@!?'):
        raise ExcludedSyntax('Excluded cosmetic-star/headless-slide marker: ' + text)
    touch = re.fullmatch(r'(C[12]?|[ABDE][1-8])([bxfh]*)(?:\[([^\]]+)\])?', text)
    outer = re.fullmatch(r'([1-8])([bxh]*)(?:\[([^\]]+)\])?', text)
    match = touch or outer
    if match:
        key, flags, signature = match.groups()
        if len(set(flags)) != len(flags):
            raise ValueError('Duplicate modifier: ' + text)
        hold = 'h' in flags
        if not hold and signature is not None:
            raise ValueError('Duration without hold: ' + text)
        if hold and signature is None:
            # User-selected dataset policy; intentionally differs from Simai's
            # implicit default. Never change an explicitly written duration.
            signature = '384:1'
        if signature:
            timing(signature, bpm, allow_zero=hold)
        if touch and key.startswith('C'):
            key = 'C'
        flags = ''.join(c for c in 'bxfh' if c in flags)
        result = key + flags + ('['+signature+']' if signature else '')
        return dict(kind=('touch_hold' if hold else 'touch') if touch else ('hold' if hold else 'tap'),
                    firework='f' in flags, text=result)
    head = re.match(r'([1-8])([bx]*)(.*)', text)
    if not head:
        raise ValueError('Unsupported object: ' + text)
    start, flags, body = head.groups()
    if len(set(flags)) != len(flags):
        raise ValueError('Duplicate head modifier: ' + text)
    # Majdata treats b between two route segments as a head BREAK marker.
    # A b immediately before [duration] (or at branch end) marks the slide.
    # Move only the former to the head, preserving routes and timing verbatim.
    head_break_in_body = r'(?<=[1-8])b(?=(?:pp|qq|V[1-8]|[<>^szwvpq-])[1-8])'
    if re.search(head_break_in_body, body):
        if 'b' not in flags:
            flags += 'b'
        body = re.sub(head_break_in_body, '', body)
    branches = [parse_track(track, int(start), bpm) for track in body.split('*')]
    flags = ''.join(c for c in 'bx' if c in flags)
    return dict(kind='slide', head=int(start), head_break='b' in flags, head_ex='x' in flags,
                branches=branches, text=start+flags+'*'.join(track['text'] for track in branches))

def parse_chart(text, difficulty):
    body = re.sub(r'(?m)\|\|[^\r\n]*', '', chart_body(text, difficulty))
    body = re.sub(r'\s+', '', body)
    if not body:
        raise ValueError('Empty chart')
    bpm_text = field(text, 'wholebpm') or '120'
    bpm = numeric(bpm_text)
    division = '4'
    now = Fraction(field(text, f'first_{difficulty}') or field(text, 'first') or '0')
    cells = []
    beat = Fraction(0)
    for raw in body.split(','):
        # Each record includes the active controls so any window can stand alone.
        before = '('+bpm_text+'){'+division+'}'
        prefix = ''
        while raw.startswith(('(', '{')):
            closing = ')' if raw[0] == '(' else '}'
            end = raw.find(closing)
            if end < 0:
                raise ValueError('Unclosed time control')
            value = raw[1:end]
            if raw[0] == '(':
                bpm = numeric(value); bpm_text = value
            else:
                numeric(value[1:] if value.startswith('#') else value)
                division = value
            prefix += raw[:end+1]
            raw = raw[end+1:]
        if raw == 'E':
            break
        objects = []
        for part in raw.split('/'):
            if not part:
                if raw:
                    raise ValueError('Empty EACH object')
                continue
            try:
                if re.fullmatch('[1-8]+', part):
                    objects.extend(parse_object(c, bpm) for c in part)
                else:
                    objects.append(parse_object(part, bpm))
            except ValueError as exc:
                context = (f'谱面解析失败：难度 {difficulty}，第 {len(cells)+1} 格，'
                           f'时间 {float(now):.3f} 秒，音符 {part!r}：{exc}')
                raise type(exc)(context) from exc
        duration = numeric(division[1:]) if division.startswith('#') else 240 / bpm / numeric(division)
        normalized = prefix + '/'.join(obj['text'] for obj in objects) + ','
        end_beat=beat+duration*bpm/60
        cells.append(dict(start=str(now), end=str(now+duration), beat=str(beat),end_beat=str(end_beat),controls=before, bpm=float(bpm),
                          text=normalized, objects=objects))
        now += duration
        beat=end_beat
    if not any(cell['objects'] for cell in cells):
        raise ValueError('No playable objects')
    return cells

def training_windows(cells, max_tokens=2048, seconds=12):
    """Exact comma boundaries; no dropped events, clipped durations or slots."""
    chunk = []
    body_length = 0
    for cell in cells:
        # Character vocabulary: each character is one token, plus EOS.
        proposed_length = len(chunk[0]['controls'] if chunk else cell['controls']) + body_length + len(cell['text']) + 2
        if chunk and (proposed_length > max_tokens or Fraction(cell['end']) - Fraction(chunk[0]['start']) > seconds):
            text = chunk[0]['controls'] + ''.join(c['text'] for c in chunk) + 'E'
            yield dict(start=chunk[0]['start'], end=chunk[-1]['end'], bpm=chunk[0]['bpm'],text=text, tokens=encode(text))
            chunk = []
            body_length = 0
        chunk.append(cell)
        body_length += len(cell['text'])
        if len(chunk[0]['controls']) + body_length + 2 > max_tokens:
            raise ValueError('One complete cell exceeds token capacity; never truncate it')
    if chunk:
        text = chunk[0]['controls'] + ''.join(c['text'] for c in chunk) + 'E'
        yield dict(start=chunk[0]['start'], end=chunk[-1]['end'], bpm=chunk[0]['bpm'],text=text, tokens=encode(text))
