"""Local, receipt-gated real-time preview for recently exported charts."""
from collections import OrderedDict
from fractions import Fraction
from pathlib import Path
import json
import mimetypes
import re
import secrets
import subprocess
import threading
import os

from chart_schema_v3 import field, parse_chart, timing
from chart_schema_v2 import read_text


def _display_note(note, bpm):
    seconds_per_beat = 60 / Fraction(str(bpm))
    if note['kind'] == 'slide':
        routes = []
        for branch in note['branches']:
            segments = branch['segments']
            clocks = [timing(row['timing'], bpm) for row in segments if row['timing']]
            wait = float(clocks[0][0] * seconds_per_beat)
            duration = float(sum(clock[1] for clock in clocks) * seconds_per_beat)
            routes.append({'wait': wait, 'duration': duration,
                           'steps': [[row['start'], row['shape'], row['end'], row['via']] for row in segments],
                           'weights': ([float(clock[1] * seconds_per_beat) / duration for clock in clocks]
                                       if branch['timing_mode'] == 'per_segment' else [])})
        return {'pad': str(note['head']), 'kind': 'slide', 'routes': routes}
    pad = re.match(r'(?:[1-8]|[ABDE][1-8]|C)', note['text'])[0]
    length = re.search(r'\[([^]]+)\]', note['text'])
    duration = float(timing(length[1], bpm, allow_zero=True)[1] * seconds_per_beat) if length else 0.
    return {'pad': pad, 'kind': note['kind'], 'duration': duration}


def preview_document(chart, difficulty):
    text = read_text(chart)
    cells = parse_chart(text, difficulty)
    return {'title': field(text, 'title') or chart.parent.name, 'difficulty': difficulty,
            'events': [{'time': float(Fraction(cell['start'])),
                        'notes': [_display_note(note, cell['bpm']) for note in cell['objects']]}
                       for cell in cells if cell['objects']]}


def _local_media(path, directory, extensions):
    path = Path(path).resolve()
    if path.parent != directory or path.suffix.lower() not in extensions or not path.is_file():
        raise ValueError('预览素材缺失，或不在已验收歌曲目录内')
    return path


class PreviewRegistry:
    """Serve only registered export bundles, with no client-supplied file paths."""

    def __init__(self):
        self._jobs = OrderedDict()
        self._lock = threading.Lock()

    def register(self, chart):
        from generation_permits import verify_publication
        chart = Path(chart).resolve()
        if not verify_publication(chart):
            raise ValueError('请等待谱面通过整谱验收并完成导出')
        directory = chart.parent
        receipt = json.loads((directory/'publication-receipt.json').read_text(encoding='utf-8'))
        audio = _local_media(receipt['audio'], directory, ('.mp3', '.wav', '.flac', '.ogg', '.m4a', '.aac', '.opus', '.wma'))
        report = json.loads(Path(receipt['validation_report']).read_text(encoding='utf-8'))
        preview = preview_document(chart, int(report['difficulty']))
        cover = None
        for name in ('bg.png', 'bg.jpg'):
            try:
                cover = _local_media(directory/name, directory, ('.png', '.jpg'))
                break
            except ValueError:
                continue
        preview['background'] = bool(cover)
        ticket = secrets.token_urlsafe(18)
        with self._lock:
            self._jobs[ticket] = (preview, audio, cover)
            while len(self._jobs) > 12:
                self._jobs.popitem(last=False)
        return f'/preview/{ticket}/'

    def get(self, ticket):
        with self._lock:
            return self._jobs.get(ticket)


def byte_range(header, size):
    """Parse the single byte range used for audio seeking."""
    if not header:
        return 0, size - 1
    m = re.fullmatch(r'bytes=(\d*)-(\d*)', header)
    if not m or (not m[1] and not m[2]) or size <= 0:
        raise ValueError('Invalid media range')
    if not m[1]:
        length = int(m[2])
        if length <= 0:
            raise ValueError('Invalid media suffix range')
        return max(0, size-length), size-1
    start = int(m[1])
    end = min(size-1, int(m[2])) if m[2] else size-1
    if not 0 <= start <= end:
        raise ValueError('Invalid media range')
    return start, end


def send_media(handler, path):
    with path.open('rb') as stream:
        size = path.stat().st_size
        requested = handler.headers.get('Range')
        try:
            start, end = byte_range(requested, size)
        except ValueError:
            handler.send_response(416)
            handler.send_header('Content-Range', f'bytes */{size}')
            handler.send_header('Content-Length', '0')
            handler.end_headers()
            return
        handler.send_response(206 if requested else 200)
        handler.send_header('Content-Type', mimetypes.guess_type(path.name)[0] or 'application/octet-stream')
        handler.send_header('Content-Length', str(end-start+1))
        handler.send_header('Accept-Ranges', 'bytes')
        handler.send_header('Cache-Control', 'no-store')
        handler.send_header('X-Content-Type-Options', 'nosniff')
        if requested:
            handler.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        handler.end_headers()
        stream.seek(start)
        remaining = end-start+1
        while remaining:
            chunk = stream.read(min(remaining, 128 * 1024))
            if not chunk:
                break
            handler.wfile.write(chunk)
            remaining -= len(chunk)


def open_miacode(chart, root, candidates=()):
    from generation_permits import verify_publication
    if not verify_publication(chart):
        raise ValueError('请等待谱面完成发布验收')
    configured = os.environ.get('MIACODE_EXE')
    choices = [Path(configured).expanduser()] if configured else []
    for tools in (root/'tools', root/'.tools'):
        if tools.is_dir():
            choices.extend(sorted(tools.glob('MiaCode*/MiaCode.exe'), reverse=True))
    choices.extend(candidates)
    exe = next((path.resolve() for path in choices if path.is_file() and path.name.casefold() == 'miacode.exe'), None)
    if exe is None:
        raise FileNotFoundError('未找到 MiaCode.exe。可把 MiaCode 放入 tools，或设置 MIACODE_EXE。')
    # MiaCode's startup parser accepts a positional maidata path.
    subprocess.Popen([str(exe), str(Path(chart).resolve())], cwd=exe.parent)
