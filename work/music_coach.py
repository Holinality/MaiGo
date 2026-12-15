"""Read-only, evidence-based notes for a selected music-labels.json passage."""
from bisect import bisect_left, bisect_right
import math
import re
from unicodedata import normalize


_SECTION = {'intro':'前奏', 'verse':'主歌', 'chorus':'副歌', 'outro':'尾奏',
            'bridge':'桥段', 'inst':'间奏', 'solo':'独奏', 'break':'休止',
            'start':'开头', 'end':'结尾', 'unknown':'段落未标注'}
_NUMBER = r'\d+(?:\.\d+)?'
_STAMP = rf'(?:\d+\s*:\s*{_NUMBER}|\d+\s*分\s*{_NUMBER}\s*秒|{_NUMBER}\s*(?:秒|s\b))'
_RANGE = re.compile(rf'(?<![\d.])({_STAMP}|{_NUMBER})\s*(?:[-~—–至到]|->)\s*第?\s*'
                    rf'({_STAMP}|{_NUMBER})(?![\d.秒分拍键°])')


def _seconds(text):
    parts = re.split('[:分]', text.strip().rstrip('秒s'))
    seconds = float(parts[-1])
    if len(parts) == 1:
        return seconds
    if seconds >= 60:
        raise ValueError('分秒写法的秒数应小于 60。')
    return 60 * int(parts[0]) + seconds


def question_range(question, start, end, duration) -> tuple[float, float]:
    """Explicit times override the selection. One timestamp selects its next second."""
    text = normalize('NFKC', question or '').lower()
    duration = float(duration)
    interval = _RANGE.search(text)
    if interval:
        start, end = map(_seconds, interval.groups())
        if (re.search('[:分]', interval[1]) and not re.search('[:分]', interval[2]) and end < 60):
            end += 60 * (start // 60)  # 1分15秒到16秒
    else:
        point = re.search(_STAMP, text)
        if point:
            start = _seconds(point.group())
            end = min(start + 1., duration)
    start, end = float(start), float(end)
    if not (math.isfinite(end) and 0 <= start < end <= duration):
        raise ValueError('请在音频时长内选择一段时间，终点应晚于起点。')
    return start, end


def _clock(t):
    minutes, ms = divmod(round(t * 1000), 60000)
    return f'{minutes}:{ms / 1000:06.3f}'


def _tags(c):
    return c.get('tags', ())


def _voices(c):
    """Coincident attack labels, not names of exact instruments or pitches."""
    tags = set(_tags(c))
    parts = []
    if tags.intersection(('low_drum','mid_drum','high_drum')):
        parts.append('鼓')
    for tag, name in (('bass_attack','贝斯'),('vocal_attack','人声'),('instrument_attack','伴奏')):
        if tag in tags:
            parts.append(name)
    if len(parts) >= 2:
        return '、'.join(parts)+'同时起音'
    if 'ensemble_hit' in tags:
        return '齐奏，具体声部标签不全'
    return parts[0]+'起音' if parts else '强拍候选'


def _accent(c):
    # The target is a desired gesture strength, not a measured audio level.
    value = c.get('strength', 0.)
    supported = value >= .80 or (value >= .65 and 'ensemble_hit' in _tags(c))
    grouped = c.get('group') in ('pulse', '3+3+2') and value >= .40
    return (not c.get('rapid') and 'soften' not in c.get('guidance',()) and
            c.get('target', value) >= .80 and 'quiet' not in _tags(c) and
            (supported or grouped or c.get('guided_accent',False)))


def _return_pair(cues, bpm):
    """Find two similar, nontrivial adjacent rhythms, never infer their lanes."""
    times = [c['seconds'] for c in cues]
    best = None
    for i, first in enumerate(times):
        # Compare four/eight beats when a tempo is known. The actual attack
        # offsets still have to agree, including in passages with tempo changes.
        for j in range(i+4, min(i+33, len(times)-3)):
            period = times[j] - first
            if period < 1 or (bpm and min(abs(period*bpm/60-n) for n in (4,8)) > .10):
                continue
            end = bisect_left(times, times[j]+period-.025)
            count = 0
            differences = []
            for a, b in zip(cues[i:j], cues[j:end]):
                if abs(b['seconds']-a['seconds']-period) > .025:
                    break
                differences.append(abs(a.get('strength',0) - b.get('strength',0)))
                count += 1
            if count < 4 or count < .8 * max(j-i, end-j) or sum(differences) > .24*count:
                continue
            # An undifferentiated metronome can align at any offset. Require
            # rhythmic shape or a shared, locally prominent accent.
            gaps = [times[k+1]-times[k] for k in range(i, i+count-1)]
            shared = [min(a.get('strength',0), b.get('strength',0))
                      for a,b in zip(cues[i:i+count],cues[j:j+count])]
            if max(shared) < .55 or (max(gaps)-min(gaps)<.05 and
                                      (max(shared)<.8 or max(shared)-min(shared)<.3)):
                continue
            score = count, -sum(differences)
            if not best or score > best[0]:
                best = score, (first, times[j], count)
    return best and best[1]


class _Passage:
    def __init__(self, report, start, end):
        self.start, self.end = start, end
        self.bpm = (report.get('timing') or {}).get('bpm')
        self.fit = str(report.get('mode','')).lower() == 'fit'
        def selected(key):
            return sorted((c for c in report.get(key, ()) if start <= c['seconds'] < end),
                          key=lambda c:c['seconds'])
        self.anchors = selected('anchors')
        self.peaks = selected('landmarks')
        self.cues = self.anchors or self.peaks
        self.roles = list(dict.fromkeys(c['section'] for c in self.cues if c.get('section')))
        if not self.roles:
            self.roles = [s['label'] for s in report.get('sections', ())
                          if s.get('start_seconds',s.get('start',0)) < end
                          and s.get('end_seconds',s.get('end',0)) > start]
        self.rest = any(a <= start and end <= b for a,b in report.get('rests', ()))
        self.accents = [c for c in self.cues if _accent(c)]
        self.groups = report.get('groups', ())
        self.rapid = [c for c in self.anchors if c.get('rapid')]
        self.drums = [c for c in self.cues if c.get('drum',0) >= .7]
        self.held = [c for c in self.cues if c.get('sustain',0) >= .62]
        self.dry = (len(self.drums) >= max(3, .65*len(self.cues))
                    and len(self.held) <= .2*len(self.cues))
        self.repeat = _return_pair(self.anchors, self.bpm)
        # Check the *next* onset even when the selection ends just before it.
        times = sorted(c['seconds'] for c in report.get('anchors' if self.anchors else 'landmarks', ()))
        self.space = None
        for c in self.held:
            t = c['seconds']
            j = bisect_right(times,t)
            limit = min(end, times[j] if j < len(times) else end)
            if (not c.get('rapid') and limit-t >= .25 and c.get('drum',0) < .5
                    and {'vocal_sustain','instrument_sustain'}.intersection(_tags(c))):
                self.space = c, limit
                break

    def ideas(self):
        if (not self.cues or self.rest or (self.fit and not self.anchors)
                or all('quiet' in _tags(c) for c in self.cues)):
            return []
        ideas = []
        if len(self.rapid) >= max(2, .5*len(self.cues)):
            if not any('accent' in c.get('guidance',()) for c in self.cues):
                ideas.append('soften')
        elif self.repeat and self.repeat[1]-self.repeat[0] >= .25*(self.end-self.start):
            ideas.append('mirror')
        # One-click adoption applies to the whole interval. Keep an existing
        # opposite instruction intact unless explicitly replaced by the user.
        if (self.accents and 'soften' not in ideas and
                not any('soften' in c.get('guidance',()) for c in self.cues)):
            ideas.append('accent')
        if self.dry:
            ideas.append('no_touch')
        elif self.space and not self.rapid:
            ideas.append('sustain')
        return ideas[:2]

    def accent_note(self):
        strong = self.accents
        if not strong:
            peak = max(self.cues, key=lambda c:c.get('strength',0))
            if 'strength' not in peak:
                return '缺少强度标签，无法定位重音。'
            reason = '处在快速连打中' if peak.get('rapid') else '缺少适合强调的落点'
            return (f'最强点在 {_clock(peak["seconds"])}，强度 {peak["strength"]:.2f}，'
                    f'{reason}。先保留轻单点，不靠加双押制造重音。')
        lead = max(strong, key=lambda c:(c.get('group')=='3+3+2', c['strength']))
        line = f'{_clock(lead["seconds"])} {_voices(lead)}，强度 {lead["strength"]:.2f}'
        if 'target' in lead:
            line += f'，目标强调 {lead["target"]:.2f}'
        group = lead.get('group')
        grouped = [c for c in strong if group and c.get('group')==group]
        # Several groups may have the same name. Pair a chart attack with
        # its own audio group using MusicPlan's 38 ms alignment tolerance.
        for item in self.groups:
            if group == item['kind'] and any(abs(t-lead['seconds'])<=.038 for t in item['seconds']):
                grouped = [c for c in grouped if any(abs(t-c['seconds'])<=.038 for t in item['seconds'])]
                break
        if grouped:
            count = 4 if group=='3+3+2' else 3
            points = sorted(sorted(grouped,key=lambda c:abs(c['seconds']-lead['seconds']))[:count],
                            key=lambda c:c['seconds'])
            line += '。' + ('等拍' if group=='pulse' else group) + ' 标签落在 ' + '、'.join(
                _clock(c['seconds']) for c in points)
            if group=='3+3+2' and len(points)==4 and points[-1]['strength']+.15 < lead['strength']:
                tail = points[-1]
                target = f'，目标强调仍为 {tail["target"]:.2f}' if 'target' in tail else ''
                return (line + f'。末点强度只有 {tail["strength"]:.2f}{target}。'
                        '它收住最后两格，明确这一击才能听出先长、再长、最后短的节奏。'
                        '可用一个干脆的外键单点强调收尾，保留强弱差，不额外加双押。')
        return line + '。先把主重音落到清晰的外键单点，前后弱拍收轻。'

    def hand_note(self):
        if not self.anchors:
            return '没有谱面采音时刻，音频峰值间隔不能直接当作手顺。'
        pairs = [(b['seconds']-a['seconds'],a,b) for a,b in zip(self.anchors,self.anchors[1:])
                 if b['seconds'] > a['seconds']]
        if not pairs:
            return '片段内不足两个不同采音时刻，无法判断换手间隔。'
        gap,a,b = min(pairs,key=lambda p:p[0])
        line = f'最短间隔 {_clock(a["seconds"])} 到 {_clock(b["seconds"])}，约 {gap*1000:.0f} 毫秒。'
        if self.rapid or gap <= .10:
            line += '快段按左右手交替安排邻近单键，避开同键连点和单双押切换。'
        else:
            line += '先检查前一个 Hold 或 Slide 收尾后，下一键能否由空手接住。'
        return line + '标签没有键位和手别，无法确认实际是否卡手。'

    def touch_note(self):
        if self.space:
            c, limit = self.space
            source = '人声' if 'vocal_sustain' in _tags(c) else '伴奏'
            return (f'{_clock(c["seconds"])} 有{source}延音，延音值 {c["sustain"]:.2f}。'
                    f'可试短 Hold，在 {_clock(limit)} 前松手，避免用一串 Touch 填满。')
        if self.dry:
            return (f'从 {_clock(self.drums[0]["seconds"])} 的鼓点看，'
                    f'{len(self.cues)} 个落点中 {len(self.drums)} 个鼓声强度达到 0.70，'
                    f'延音点仅 {len(self.held)} 个。优先外键，减少 Touch。')
        return (f'有 {len(self.held)} 个延音候选，但缺少明确且留有换手时间的延音，'
                '暂不建议连续 Touch。标签未记录实际 Touch 数量。')

    def mirror_note(self):
        if not self.repeat:
            return '没有找到足够相似的相邻采音句，暂不建议强做镜像或 ABAC。'
        a,b,n = self.repeat
        return (f'{_clock(a)} 和 {_clock(b)} 起连续 {n} 个采音点的相对时刻接近。'
                '第二次先试左右镜像，保持节奏、换句尾。若跨手衔接不顺，再试 180° 旋转。'
                '标签没有键位，无法确认原谱是否偏向一侧。')

    def section_note(self):
        if 'chorus' not in self.roles:
            return '选区未标出副歌。先保留主线节奏，确认段落边界后再决定在哪里加力。'
        chorus = [c for c in self.accents if c.get('section','chorus')=='chorus']
        if not chorus:
            return '虽标为副歌，但没有足够的重音依据，先靠动作方向变化回应旋律。'
        hit = max(chorus, key=lambda c:c['strength'])
        line = f'副歌在 {_clock(hit["seconds"])} 的重音处放开外键动作'
        weak = [c for c in self.cues if abs(c['seconds']-hit['seconds'])<.8
                and c.get('strength',1)<.60 and not c.get('group') and not c.get('rapid')]
        if weak:
            light = min(weak,key=lambda c:c['strength'])
            return line + f'，在 {_clock(light["seconds"])} 的弱拍用轻单点收回，拉开强弱差。'
        return line + '。让其余落点保持紧凑，避免整段加密。'


def _section_stats(report):
    """Use peak rates, not chart density, to compare unequal-length sections."""
    for s in report.get('sections',()):
        a,b = s['start_seconds'],s['end_seconds']
        if b<=a or s['label'] in ('start','end','unknown'):
            continue
        peaks = [p for p in report.get('landmarks',()) if a<=p['seconds']<b]
        ensemble = sum('ensemble_hit' in _tags(p) for p in peaks)
        yield a,b,s['label'],len(peaks),ensemble/(b-a)


def _contrast(report,start,end):
    if not report.get('stem_policy'):
        return ''
    spans = list(_section_stats(report))
    if not spans:
        return ''
    a,b,role,n,rate = max(spans,key=lambda s:min(s[1],end)-max(s[0],start))
    context = [s for s in spans if s[1]<=a and s[2]=='verse' and s[3]>=4]
    if role!='chorus' or n<4 or not context or a>=end or b<=start:
        return ''
    prev = context[-1]
    diff = rate-prev[4]
    action = ('齐奏变密，保留几个外键重心，别把每次起音都写成重拍。' if diff>.2 else
              '齐奏更稀，可以靠长线动作撑开副歌，给突出的鼓点留位置。' if diff<-.2 else
              '两段的齐奏频率接近，优先用回句、方向和动作幅度拉开层次。')
    return (f'从 {_clock(prev[0])} 开始的主歌平均每秒 {prev[4]:.2f} 次齐奏，'
            f'从 {_clock(a)} 开始的副歌为 {rate:.2f} 次。'+action)


def _overview(report):
    lines = ['全曲结构  ·  '+_clock(report['seconds'])]
    for a,b,role,n,rate in _section_stats(report):
        item = f'{_clock(a)} – {_clock(b)}   {_SECTION.get(role,role)}   {n} 个起音'
        if report.get('stem_policy'):
            item += f'，平均每秒 {rate:.2f} 次齐奏'
        lines.append(item)
    if len(lines)==1:
        lines.append('这首歌没有可用的段落标注。')
    groups = [g for g in report.get('groups',()) if g.get('seconds')]
    if groups:
        interesting = max(groups,key=lambda g:len(g['seconds']))
        a,b = interesting['seconds'][0],interesting['seconds'][-1]
        name = '连续重拍' if interesting['kind']=='pulse' else interesting['kind']
        lines.append(f'建议先听 {_clock(a)} – {_clock(b)} 的{name}。在上方选择这组重音，可以逐点试听并调整编谱。')
    return '\n'.join(lines)


def whole_song(question):
    text = normalize('NFKC',question or '')
    return not re.search(_STAMP,text) and bool(re.search(
        '全曲|整首|这首歌的结构|[主副]歌在(哪|几)|哪里是[主副]歌|段落划分',text))



def suggest(report, start, end) -> list[str]:
    """Return up to two optional, evidence-supported intents. Never edit the report."""
    start,end = question_range('',start,end,report.get('seconds',math.inf))
    return _Passage(report,start,end).ideas()


def explain(report, start, end, question='') -> str:
    """Describe the half-open selection using measured cues and the planned chart clock."""
    try:
        start,end = question_range(question,start,end,report.get('seconds',math.inf))
    except ValueError as exc:
        return str(exc)
    if whole_song(question) and 'seconds' in report:
        return _overview(report)
    p = _Passage(report,start,end)
    roles = ' → '.join(_SECTION.get(r,r) for r in dict.fromkeys(p.roles)) or '段落未标注'
    head = f'{_clock(start)}–{_clock(end)} · {roles}'
    if p.bpm:
        head += f' · 参考 BPM {p.bpm:g}'
    if p.rest or (p.cues and all('quiet' in _tags(c) for c in p.cues)):
        return head + '\n这里标为安静段。保留空拍，不要提前加音。'
    if not p.cues:
        return head + '\n此处没有采音或音频峰值标签，证据不足，无法判断强弱或手顺。'
    notes = [head + f' · {len(p.anchors)} 个采音点 / {len(p.peaks)} 个音频峰值']
    if not p.anchors:
        if p.fit:
            peak = max(p.peaks,key=lambda c:c.get('strength',0))
            return (notes[0] + f'\n{_clock(peak["seconds"])} 有音频峰值。'
                    'Fit 此处没有采音，保留空拍，无法从峰值判断手顺。')
        notes.append('以下只分析音频峰值，峰值不代表已写入谱面。')
    query = normalize('NFKC',question or '').lower()
    asks = lambda words: re.search(words,query) is not None
    accent = asks('重音|强调|强拍|强音|节奏|鼓点|采音|分组')
    hand = asks('手顺|卡手|打结|换手|双押|单双|连打|速度|bpm')
    touch = asks('touch|触摸|触屏|触点|延音|长押|hold')
    mirror = asks('镜像|回句|呼应|重复|左右|旋转|abac|句式')
    section = asks('主歌|副歌|情感|情绪|层次|高潮|单调')
    overview = not any((accent, hand, touch, mirror, section))
    if accent or section or overview:
        notes.append(p.accent_note())
    if section or (overview and 'chorus' in p.roles):
        notes.append(p.section_note())
        if section:
            contrast = _contrast(report,start,end)
            if contrast:
                notes.append(contrast)
    if hand or (overview and p.rapid):
        notes.append(p.hand_note())
    if touch or (overview and (p.dry or p.space)):
        notes.append(p.touch_note())
    if mirror or (overview and p.repeat):
        notes.append(p.mirror_note())
    return '\n'.join(notes)
