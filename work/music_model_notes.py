"""Explain the saved bar plan and rhythm distribution without running inference."""
from math import exp, expm1, isfinite
import re
from unicodedata import normalize


def _clock(seconds):
    minutes, ms = divmod(round(abs(seconds) * 1000), 60000)
    return ('-' if seconds < 0 else '') + f'{minutes}:{ms/1000:06.3f}'


def _tendency(rows, question):
    # Keep music_coach usable without NumPy when the report has no model data.
    from musical_structure import PLAN_FIELDS

    total = sum(weight for weight, _ in rows)

    def mean(field):
        i = PLAN_FIELDS.index(field)
        # event_rate is log1p(events/beat). Decode *before* averaging.
        if field == 'event_rate':
            return sum(w*expm1(min(12.,max(0.,b['plan'][i]))) for w,b in rows) / total
        return sum(w*min(1.,max(0.,b['plan'][i])) for w,b in rows) / total

    text = normalize('NFKC', question or '').lower()
    if re.search('手顺|卡手|打结|换手|双押|单双|连打|速度|bpm', text):
        return (f"同刻多物件的落点约占 {mean('same_time_share'):.1%}，"
                f"相邻外键复用率约 {mean('repeat_share'):.1%}，模型未指定左右手")
    if re.search('touch|触摸|触屏|触点|延音|长押|hold', text):
        return (f"Touch 类约占音符的 {mean('touch_share'):.1%}，"
                f"Hold 类约占 {mean('hold_share'):.1%}，两类都计入 Touch Hold")
    if re.search('镜像|回句|呼应|重复|左右|旋转|abac|句式', text):
        # repeat_share counts consecutive outer attacks sharing a lane.
        # Neither it nor the unsigned motion field measures motif recurrence.
        return (f"相邻外键复用率约 {mean('repeat_share'):.1%}，"
                f"到上一组最近外键平均约 {4*mean('motion'):.1f} 个键距，无法据此确定回句镜像方向")
    return (f"每拍约 {mean('event_rate'):.2f} 个采音点，"
            f"Break 类约占音符的 {mean('break_share'):.1%}，具体重音还要对照音频")


def _peak(rows, start, end):
    # Rhythm targets are a distribution over the *whole bar*. Do not
    # renormalize a partial selection or count zero-width padding at the end.
    selected = []
    for _, bar in rows:
        meter, probs = bar.get('meter') or (), bar.get('rhythm') or ()
        if len(meter)!=17 or len(probs)!=16 or not all(isfinite(t) for t in meter):
            continue
        if any(a>b for a,b in zip(meter,meter[1:])) or not all(0<=p<=1 for p in probs):
            continue
        real = [(p,a,b) for p,a,b in zip(probs,meter,meter[1:]) if b>a]
        if not real:
            continue
        spread = max(real)[0] - min(real)[0]
        # Normalized probabilities allow exact reversal of an additive
        # logit prior up to inference precision, without a second model pass.
        prior = bar.get('rhythm_prior')
        raw = {}
        if (isinstance(prior,list) and len(prior)==16 and
                all(isinstance(v,(int,float)) and -1<=v<=1 for v in prior)):
            masses = {a:p*exp(-d) for a,b,p,d in zip(meter,meter[1:],probs,prior) if a<b}
            total = sum(masses.values())
            if total>0:
                raw = {a:m/total for a,m in masses.items()}
        for p,a,b in real:
            overlap = min(end,b,bar['end']) - max(start,a,bar['start'])
            if overlap > 0:
                selected.append((p, overlap/(b-a), a, b, spread, raw.get(a)))
    if not selected:
        return None
    return max(selected, key=lambda item:(item[0],item[1],-item[2]))


def _comparison(report, peak, start, end):
    if not peak:
        return '缺少有效的十六分格预测，无法和音频重音核对。'
    p, _, a, b, spread, raw = peak
    if spread < .001:
        return '小节内各有效十六分格的采音概率接近，缺少明确高点可与音频重音核对。'
    line = f'选区内节奏权重最高的十六分格为 {_clock(a)}–{_clock(b)}'
    if raw is not None and abs(raw-p)>=.001:
        line += f'，该格在整小节的占比由模型原估的 {raw:.1%} 调整到 {p:.1%}'
    else:
        line += f'，占该小节节奏权重的 {p:.1%}'
    # Only independently measured landmarks count here. An anchor's target
    # can be high because of its metrical role even for a softer sound.
    peaks = [c for c in report.get('landmarks', ()) if start<=c['seconds']<end
             and 'strength' in c and isfinite(c['strength']) and 'quiet' not in c.get('tags',())]
    if not peaks:
        return line + '，缺少独立音频峰值，无法判断是否与重音一致。'
    strong = [c for c in peaks if c['strength']>=.70 or 'ensemble_hit' in c.get('tags',())]
    from music_fusion import peak_time
    last = max((bar['end'] for bar in report['dual_stream']['bars']
                if isinstance(bar,dict) and isinstance(bar.get('end'),(int,float))),default=b)
    aligned = [c for c in strong if a<=peak_time(c['seconds'],last)<b]
    if aligned:
        hit = max(aligned,key=lambda c:c['strength'])
        return line + f"，与对齐到该格的 {_clock(hit['seconds'])} 的音频重音一致（声学强度 {hit['strength']:.2f}）。"
    if strong:
        hit = min(strong,key=lambda c:abs(c['seconds']-(a+b)/2))
        return line + f"，最近的音频重音在另一格 {_clock(hit['seconds'])}（声学强度 {hit['strength']:.2f}）。"
    hit = max(peaks,key=lambda c:c['strength'])
    return line + f"，选区没有标出的音频重音，最高声学强度为 {hit['strength']:.2f}。"


def model_note(report, start, end, question='') -> str:
    """Return at most two Chinese sentences, or nothing without overlapping predictions."""
    model = report.get('dual_stream')
    if not isinstance(model,dict) or not (isfinite(start) and isfinite(end) and start<end):
        return ''
    # A normalized prediction still has a maximum in an entirely silent bar.
    # Neither silence nor a locked Fit gap should display a suggested onset.
    if any(a<=start and end<=b for a,b in report.get('rests',())):
        return ''
    if report.get('mode')=='fit' and not any(
            start<=p['seconds']<end for p in report.get('anchors',())):
        return ''
    rows = []
    for bar in model.get('bars') or ():
        try:
            left,right = bar['start'],bar['end']
            if not (isfinite(left) and isfinite(right)):
                continue
            width = min(end,right)-max(start,left)
            if width>0 and len(bar['plan'])==12 and all(isfinite(v) for v in bar['plan']):
                rows.append((width,bar))
        except (TypeError,KeyError,ValueError):
            continue
    if not rows:
        return ''
    updates = model.get('updates')
    version = f'（已更新 {updates} 次）' if isinstance(updates,int) and updates>0 else ''
    plan = _tendency(rows,question)
    return (f'双流模型{version}经听谱调整，按选区与各小节的重叠时长估算，{plan}。'
            + _comparison(report,_peak(rows,start,end),start,end))
