"""Inspect a track on its own or at the exact Fit clock, without chart inference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import math
import warnings

from generation_permits import sha256
from mct_v4_core import SR, HOP, atomic_json, section_hypotheses
from music_labels import MusicTimeline, cached_stems, mert_changes, STEM_RATE
from music_arrangement import MusicPlan
from rhythm_evidence import onset_evidence

CACHE = Path(__file__).resolve().parents[1]/'output-mct-v4'/'structure-cache'


def evidence(path, duration, sections, device, *, cache=CACHE):
    from structure_analyzer_v041 import analyze, ensure_stems
    from section_labels_v043 import adjacent, load, normalize
    markup = sections if sections is not None else adjacent(path)
    if markup is not None:
        spans = load(markup,duration)
        source = 'provided_section_annotation' if sections is not None else 'adjacent_section_annotation'
        digest = None  # Hash only after a usable audio input has been established.
        stems = ensure_stems(path,cache,device)
    else:
        structure = analyze(path,cache,device=device,capture_stems=True)
        spans,source = structure['segments'],structure['analyzer']
        digest = structure['audio_sha256']
        stems = cached_stems(cache,digest)
    if stems is not None and abs(len(stems)/STEM_RATE-duration)>.12:
        warnings.warn('分轨缓存长度与音频不符，仅使用混音证据',RuntimeWarning)
        stems = None
    return normalize(spans,duration),source,digest,stems


def write_labels(plan, mode, digest, timing, structure_source, audio_path, folder, *, require_html=False):
    from music_label_view import render_label_html
    labels = plan.labels(mode,digest or sha256(audio_path))
    labels.update(timing=timing,structure_source=structure_source)
    atomic_json(folder/'music-labels.json',labels)
    try:
        page = render_label_html(labels,audio_path,folder/'music-labels.html')
    except (OSError,ValueError) as exc:
        if require_html:
            raise
        # Optional playback UI must not block an otherwise valid chart export.
        warnings.warn(f'音乐标签已保存，无法创建本地播放页面（{exc}）',RuntimeWarning)
        page = folder/'music-labels.json'
    summary = dict(stage='music_labels',mode=mode,landmarks=len(labels['landmarks']),
                   anchors=len(labels['anchors']),groups=len(labels['groups']),
                   stems=bool(labels['stem_policy']),mert=labels['mert_change'],
                   report=str(page))
    print(json.dumps(summary,ensure_ascii=False),flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description='只分析音频和采音，不生成谱面')
    parser.add_argument('--audio',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True,help='独立标签输出目录')
    parser.add_argument('--source',type=Path,help='可选的 Fit 原谱，只取采音时刻与 BPM')
    parser.add_argument('--difficulty',type=int,default=5,choices=range(1,8))
    parser.add_argument('--level',type=float,default=13.5)
    parser.add_argument('--bpm',type=float,default=0)
    parser.add_argument('--offset',type=float)
    parser.add_argument('--sections',type=Path)
    parser.add_argument('--device',choices=('cpu','cuda','auto'),default='auto')
    parser.add_argument('--mert',action='store_true',help='额外提取 MERT 音色变化')
    args = parser.parse_args()
    if not 0<args.level<=16 or (args.offset is not None and not math.isfinite(args.offset)):
        parser.error('定数或偏移无效')
    if args.source and (args.offset is not None or args.bpm):
        parser.error('Fit 打标沿用原谱的偏移与变速，请省略 --offset、--bpm')
    if any((args.output/name).exists() for name in ('music-labels.json','music-labels.html','composition.json')):
        raise FileExistsError('请选择新的音乐标签输出目录')
    args.output.mkdir(parents=True,exist_ok=True)
    if args.device=='auto':
        import torch
        args.device='cuda' if torch.cuda.is_available() else 'cpu'
    from dataset_v2 import extract_audio
    audio = extract_audio(args.audio)
    onset = onset_evidence(audio,SR/HOP)
    duration = len(audio)*HOP/SR
    sections,source,digest,stems = evidence(args.audio,duration,args.sections,args.device)
    if args.source:
        from chart_schema_v2 import read_text
        from chart_schema_v3 import parse_chart
        from fit_input import describe_fit_input, fit_segments
        mode = 'fit'
        raw = read_text(args.source)
        cells = parse_chart(raw,args.difficulty)
        origin = describe_fit_input(args.source,args.audio,args.difficulty,cells)
        timing = dict(source='source_chart',bpm=cells[0]['bpm'],offset=origin['applied_offset'],fit_input=origin)
        segments = fit_segments(raw,args.difficulty,audio,cells=cells)
    else:
        from mct_v4_timing import detect_timing
        mode = 'audio'
        timing = detect_timing(audio,args.bpm,args.offset,evidence=onset)
        segments = section_hypotheses(audio,timing['bpm'],timing['offset'])
        for seg in segments:
            seg['bpm'] = timing['bpm']
    from mert_audio import MERTExtractor, FEATURE_RATE, cached_local_features
    digest = digest or sha256(args.audio)
    if args.mert:
        extractor = MERTExtractor(device=args.device)
        try:
            features,_ = extractor.extract_file(args.audio)
        finally:
            extractor.close()
    else:
        features = cached_local_features(digest)
    mert = mert_changes(features,FEATURE_RATE)
    timeline = MusicTimeline(audio,onset,SR/HOP,stems=stems,mert=mert)
    plan = MusicPlan(timeline,segments,sections,args.level)
    write_labels(plan,mode,digest,timing,source,args.audio,args.output,require_html=True)


if __name__=='__main__':
    main()
