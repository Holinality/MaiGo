"""Constrain Audio candidates to the audible part of the song before planning."""
from fractions import Fraction
import math

import numpy as np

from mct_v4_core import HOP, SR, audio_row_grid_supported
from difficulty_v041 import within


def audible_bounds(audio, evidence, note_end):
    """Require a sustained RMS rise, then align its leading edge to the attack.

    Feature 77 is log1p(100 * linear RMS). The centred analysis window can
    see into the future by two hops. Evidence alone can also fire on padding.
    A level-relative floor protects quiet tracks and an absolute floor rejects
    low-level codec residue. Three consecutive frames ignore isolated spikes.
    """
    if len(audio) != len(evidence) or not len(audio):
        raise ValueError('音频能量与起音证据为空或帧数不一致')
    rms = np.expm1(np.clip(audio[:, 77], 0., 10.)) / 100.
    floor = max(.0003, float(np.quantile(rms, .90)) * .0056)
    transitions = np.diff(np.r_[False, rms >= floor, False].astype(np.int8))
    starts, stops = np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1)
    sustained = np.flatnonzero(stops - starts >= 3)
    if not len(sustained):
        raise ValueError('找不到持续有效的音乐信号，请检查音频')
    first, stop = int(starts[sustained[0]]), int(stops[sustained[-1]])
    if first:
        # Keep a gradual fade-in even when no clear transient was detected.
        attacks = np.flatnonzero(evidence[first:first + 3] >= .10)
        first += int(attacks[0]) if len(attacks) else 1
    begin = first * HOP / SR
    end = min(float(note_end), stop * HOP / SR)
    if begin >= end:
        raise ValueError('有效音乐早于起音边界，请检查音频或采音时间')
    return begin, end


def fits_audio_edges(segment, row):
    """Check the destination clock. Never crop a donor or truncate a tail."""
    from audio_when import mapped_end

    beats = segment.get('when_beats')
    events = row['events']
    if not events or (beats is not None and len(events) != len(beats)):
        return False
    if 'note_start_seconds' in segment:
        first = Fraction(beats[0] if beats is not None else events[0]['beat'])
        if segment['start_seconds'] + float(first) * 60 / segment['bpm'] < segment['note_start_seconds'] - 1e-8:
            return False
    last = segment.get('audio_end_beat')
    if last is None:
        return True
    if beats is None:
        if last >= 8 and 'tail_beats' in row.get('stats', {}):
            return 8 + row['stats']['tail_beats'] <= last + 1e-7
        if float(Fraction(events[-1]['beat'])) > last + 1e-7:
            return False
        beats = (event['beat'] for event in events)
    return float(mapped_end(row, beats)) <= last + 1e-7


def bind_audio_edges(audio, evidence, segments, bpm, note_end, composer, *, locked=False):
    """Apply bounds before workload/WHEN planning, retaining the source clock."""
    from tempo_playability import TempoGuard

    begin, end = audible_bounds(audio, evidence, note_end)
    # A long Hold/Slide can start in the previous phrase and cross the end.
    # Remapping a fixed clock can move a head by up to another eight beats.
    carry = max((r.get('stats', {}).get('tail_beats', 0.) for r in composer.rows), default=0.)
    horizon = 8 + carry + (8 if locked else 0)
    partial = []
    for i, segment in enumerate(segments):
        left, right = segment['start_seconds'], segment['end_seconds']
        if right <= begin or left >= end:
            segment['silence'] = True
        if segment.get('silence'):
            continue
        if left < begin:
            segment['note_start_seconds'] = begin
        if right > end:
            segment['note_end_seconds'] = end
        remaining = (end - left) * bpm / 60
        if remaining <= horizon + 1e-7:
            segment['audio_end_beat'] = remaining
        if left < begin or remaining < 8 - 1e-7:
            partial.append(i)

    # A tiny edge fragment may admit no complete configuration. Let it rest
    # instead of moving notes into silence or failing the rest of the song.
    # Locked WHEN chooses counts and positions separately on its clipped grid.
    rests = []
    if partial and not locked:
        guard = TempoGuard(segments, composer.level)
        for i in partial:
            if any(abs(math.log2(max(1., row['bpm']) / bpm)) <= math.log2(1.5)
                   and guard.fits(i, row, bpm) and audio_row_grid_supported(row)
                   and within(row, bpm, composer.strain_limits) for row in composer.rows):
                continue
            segments[i].update(silence=True, edge_rest_reason='no_complete_phrase')
            rests.append(i)
    if all(s.get('silence') for s in segments):
        raise ValueError('有效音乐区间没有可用的完整配置，请检查音频、偏移及 BPM')
    return dict(first_active_seconds=begin, last_active_seconds=end, audio_edge_rests=rests)
