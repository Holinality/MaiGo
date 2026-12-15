"""Translate labelled sections into bounded density and configuration targets."""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import math

import numpy as np


_MIN_SECTION_SECONDS = 0.75
_ACOUSTIC_WINDOW_SECONDS = 8.0
_ATTACKS, _OBJECTS = 0, 1
_SLIDES, _HOLDS, _BREAKS, _REPEATS, _MOTION = 2, 3, 8, 9, 10
_MUSIC_LABELS = {'intro', 'verse', 'chorus', 'bridge', 'inst', 'solo', 'break', 'outro'}


@dataclass(frozen=True)
class _Section:
    start: float
    end: float
    label: str
    onset: float
    energy: float
    accent: float
    band_tilt: float
    bias: float = 0.0
    texture: float = 0.0
    sustain: float = 0.0
    evidence: str = 'labelled'

    @property
    def midpoint(self) -> float:
        return (self.start + self.end) * 0.5


@dataclass(frozen=True)
class _Phrase:
    bpm: float
    locked_rate: float | None
    pulse_per_beat: float
    bias: float = 0.
    texture: float = 0.
    sustain: float = 0.


@dataclass(frozen=True)
class SectionExpression:
    sections: tuple[_Section, ...] = ()
    fixed_attacks: bool = False
    phrases: dict[tuple[float, float], _Phrase] = field(default_factory=dict)

    def _profile(self, start: float, end: float) -> tuple[float, float, float]:
        """Blend both sides of a section boundary in proportion to their overlap."""
        duration = end - start
        if not np.isfinite(duration) or duration <= 0:
            return 0.0, 0.0, 0.0
        covered = density = texture = sustain = 0.0
        for section in self.sections:
            overlap = max(0.0, min(end, section.end) - max(start, section.start))
            covered += overlap
            density += overlap * section.bias
            texture += overlap * section.texture
            sustain += overlap * section.sustain
        if covered < duration * 0.7:
            return 0.0, 0.0, 0.0
        base = density / duration, texture / duration, sustain / duration
        phrase = self.phrases.get((start, end))
        if phrase is None:
            return base
        return tuple(max(-1., min(1., value + delta)) for value, delta in
                     zip(base, (phrase.bias, phrase.texture, phrase.sustain)))

    def bias_for(self, start: float, end: float) -> float:
        return self._profile(start, end)[0]

    def section_key(self, start: float, end: float) -> int | None:
        """Identify a consistent local phrase group for cumulative balancing."""
        duration = end - start
        if duration <= 0:
            return None
        for index, section in enumerate(self.sections):
            overlap = min(end, section.end) - max(start, section.start)
            if overlap >= .65 * duration and (section.bias or section.texture or section.sustain
                                               or any(self._profile(start, end))):
                return index
        return None

    def apply(self, target: np.ndarray, start: float, end: float) -> np.ndarray:
        density, texture, sustain = self._profile(start, end)
        if not (density or texture or sustain):
            return target
        result = np.asarray(target, dtype=np.float32).copy()
        # Extra motion and extra notes are different kinds of emphasis.
        # Use actions/second, so a slow double-time passage gets the same
        # treatment as the same music written in single time at twice the BPM.
        phrase = self.phrases.get((start, end))
        pressure = 0.
        if phrase is not None:
            attacks = phrase.locked_rate
            if attacks is None:
                attacks = math.expm1(min(5., float(result[_ATTACKS]))) * phrase.bpm / 60
            pressure = max(0., min(1., (attacks - 4.) / 4.))
        if not self.fixed_attacks:
            density -= .55 * pressure * max(0., density)
            result[_ATTACKS] = max(0.0, float(result[_ATTACKS]) + 0.10 * density)
            result[_OBJECTS] = max(result[_ATTACKS], float(result[_OBJECTS]) + 0.13 * density)
        # Both modes can vary articulation even at identical note counts.
        # Keep Touch and simultaneous-note share under the chart type and
        # difficulty policies. The candidate remains a whole configuration.
        busy = pressure * max(0., texture)
        for index, shift in (
            (_SLIDES, 0.024 * (texture - busy) + 0.038 * sustain),
            (_HOLDS, 0.030 * sustain - 0.026 * texture),
            (_BREAKS, 0.025 * texture),
            (_REPEATS, -0.028 * texture),
            (_MOTION, 0.022 * texture - 0.044 * busy),
        ):
            result[index] = np.clip(result[index] + shift, 0.0, 1.0)
        return result

    def report(self) -> dict:
        return {
            'policy': 'audio_evidence_section_expression_v4',
            'active': any(item.bias or item.texture or item.sustain
                          for item in (*self.sections, *self.phrases.values())),
            'fixed_attacks': self.fixed_attacks,
            'phrases': [
                dict(start_seconds=start, end_seconds=end, bpm=p.bpm,
                     locked_attacks_per_second=p.locked_rate, pulse_per_beat=p.pulse_per_beat,
                     bias_delta=p.bias, texture_delta=p.texture, sustain_delta=p.sustain)
                for (start, end), p in self.phrases.items()
            ],
            'sections': [
                {'start_seconds': section.start, 'end_seconds': section.end,
                 'label': section.label, 'onset': section.onset, 'energy': section.energy,
                 'evidence': section.evidence,
                 'accent': section.accent, 'band_tilt': section.band_tilt,
                 'bias': section.bias, 'texture': section.texture, 'sustain': section.sustain}
                for section in self.sections
            ],
        }


def _summarize(audio: np.ndarray, start: float, end: float, rate: float) -> tuple[float, float, float, float] | None:
    left = max(0, round(start * rate))
    right = max(0, min(len(audio), round(end * rate)))
    frames = audio[left:right, 76:78]
    if not len(frames) or not np.isfinite(frames).all():
        return None
    attacks = np.maximum(frames[:, 0], 0)
    onset = float(np.mean(attacks))
    energy = float(np.median(np.maximum(frames[:, 1], 0)))
    if energy < 0.03:
        return None
    accent = float(np.quantile(attacks, .90))
    # dataset_v2 stores log-power in dB / 80. Use the difference on that
    # scale: an 8 dB change is .1, and common gain cancels out. A softmax
    # over the scaled values would flatten most real timbre changes.
    spectrum = audio[left:right, :64]
    if not len(spectrum) or not np.isfinite(spectrum).all():
        return None
    band_tilt = float(spectrum[:, 43:64].mean(dtype=np.float64)
                      - spectrum[:, :21].mean(dtype=np.float64))
    return onset, energy, accent, band_tilt


def _contrast(value: float, deadband: float) -> float:
    magnitude = min(1.0, max(0.0, (abs(value) - deadband) / (1.0 - deadband)))
    return float(np.copysign(magnitude, value)) if magnitude else 0.0


def _acoustic_sections(audio, spans, rate):
    """Use stable windows in missing roles without assigning semantic labels."""
    for start, end, label in spans:
        if end - start < 2:
            continue
        count = math.ceil((end - start) / _ACOUSTIC_WINDOW_SECONDS)
        edges = np.linspace(start, end, count + 1).tolist()
        for left, right in zip(edges, edges[1:]):
            summary = _summarize(audio, left, right, rate)
            if summary is not None:
                yield _Section(left, right, label, *summary, evidence='acoustic_only')


def _phrase_dynamics(audio, phrases, sections, evidence, rate):
    """Measure rises and releases inside a section on the actual phrase grid."""
    if not phrases or not sections:
        return {}
    from rhythm_evidence import onset_evidence, onset_peaks

    if evidence is None:
        evidence = onset_evidence(audio, rate)
    if len(evidence) != len(audio):
        raise ValueError('节奏证据与音频特征长度不一致')
    groups = {}
    for item in phrases:
        start, end = item['start_seconds'], item['end_seconds']
        duration = end - start
        if item.get('silence') or duration < _MIN_SECTION_SECONDS or not item.get('source_events', True):
            continue
        # Do not transfer a rise across a structural boundary or into padding.
        group = next((i for i, s in enumerate(sections)
                      if min(end, s.end) - max(start, s.start) >= .7 * duration), None)
        if group is None:
            continue
        summary = _summarize(audio, start, end, rate)
        if summary is None:
            continue
        cells = item.get('cells')
        # Fit may change BPM within one phrase. Divide its exact beat span
        # by elapsed time rather than extrapolating from the opening tempo.
        beats = (float(Fraction(cells[-1]['end_beat']) - Fraction(cells[0]['beat']))
                 if cells else duration * item['bpm'] / 60)
        if beats <= 0 or not math.isfinite(beats):
            continue
        raw = evidence[max(0, round(start * rate)):round(end * rate)]
        pulse = float(raw[onset_peaks(raw, rate)].sum()) / beats
        locked = len(item['source_events']) / duration if 'source_events' in item else None
        groups.setdefault(group, []).append(((start, end), 60 * beats / duration, locked,
                                             (*summary, pulse)))
    result = {}
    for rows in groups.values():
        values = np.array([r[3] for r in rows])
        # Saturate outliers and give tiny changes in a compressed mix a
        # neutral zone. Onset and RMS stay in their original log1p units.
        spread = np.quantile(values, .9, axis=0) - np.quantile(values, .1, axis=0)
        scale = np.maximum(spread, [.10, .35, .20, .10, .50])
        relative = np.clip((values - np.median(values, axis=0)) / scale, -1., 1.)
        for (key, bpm, locked, metrics), (onset, energy, accent, tilt, pulse) in zip(rows, relative):
            density = _contrast(.45 * pulse + .35 * onset + .12 * accent + .08 * energy, .10)
            texture = _contrast(.26 * pulse + .44 * accent + .30 * tilt, .10)
            sustain = _contrast(.55 * energy - .20 * onset - .25 * pulse, .12)
            result[key] = _Phrase(bpm, locked, metrics[-1], .55 * density,
                                  .55 * texture, .55 * sustain)
    return result


def anchor_section_repeats(audio, segments, sections, *, rate):
    """Prefer the matching position of an acoustically supported verse/chorus reprise."""
    anchors = {'verse': [], 'chorus': []}
    occurrences = {}
    for index, segment in enumerate(segments):
        label = segment.get('semantic_label')
        if label not in anchors or segment.get('silence'):
            continue
        start, end = segment['start_seconds'], segment['end_seconds']
        width = end - start
        intervals = [item for item in sections if item['label'] == label
                     and min(end, item['end_seconds']) - max(start, item['start_seconds']) >= .65 * width]
        if width <= 0 or not intervals:
            continue
        occurrence = intervals[0]['start_seconds']
        span = intervals[0]['end_seconds'] - occurrence
        phase = ((start + end) / 2 - occurrence) / span
        occurrences[index] = label, occurrence
        frames = audio[max(0, round(start * rate)):max(0, round(end * rate)), 64:78]
        if len(frames) < 8:
            continue
        energy = float(np.median(frames[:, 13]))
        profile = np.asarray([part.mean(axis=0) for part in np.array_split(frames, 8)])
        chroma = profile[:, :12]
        attacks = np.maximum(profile[:, 12], 0)
        chroma_norm = np.linalg.norm(chroma)
        attack_norm = np.linalg.norm(attacks)
        if energy < .03 or chroma_norm < 1e-6:
            continue
        chroma = chroma / chroma_norm
        attacks = attacks / attack_norm if attack_norm >= .02 else None
        matches = []
        for j, other_occurrence, other_phase, other_span, other_width, other_energy, other_chroma, other_attacks in anchors[label]:
            gap = abs(phase - other_phase) * min(span, other_span)
            if other_occurrence == occurrence or gap > .25 * min(width, other_width):
                continue
            if abs(energy - other_energy) >= .25 or (attacks is None) != (other_attacks is None):
                continue
            attack_similarity = float(attacks @ other_attacks) if attacks is not None else 1.0
            if attack_similarity < .80:
                continue
            similarity = float(np.vdot(chroma, other_chroma))
            if similarity < .96:
                if attacks is None or attack_similarity < .88:
                    continue
                similarity = max(
                    float(np.vdot(np.roll(chroma, shift, axis=1), other_chroma))
                    for shift in (1, 11, 2, 10)
                )
                if similarity < .96:
                    continue
            matches.append((gap, -similarity, -j))
        if matches:
            segment['repeated_from'] = -min(matches)[2]
            segment['repeat_evidence'] = 'label_phase_acoustics'
        elif segment.get('repeated_from') in occurrences:
            other_label, other_occurrence = occurrences[segment['repeated_from']]
            if other_label != label or other_occurrence != occurrence:
                segment['repeated_from'] = None
        anchors[label].append((index, occurrence, phase, span, width, energy, chroma, attacks))


def build_section_expression(audio: np.ndarray, sections: list[dict], *, fit: bool = False,
                             sample_rate: int = 22050, hop_length: int = 256,
                             phrases=None, evidence=None) -> SectionExpression:
    """Compare real labels and separate transient density from arrangement color."""
    neutral = SectionExpression(fixed_attacks=fit)
    audio = np.asarray(audio)
    if audio.ndim != 2 or audio.shape[1] < 78 or not len(audio):
        return neutral
    rate = sample_rate / hop_length
    duration = len(audio) / rate
    labelled, spans, missing = [], [], []
    cursor = 0.
    for item in sorted(sections or (), key=lambda item: item['start_seconds']):
        label = item['label']
        start = max(cursor, float(item['start_seconds']))
        end = min(duration, float(item['end_seconds']))
        if not np.isfinite(start + end) or end <= start:
            continue
        if start > cursor:
            spans.append((cursor, start, 'unknown'))
            missing.append((cursor, start, 'unknown'))
        spans.append((start, end, label if label in _MUSIC_LABELS else 'unknown'))
        if label not in _MUSIC_LABELS:
            missing.append((start, end, 'unknown'))
        elif end - start >= _MIN_SECTION_SECONDS:
            summary = _summarize(audio, start, end, rate)
            if summary is not None:
                labelled.append(_Section(start, end, label, *summary))
        cursor = end
    if cursor < duration:
        spans.append((cursor, duration, 'unknown'))
        missing.append((cursor, duration, 'unknown'))
    if len({section.label for section in labelled}) < 2:
        labelled = []
        missing = spans
    observed = sorted([*labelled, *_acoustic_sections(audio, missing, rate)],
                      key=lambda section: section.start)
    dynamics = _phrase_dynamics(audio, phrases, observed, evidence, rate)
    if len(observed) < 2 and not dynamics:
        return neutral

    # Compare sections from this song. A minimum scale prevents small
    # differences in a uniform mix from causing large configuration changes.
    onsets = np.array([section.onset for section in observed])
    energies = np.array([section.energy for section in observed])
    accents = np.array([section.accent for section in observed])
    tilts = np.array([section.band_tilt for section in observed])
    onset_scale = max(0.080, float(np.ptp(onsets)))
    energy_scale = max(0.35, float(np.ptp(energies)))
    accent_scale = max(0.14, float(np.ptp(accents)))
    tilt_scale = max(0.10, float(np.ptp(tilts)))
    fallback_center = tuple(float(np.median(values)) for values in (onsets, energies, accents, tilts))
    result = []
    for section in observed:
        gain = .55
        center = fallback_center
        if section.evidence == 'labelled':
            opposite = {'verse': 'chorus', 'chorus': 'verse'}.get(section.label)
            others = [item for item in labelled if item.label == opposite]
            if not others:
                others = [item for item in labelled if item.label != section.label]
            other = min(others, key=lambda item: abs(section.midpoint - item.midpoint))
            center = other.onset, other.energy, other.accent, other.band_tilt
            gain = 1.
        onset = (section.onset - center[0]) / onset_scale
        energy = (section.energy - center[1]) / energy_scale
        accent = (section.accent - center[2]) / accent_scale
        tilt = (section.band_tilt - center[3]) / tilt_scale
        # A loud sustain can change the arrangement without speeding up the
        # chart. Contrast in the accents or band balance can distinguish two
        # otherwise equally dense sections.
        bias = _contrast(0.69 * onset + 0.16 * accent + 0.15 * energy, 0.16)
        if energy * onset < -.15:
            bias *= .5
        texture = _contrast(0.24 * onset + 0.42 * accent + 0.34 * tilt, 0.12)
        sustain = _contrast(0.55 * energy - 0.24 * onset - 0.21 * accent, 0.17)
        result.append(_Section(section.start, section.end, section.label,
                               section.onset, section.energy, section.accent,
                               section.band_tilt, gain * bias, gain * texture, gain * sustain,
                               section.evidence))
    return SectionExpression(tuple(result), fixed_attacks=fit, phrases=dynamics)
