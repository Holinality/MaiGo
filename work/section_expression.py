"""Translate labelled sections into bounded density and configuration targets."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


_MIN_SECTION_SECONDS = 0.75
_ATTACKS, _OBJECTS = 0, 1
_SLIDES, _HOLDS, _BREAKS, _REPEATS, _MOTION = 2, 3, 8, 9, 10
_MUSIC_LABELS = {'verse', 'chorus', 'bridge', 'inst', 'solo'}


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

    @property
    def midpoint(self) -> float:
        return (self.start + self.end) * 0.5


@dataclass(frozen=True)
class SectionExpression:
    sections: tuple[_Section, ...] = ()
    fixed_attacks: bool = False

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
        return density / duration, texture / duration, sustain / duration

    def bias_for(self, start: float, end: float) -> float:
        return self._profile(start, end)[0]

    def apply(self, target: np.ndarray, start: float, end: float) -> np.ndarray:
        density, texture, sustain = self._profile(start, end)
        if not (density or texture or sustain):
            return target
        result = np.asarray(target, dtype=np.float32).copy()
        if not self.fixed_attacks:
            result[_ATTACKS] = max(0.0, float(result[_ATTACKS]) + 0.10 * density)
            result[_OBJECTS] = max(0.0, float(result[_OBJECTS]) + 0.13 * density)
        # Both modes can vary articulation even at identical note counts.
        # Keep Touch and simultaneous-note share under the chart type and
        # difficulty policies. The candidate remains a whole configuration.
        for index, shift in (
            (_SLIDES, 0.024 * texture + 0.038 * sustain),
            (_HOLDS, 0.030 * sustain - 0.026 * texture),
            (_BREAKS, 0.025 * texture),
            (_REPEATS, -0.028 * texture),
            (_MOTION, 0.022 * texture),
        ):
            result[index] = np.clip(result[index] + shift, 0.0, 1.0)
        return result

    def report(self) -> dict:
        return {
            'policy': 'audio_evidence_section_expression_v2',
            'active': any(section.bias or section.texture or section.sustain for section in self.sections),
            'fixed_attacks': self.fixed_attacks,
            'sections': [
                {'start_seconds': section.start, 'end_seconds': section.end,
                 'label': section.label, 'onset': section.onset, 'energy': section.energy,
                 'accent': section.accent, 'band_tilt': section.band_tilt,
                 'bias': section.bias, 'texture': section.texture, 'sustain': section.sustain}
                for section in self.sections
            ],
        }


def _summarize(audio: np.ndarray, start: float, end: float, rate: float) -> tuple[float, float, float, float] | None:
    left = max(0, round(start * rate))
    right = min(len(audio), round(end * rate))
    frames = audio[left:right, 76:78]
    if not len(frames) or not np.isfinite(frames).all():
        return None
    attacks = np.maximum(frames[:, 0], 0)
    onset = float(np.mean(attacks))
    energy = float(np.median(np.maximum(frames[:, 1], 0)))
    if energy < 0.03:
        return None
    accent = float(np.quantile(attacks, .90))
    # Aurora-style low/mid/high balance, computed from the existing 64-band
    # log-mel frame. Only within-song relative tilt is retained; no global
    # loudness or genre rule is introduced.
    spectrum = audio[left:right, :64]
    if not len(spectrum) or not np.isfinite(spectrum).all():
        return None
    # log-mel values are normally negative because they are relative to the
    # loudest frame. Softmax over the three band means preserves their relative
    # balance without requiring non-negative raw energy.
    band_db = np.asarray([
        np.mean(spectrum[:, :21]),
        np.mean(spectrum[:, 21:43]),
        np.mean(spectrum[:, 43:64]),
    ], dtype=np.float64)
    weights = np.exp((band_db - band_db.max()) / 2.0)
    shares = weights / max(float(weights.sum()), 1e-12)
    band_tilt = float(shares[2] - shares[0])
    return onset, energy, accent, band_tilt


def _contrast(value: float, deadband: float) -> float:
    magnitude = min(1.0, max(0.0, (abs(value) - deadband) / (1.0 - deadband)))
    return float(np.copysign(magnitude, value)) if magnitude else 0.0


def build_section_expression(audio: np.ndarray, sections: list[dict], *, fit: bool = False,
                             sample_rate: int = 22050, hop_length: int = 256) -> SectionExpression:
    """Compare real labels and separate transient density from arrangement color."""
    neutral = SectionExpression(fixed_attacks=fit)
    if not sections:
        return neutral
    audio = np.asarray(audio)
    if audio.ndim != 2 or audio.shape[1] < 78 or not len(audio):
        return neutral
    rate = sample_rate / hop_length
    duration = len(audio) / rate
    observed = []
    for item in sections:
        label = item['label']
        if label not in _MUSIC_LABELS:
            continue
        start = max(0.0, float(item['start_seconds']))
        end = min(duration, float(item['end_seconds']))
        if not np.isfinite(start + end) or end - start < _MIN_SECTION_SECONDS:
            continue
        summary = _summarize(audio, start, end, rate)
        if summary is None:
            continue
        observed.append(_Section(start, end, label, *summary))
    if len({section.label for section in observed}) < 2:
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
    result = []
    for section in observed:
        opposite = {'verse': 'chorus', 'chorus': 'verse'}.get(section.label)
        others = [item for item in observed if item.label == opposite]
        if not others:
            # A labelled instrumental or bridge supplies acoustic context
            # for an isolated chorus. It keeps its actual label.
            others = [item for item in observed if item.label != section.label]
        other = min(others, key=lambda item: abs(section.midpoint - item.midpoint))
        onset = (section.onset - other.onset) / onset_scale
        energy = (section.energy - other.energy) / energy_scale
        accent = (section.accent - other.accent) / accent_scale
        tilt = (section.band_tilt - other.band_tilt) / tilt_scale
        # A loud sustain can change the arrangement without speeding up the
        # chart. Contrast in the accents or band balance can distinguish two
        # otherwise equally dense sections.
        bias = _contrast(0.62 * onset + 0.13 * accent + 0.25 * energy, 0.16)
        if energy * onset < -.15:
            bias *= .5
        texture = _contrast(0.24 * onset + 0.42 * accent + 0.34 * tilt, 0.12)
        sustain = _contrast(0.55 * energy - 0.24 * onset - 0.21 * accent, 0.17)
        result.append(_Section(section.start, section.end, section.label,
                               section.onset, section.energy, section.accent,
                               section.band_tilt, bias, texture, sustain))
    return SectionExpression(tuple(result), fixed_attacks=fit)
