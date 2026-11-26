"""Audio evidence for the relative expression of labelled verse/chorus sections."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# V4's retrieval vector measures attacks and objects in log1p units and
# Slides as a share of all objects. These caps keep the model and quality
# envelope in charge of the arrangement.
_FEATURE_LIMITS = ((0, 0.10), (1, 0.13), (2, 0.022))
_MIN_SECTION_SECONDS = 0.75


@dataclass(frozen=True)
class _Section:
    start: float
    end: float
    label: str
    onset: float
    energy: float
    band_tilt: float = 0.0
    bias: float = 0.0

    @property
    def midpoint(self) -> float:
        return (self.start + self.end) * 0.5


@dataclass(frozen=True)
class SectionExpression:
    sections: tuple[_Section, ...] = ()

    def bias_for(self, start: float, end: float) -> float:
        """Only well-labelled spans receive an interpolated section bias."""
        duration = end - start
        if not np.isfinite(duration) or duration <= 0:
            return 0.0
        covered = 0.0
        weighted = 0.0
        for section in self.sections:
            overlap = max(0.0, min(end, section.end) - max(start, section.start))
            covered += overlap
            weighted += overlap * section.bias
        if covered < duration * 0.7:
            return 0.0
        return float(np.clip(weighted / duration, -1.0, 1.0))

    def apply(self, target: np.ndarray, start: float, end: float) -> np.ndarray:
        bias = self.bias_for(start, end)
        if not bias:
            return target
        result = np.asarray(target, dtype=np.float32).copy()
        for index, limit in _FEATURE_LIMITS:
            result[index] = max(0.0, float(result[index]) + bias * limit)
        result[2] = min(result[2], 1.0)
        return result

    def report(self) -> dict:
        return {
            'policy': 'audio_evidence_section_expression_v1',
            'active': any(section.bias for section in self.sections),
            'sections': [
                {'start_seconds': section.start, 'end_seconds': section.end,
                 'label': section.label, 'onset': section.onset, 'energy': section.energy,
                 'band_tilt': section.band_tilt,
                 'bias': section.bias}
                for section in self.sections
            ],
        }


def _summarize(audio: np.ndarray, start: float, end: float, rate: float) -> tuple[float, float, float] | None:
    left = max(0, round(start * rate))
    right = min(len(audio), round(end * rate))
    frames = audio[left:right, 76:78]
    if not len(frames) or not np.isfinite(frames).all():
        return None
    onset = float(np.mean(np.maximum(frames[:, 0], 0)))
    energy = float(np.median(np.maximum(frames[:, 1], 0)))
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
    return onset, energy, band_tilt


def build_section_expression(audio: np.ndarray, sections: list[dict], *, fit: bool = False,
                             sample_rate: int = 22050, hop_length: int = 256) -> SectionExpression:
    """Compare labelled roles within the current song using native audio features."""
    if fit or not sections:
        return SectionExpression()
    audio = np.asarray(audio)
    if audio.ndim != 2 or audio.shape[1] < 78 or not len(audio):
        return SectionExpression()
    rate = sample_rate / hop_length
    duration = len(audio) / rate
    observed = []
    for item in sections:
        label = item['label']
        if label not in ('verse', 'chorus'):
            continue
        start = max(0.0, float(item['start_seconds']))
        end = min(duration, float(item['end_seconds']))
        if not np.isfinite(start + end) or end - start < _MIN_SECTION_SECONDS:
            continue
        summary = _summarize(audio, start, end, rate)
        if summary is None:
            continue
        onset, energy, band_tilt = summary
        observed.append(_Section(start, end, label, onset, energy, band_tilt))
    by_role = {label: [section for section in observed if section.label == label]
               for label in ('verse', 'chorus')}
    if not by_role['verse'] or not by_role['chorus']:
        return SectionExpression()

    # Scale within a song but retain a minimum useful difference. Tiny changes
    # between similarly paced sections should not create fake contrast.
    onsets = np.array([section.onset for section in observed])
    energies = np.array([section.energy for section in observed])
    tilts = np.array([section.band_tilt for section in observed])
    onset_scale = max(0.15, float(np.ptp(onsets)))
    energy_scale = max(0.35, float(np.ptp(energies)))
    tilt_scale = max(0.08, float(np.ptp(tilts)))
    result = []
    for section in observed:
        others = by_role['verse' if section.label == 'chorus' else 'chorus']
        other = min(others, key=lambda item: abs(section.midpoint - item.midpoint))
        motion = (section.onset - other.onset) / onset_scale
        energy = (section.energy - other.energy) / energy_scale
        spectrum = (section.band_tilt - other.band_tilt) / tilt_scale
        evidence = 0.45 * motion + 0.30 * energy + 0.25 * spectrum
        # Rhythm and energy can disagree. A moderate deadband avoids treating
        # loud sustained vocals as a command to increase note density.
        active = min(1.0, max(0.0, (abs(evidence) - 0.2) / 0.8))
        bias = float(np.copysign(active, evidence)) if active else 0.0
        # Silence retains the ordinary silence handling in the generator.
        if section.energy < 0.03:
            bias = 0.0
        result.append(_Section(section.start, section.end, section.label,
                               section.onset, section.energy, section.band_tilt, bias))
    return SectionExpression(tuple(result))
