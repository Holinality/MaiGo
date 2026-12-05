"""Acoustic onset evidence on the existing MCT feature clock."""
import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter
from scipy.signal import find_peaks


def onset_evidence(features, frames_per_second):
    """Fuse independent positive Mel flux bands with the original onset track.

    All channels are scaled separately before fusion. A weak high-frequency
    transient is therefore not drowned by a loud low-frequency instrument.
    """
    values = np.asarray(features, dtype=np.float64)
    if not len(values):
        return np.zeros(0, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] < 78 or not np.isfinite(values).all():
        raise ValueError('采音特征形状不正确或包含非有限值')
    mel = values[:, :64]
    lag = 2
    flux = np.zeros_like(mel)
    if len(mel) > lag:
        flux[lag:] = np.maximum(0.0, mel[lag:] - mel[:-lag])
    bands = [np.mean(flux[:, start:stop], axis=1) for start, stop in ((0, 12), (12, 28), (28, 44), (44, 64))]
    bands.append(np.expm1(np.clip(values[:, 76], 0, 20)))
    window = max(3, round(frames_per_second * 0.30) | 1)
    causal = []
    for band in bands:
        novelty = np.maximum(0, band - median_filter(band, size=window, mode='nearest'))
        positive = novelty[novelty > 1e-6]
        if not len(positive):
            causal.append(np.zeros_like(novelty))
            continue
        scale = max(float(np.quantile(positive, .91)), float(novelty.max()) * .08, 1e-6)
        normalized = np.clip(novelty / scale, 0, 1)
        causal.append(maximum_filter1d(normalized, size=3, mode='nearest'))
    spectral = np.stack(causal[:4])
    ordered = np.sort(spectral, axis=0)
    score = .42 * causal[-1] + .35 * ordered[-1] + .23 * ordered[-2]
    energy = np.maximum(values[:, 77], 0)
    floor = max(.015, float(np.quantile(energy, .75)) * .06)
    score *= np.clip(energy / floor, 0, 1)
    return score.astype(np.float32)


def onset_times(evidence, frames_per_second):
    """Return prominent acoustic peaks in seconds for the export report."""
    evidence = np.asarray(evidence)
    if len(evidence) < 3 or float(evidence.max()) < .12:
        return []
    peaks, _ = find_peaks(evidence, height=max(.12, float(np.quantile(evidence, .86))),
                          prominence=.08, distance=max(2, round(.045 * frames_per_second)))
    return [float(index / frames_per_second) for index in peaks]


def grid_evidence(evidence, seconds, frames_per_second, seconds_per_cell):
    """Penalize distance to a transient so adjacent slots do not share full credit."""
    frame = seconds * frames_per_second
    radius = max(1, round(min(.045, seconds_per_cell * .43) * frames_per_second))
    start = max(0, round(frame) - radius)
    stop = min(len(evidence), round(frame) + radius + 1)
    if start >= stop:
        return 0.
    indices = np.arange(start, stop)
    weights = np.maximum(0., 1. - np.abs(indices - frame) / (radius + 1))
    return float(np.max(weights * evidence[start:stop]))


def quiet_frames(features, evidence, frames_per_second):
    """Mark the interior of real rests while protecting faint transients."""
    if features is None or not len(features):
        return np.zeros(0, dtype=bool)
    energy = np.asarray(features)[:, 77]
    floor = min(.075, max(.025, float(np.quantile(energy, .75)) * .025))
    context = max(3, round(frames_per_second * .18) | 1)
    return ((maximum_filter1d(energy, size=context, mode='nearest') < floor)
            & (maximum_filter1d(evidence, size=context, mode='nearest') < .10))
