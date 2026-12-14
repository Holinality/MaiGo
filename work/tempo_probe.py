"""Experimental constant-tempo second opinion. Never changes a generation job."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from mct_v4_timing import HOP, SR, detect_timing


def propose(audio, sections, timing):
    """Combine harmonic support in three bands with section boundary phase."""
    def abstain(reason):
        return dict(bpm=timing['bpm'], proposed=False, reason=reason)

    if timing['source'] != 'global_onset_periodicity' or not timing['needs_beat_review']:
        return abstain('not_automatic')
    anchors = np.unique([s['start_seconds'] for s in sections if s['label'] not in ('start', 'end')])
    if len(anchors) < 4 or not np.isfinite(anchors).all():
        return abstain('insufficient_boundaries')
    pool = set()
    for entry in timing['candidates']:
        center = round(entry['bpm'])
        pool.update(range(max(60, center - 3), min(260, center + 3) + 1))
    if not pool:
        return abstain('no_candidates')
    candidates = np.array(sorted(pool))
    # Reuse the Mel and onset lanes used by the normal planner. The probe
    # measures frequency only, never substitutes its own offset or downbeat.
    envelope = np.expm1(audio[:, 76].astype(float))
    mel = audio[:, :64].astype(float)
    flux = np.maximum(np.diff(mel, axis=0, prepend=mel[:1]), 0.)
    size = 2 ** int(np.ceil(np.log2(len(audio) * 8)))
    bins = np.fft.rfftfreq(size, HOP / SR) * 60
    window = np.hanning(len(audio))
    support = []
    for signal in (envelope, flux[:, :12].mean(axis=1), flux[:, 12:].mean(axis=1)):
        signal = np.minimum(signal, np.quantile(signal, .99))
        spectrum = np.abs(np.fft.rfft((signal - signal.mean()) * window, n=size))
        bands = []
        for harmonic in (1, 2, 4):
            magnitude = np.interp(candidates * harmonic, bins, spectrum)
            bands.append(magnitude / max(1e-8, magnitude.max()))
        support.append(.5 * bands[0] + .32 * bands[1] + .18 * bands[2])
    consensus = np.mean(support, axis=0)
    agreement = np.abs(np.exp(2j * np.pi * candidates[:, None] * anchors[None, :] / 60).mean(1))
    winner = np.argmax(consensus * (.4 + .6 * agreement))
    if agreement[winner] < .75 or consensus[winner] < .25:
        return abstain('weak_evidence')
    return dict(bpm=float(candidates[winner]), proposed=True,
                boundary_agreement=float(agreement[winner]), spectral_support=float(consensus[winner]))


def cached_segments(path):
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    cache = Path(__file__).resolve().parents[1] / 'output-mct-v4' / 'structure-cache'
    file = cache / (digest + '.structure.json')
    if not file.is_file():
        return []
    record = json.loads(file.read_bytes())
    return record['segments'] if record.get('audio_sha256') == digest else []


def main():
    from dataset_v2 import extract_audio
    parser = argparse.ArgumentParser(description='实验性恒速 BPM 复核，只读音频及已有的自动段落缓存')
    parser.add_argument('audio', type=Path)
    args = parser.parse_args()
    if not args.audio.is_file():
        parser.error('找不到音频文件')
    sections = cached_segments(args.audio)
    audio = extract_audio(args.audio)
    base = detect_timing(audio)
    print(json.dumps(dict(automatic_bpm=base['bpm'], diagnostic=propose(audio, sections, base),
                          cached_sections=len(sections), requires_review=True), indent=2))


if __name__ == '__main__':
    main()
