"""Global periodicity candidates, independent of the old 120 BPM prior.

This estimates a constant tempo and beat phase, NOT semantic downbeats or a
variable-tempo map. Candidate strength and ambiguity are always returned.
"""
import numpy as np
from scipy.signal import find_peaks
from mct_v4_core import SR,HOP
from rhythm_evidence import onset_evidence, peak_positions


def detect_timing(audio, requested_bpm=0, requested_offset=None, *, evidence=None):
    if not np.isfinite(requested_bpm) or requested_bpm < 0:
        raise ValueError('BPM 必须是有限正数')
    if requested_offset is not None and not np.isfinite(requested_offset):
        raise ValueError('偏移值必须有限')
    if requested_bpm and requested_offset is not None:
        return dict(bpm=float(requested_bpm), offset=float(requested_offset), detected_bpm=None,
                    source='manual', candidates=[], peak_ratio=None, ambiguous=False, needs_beat_review=False,
                    limitation='使用手填 BPM 和偏移')

    onset = np.asarray(onset_evidence(audio, SR / HOP) if evidence is None else evidence, dtype=np.float64)
    if not len(onset) or onset.max() < .04:
        # The broadband channel remains useful for old features with no RMS
        # lane and for extremely faint audio, where the fused detector gates it.
        onset = np.expm1(np.clip(np.asarray(audio[:, 76], dtype=np.float64), 0, 20))
    positive = onset[onset > 1e-7]
    if len(onset) < 16 or not len(positive):
        raise ValueError('音频没有足够节奏信息；请填写 BPM 和偏移或换有效音频')
    onset=np.minimum(onset,np.quantile(positive,.985))
    centered=(onset-onset.mean())*np.hanning(len(onset))
    n=min(2**20,2**int(np.ceil(np.log2(len(onset)*16))))
    spectrum=np.abs(np.fft.rfft(centered,n=n))
    frequencies=np.fft.rfftfreq(n,HOP/SR)*60
    peaks,_=find_peaks(spectrum)
    peaks=[i for i in peaks if 60<=frequencies[i]<=260]
    ranked=sorted(peaks,key=lambda i:spectrum[i],reverse=True)
    selected=[]
    for index in ranked:
        if all(abs(frequencies[index]-frequencies[j])>2 for j in selected):selected.append(index)
        if len(selected)==5:break
    if not selected and not requested_bpm:
        raise ValueError('无法估计稳定 BPM，请手填')
    peak_indices = np.asarray(selected, dtype=np.int64)
    refined = peak_positions(spectrum, peak_indices) * (frequencies[1] - frequencies[0])
    # Pick the slower pulse only when the waveform also shows a strong
    # independent periodicity nearby; keep both candidates in the report.
    if len(selected)>1:
        fundamental = next((i for i in range(1, len(selected))
                            if abs(2 * refined[i] - refined[0]) <= 1
                            and spectrum[selected[i]] >= .82 * spectrum[selected[0]]), None)
    else:
        fundamental = None
    detected = float(refined[fundamental or 0]) if len(selected) else None
    if detected is not None and abs(detected-round(detected))<.025:detected=float(round(detected))
    bpm=float(requested_bpm or detected)
    t=np.arange(len(centered))*HOP/SR
    coefficient=np.sum(centered*np.exp(-2j*np.pi*(bpm/60)*t))
    phase=float((-np.angle(coefficient)/(2*np.pi))%1)
    offset=float(requested_offset) if requested_offset is not None else phase*60/bpm
    ratio=float(spectrum[selected[0]]/max(spectrum[selected[1]],1e-9)) if len(selected)>1 else 1.
    return dict(bpm=bpm,offset=offset,detected_bpm=detected,
                source='global_onset_periodicity',
                candidates=[dict(bpm=float(value),relative_strength=float(spectrum[i]/spectrum[selected[0]]))
                            for i, value in zip(selected, refined)],
                peak_ratio=ratio,ambiguous=ratio<1.35,needs_beat_review=not requested_bpm or requested_offset is None,
                limitation='恒定 BPM/拍相位估计，不代表已识别小节首拍或变速地图')
