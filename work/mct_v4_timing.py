"""Global periodicity candidates, independent of the old 120 BPM prior.

This estimates a constant tempo and beat phase, NOT semantic downbeats or a
variable-tempo map. Candidate strength and ambiguity are always returned.
"""
import numpy as np
from scipy.signal import find_peaks
from mct_v4_core import SR,HOP


def detect_timing(audio, requested_bpm=0, requested_offset=None):
    onset=np.expm1(np.maximum(np.asarray(audio[:,76],dtype=np.float64),0))
    if len(onset)<16 or onset.max()<1e-7:
        raise ValueError('音频没有足够节奏信息；请填写 BPM 和偏移或换有效音频')
    onset=np.minimum(onset,np.quantile(onset,.99))
    centered=(onset-onset.mean())*np.hanning(len(onset))
    n=min(2**20,2**int(np.ceil(np.log2(len(onset)*16))))
    spectrum=np.abs(np.fft.rfft(centered,n=n))
    frequencies=np.fft.rfftfreq(n,HOP/SR)*60
    peaks,_=find_peaks(spectrum)
    peaks=[i for i in peaks if 60<=frequencies[i]<=260]
    if not peaks:raise ValueError('无法估计稳定 BPM，请手填')
    ranked=sorted(peaks,key=lambda i:spectrum[i],reverse=True)
    selected=[]
    for index in ranked:
        if all(abs(frequencies[index]-frequencies[j])>2 for j in selected):selected.append(index)
        if len(selected)==5:break
    detected=float(frequencies[selected[0]])
    if abs(detected-round(detected))<.025:detected=float(round(detected))
    bpm=float(requested_bpm or detected)
    if not np.isfinite(bpm) or bpm<=0:raise ValueError('BPM 必须是有限正数')
    t=np.arange(len(centered))*HOP/SR
    coefficient=np.sum(centered*np.exp(-2j*np.pi*(bpm/60)*t))
    phase=float((-np.angle(coefficient)/(2*np.pi))%1)
    offset=float(requested_offset) if requested_offset is not None else phase*60/bpm
    ratio=float(spectrum[selected[0]]/max(spectrum[selected[1]],1e-9)) if len(selected)>1 else 1.
    return dict(bpm=bpm,offset=offset,detected_bpm=detected,
                source='manual' if requested_bpm and requested_offset is not None else 'global_onset_periodicity',
                candidates=[dict(bpm=float(frequencies[i]),relative_strength=float(spectrum[i]/spectrum[selected[0]])) for i in selected],
                peak_ratio=ratio,ambiguous=ratio<1.35,needs_beat_review=not requested_bpm or requested_offset is None,
                limitation='恒定 BPM/拍相位估计，不代表已识别小节首拍或变速地图')
