"""Music evidence independent of the source chart or the configuration bank.

The compact 100 Hz envelopes are derived from HTDemucs stems used by the
section model. Labels describe acoustic evidence, not instrument transcriptions.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import os
import tempfile

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

STEM_RATE = 100
STEM_POLICY = 'htdemucs-100hz-v1'
CHANNELS = ('bass_attack','drum_low','drum_mid','drum_high','instrument_attack',
            'vocal_attack','bass_level','drum_level','instrument_level','vocal_level')


def _scale(values, floor=1e-5):
    # Avoid normalizing tiny stem bleed or isolated numerical spikes to unity.
    peak = np.max(values, axis=0)
    scale = np.maximum(np.quantile(values, .985, axis=0), peak * .20)
    return np.clip(values / np.maximum(floor, scale), 0., 1.4).astype(np.float32)


def stem_envelopes(spec):
    """Compress synchronized bass, drum, accompaniment and vocal log spectra."""
    spec = np.asarray(spec, dtype=np.float32)
    if spec.ndim != 3 or spec.shape[0]!=4 or spec.shape[2]!=81 or not spec.shape[1]:
        raise ValueError('Expected four 81-bin stem spectra')
    if not np.isfinite(spec).all():
        raise ValueError('Non-finite stem spectra')
    bass, drums, other, vocals = spec

    def attacks(x):
        values = np.zeros(len(x),np.float32)
        change = x[3:] - np.maximum(x[:-3],x[1:-2])
        values[3:] = np.maximum(change,0.).mean(axis=1)
        return values

    bands = (bass,drums[:,:12],drums[:,12:42],drums[:,42:],other,vocals)
    edges = _scale(np.column_stack([attacks(band) for band in bands]),.015)
    volume = _scale(spec.mean(axis=2).T,.06)
    return np.column_stack((edges,volume))


def cached_stems(cache, digest, spec=None):
    path = Path(cache)/f'{digest}.{STEM_POLICY}.npy'
    if spec is None:
        try:
            result = np.load(path,allow_pickle=False)
        except (OSError,EOFError,ValueError):
            return None
        if not isinstance(result,np.ndarray):
            # A mislabeled npz archive is not a valid numeric envelope.
            result.close()
            return None
        if (result.ndim==2 and result.shape[1]==len(CHANNELS) and len(result)
                and result.dtype==np.float32 and np.isfinite(result).all()
                and result.min()>=0 and result.max()<=1.401):
            return result
        return None
    result = stem_envelopes(spec)
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,suffix='.tmp',delete=False) as stream:
        tmp = Path(stream.name)
        try:
            np.save(stream,result,allow_pickle=False)
        except BaseException:
            stream.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)
    return result


def mert_changes(features, rate):
    """Detect short timbre changes using already computed MERT context."""
    if features is None or len(features)<3:
        return None
    # Compare adjacent 100 ms means instead of treating latent dimensions
    # as named instruments. Process once per song, never inside the beam.
    features = np.asarray(features,dtype=np.float32)
    width = max(1,round(rate*.10))
    if len(features)<=width:
        return None
    smooth = uniform_filter1d(features,width,axis=0,mode='nearest')
    delta = np.linalg.norm(smooth[width:]-smooth[:-width],axis=1)
    centers = (np.arange(len(delta))+width/2)/rate
    return centers,_scale(delta)


@dataclass(frozen=True)
class Cue:
    seconds: float
    strength: float
    sustain: float
    drum: float
    bass: float
    change: float
    tags: tuple[str,...]

    def describe(self):
        return dict(seconds=round(self.seconds,6),tags=list(self.tags),
                    strength=round(self.strength,3),sustain=round(self.sustain,3),
                    drum=round(self.drum,3),bass=round(self.bass,3),
                    timbre_change=round(self.change,3))


class MusicTimeline:
    """Independent score and labels for any time, including unselected beats."""
    def __init__(self, audio, onsets, rate, stems=None, mert=None):
        self.rate = float(rate)
        self.duration = len(audio)/rate
        if not len(audio) or len(audio)!=len(onsets):
            raise ValueError('Inconsistent audio clock')
        energy = np.maximum(0.,np.asarray(audio[:,77],dtype=float))
        self.floor = max(.03,min(.09,float(np.quantile(energy,.8))*.025))
        self.energy = energy
        self.onsets = np.clip(np.asarray(onsets,dtype=float),0,1)
        self.envelope = np.minimum(1.,energy/max(.10,float(np.quantile(energy,.9))))
        self.held = uniform_filter1d(self.envelope,max(1,round(.24*rate)),mode='nearest')
        self.stems = stems
        if stems is not None and abs(len(stems)/STEM_RATE-self.duration)>.12:
            raise ValueError('Stem timing does not match audio')
        self.mert = mert
        # One bounded cache per song. The same WHEN occurs under many
        # different note layouts, and no cached object holds donor geometry.
        self.cue = lru_cache(maxsize=16384)(self._cue)
        self.landmarks = self._landmarks()

    def _cue(self, seconds):
        i = round(seconds*self.rate)
        if i<0 or i>=len(self.energy) or self.energy[i]<self.floor:
            return Cue(seconds,0.,0.,0.,0.,0.,('quiet',))
        r=max(1,round(.031*self.rate))
        onset = float(max(self.onsets[max(0,i-r):i+r+1]))
        change = float(np.interp(seconds,*self.mert)) if self.mert is not None else 0.
        strength = onset
        sustain = float(self.held[i]) * max(0.,1.-onset)
        drum = bass = 0.
        tags = []
        if self.stems is not None:
            ix = round(seconds*STEM_RATE)
            nearby = self.stems[max(0,ix-3):ix+5]
            if len(nearby):
                bass,low,mid,high,other,vocal,*_ = map(float,nearby.max(axis=0))
                tail = self.stems[ix:ix+22,8:10]
                drum = min(1.,max(low,.94*mid,.60*high))
                bass = min(1.,bass)
                if low>=.74:tags.append('low_drum')
                if mid>=.74:tags.append('mid_drum')
                if high>=.78:tags.append('high_drum')
                if bass>=.74:tags.append('bass_attack')
                if max(other,vocal)>=.78:
                    tags.append('vocal_attack' if vocal>other else 'instrument_attack')
                if len(tail)>=15:
                    held = tail.mean(axis=0)
                    sustain = min(1.,float(max(held)))*(1.-.60*drum)
                    if sustain>=.62 and onset<.72:
                        tags.append('vocal_sustain' if held[1]>held[0] else 'instrument_sustain')
                ensemble = drum>=.67 and max(bass,other,vocal)>=.78
                if ensemble:tags.append('ensemble_hit')
                strength = .36*onset+.36*drum+.13*bass+.10*min(1.,max(other,vocal))+.10*ensemble
        if self.mert is not None and change>=.80 and onset>=.32:
            tags.append('timbre_change')
            strength += .065*min(1.,change)
        if onset>=.70:tags.append('transient')
        return Cue(seconds,min(1.,float(strength)),float(sustain),drum,bass,change,tuple(tags))

    def _landmarks(self):
        # Peak extraction is chart-independent. Evaluate labels at the
        # closest transient, not at the beginning of a tolerance plateau.
        novelty = self.onsets.copy()
        if self.stems is not None:
            drums = self.stems[:,1:3].max(axis=1)
            sampled = np.interp(np.arange(len(novelty))/self.rate,np.arange(len(drums))/STEM_RATE,drums)
            novelty = .50*novelty+.50*sampled
        peaks,_ = find_peaks(novelty,height=.28,prominence=.14,distance=max(1,round(.070*self.rate)))
        return tuple(self.cue(float(i/self.rate)) for i in peaks if self.energy[i]>=self.floor)

    def report(self):
        silent = self.energy < self.floor
        # Suppress tiny dips so rests represent actual phrase boundaries.
        edge = np.flatnonzero(np.diff(np.r_[0,silent,0].astype(int))).reshape(-1,2)
        return dict(policy='audio-events-v1',stem_policy=STEM_POLICY if self.stems is not None else None,
                    mert_change=self.mert is not None,seconds=round(self.duration,4),
                    rests=[[round(float(a/self.rate),4),round(float(b/self.rate),4)] for a,b in edge
                           if (b-a)/self.rate>=.18],
                    landmarks=[c.describe() for c in self.landmarks])
