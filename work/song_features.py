"""Shared, chart-independent inputs for the whole-song DX planner."""
import numpy as np
import torch

from dataset_v2 import SR, HOP
from music_fusion import sixteenth_clock


def meter_audio(audio, intervals, cells=None):
    """Three acoustic descriptors at each of 16 real subdivisions per bar."""
    edges = sixteenth_clock(intervals, cells)
    rate = SR / HOP
    # Fractional sample positions within each bin work with short/partial bars.
    start, end = edges[:, :-1], edges[:, 1:]
    times = start[..., None] + (end - start)[..., None] * np.arange(8) / 8
    ix = np.rint(times * rate).astype(np.int64)
    valid = (times >= 0) & (ix < len(audio)) & (end > start)[..., None]
    values = np.asarray(audio[ix.clip(0, len(audio)-1), 76:79], np.float32)
    values[~valid] = 0.
    # Onset peak, RMS mean and spectral flux proxy from centroid motion.
    return np.stack((values[..., 0].max(2), values[..., 1].mean(2),
                     np.ptp(values[..., 2], axis=2)), axis=-1).reshape(len(edges), 48)


def bar_metadata(times, level, difficulty):
    times = np.asarray(times, dtype=np.float64)
    duration = np.clip(times[:, 1] - times[:, 0], .6, 12.)
    tempo = np.log2(240. / duration)
    return np.stack((tempo/9., np.full_like(tempo, float(level)/15.),
                     np.full_like(tempo, int(difficulty)/7.),
                     np.arange(len(times))/max(1, len(times)-1),
                     np.zeros_like(tempo)), axis=1).astype(np.float32)


@torch.no_grad()
def song_features(base, bars, mert, meta, meter, valid):
    """Use the pretrained encoders. Never pass target notes or decoder state."""
    pad = ~valid
    def encode(projection, encoder, value, offset=0.):
        z = projection(value.float().masked_fill(pad[..., None], 0.)) + offset
        return encoder(base.audio_pos(z), src_key_padding_mask=pad)
    native = encode(base.bar_project, base.bar_encoder, bars, base.metadata(meta.float()))
    semantics = encode(base.mert_bar_project, base.mert_bar_encoder, mert)
    # Metadata gets an explicit path since the old projection attenuates level.
    level = (meta[..., 1:2] - .67) * 4
    tempo = (meta[..., :1] - .80) * 12
    extra = torch.cat([level, tempo, meta[..., 2:4]], dim=-1)
    return torch.cat((native, semantics, bars.float(), meter.float(), extra.float()),
                     dim=-1).masked_fill(pad[..., None], 0.)
