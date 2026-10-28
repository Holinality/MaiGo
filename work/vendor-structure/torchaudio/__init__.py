"""Minimal Demucs I/O shim backed by SoundFile; no DSP/model APIs."""
import torch


def load(path):
    import soundfile as sf
    data,rate=sf.read(path,dtype='float32',always_2d=True)
    return torch.from_numpy(data.T.copy()),rate


def save(path,wav,sample_rate,encoding=None,bits_per_sample=16,**_):
    import soundfile as sf
    subtype='FLOAT' if encoding=='PCM_F' else {16:'PCM_16',24:'PCM_24',32:'PCM_32'}.get(bits_per_sample,'PCM_16')
    sf.write(path,wav.detach().cpu().T.numpy(),sample_rate,subtype=subtype)


def set_audio_backend(_):
    return None

