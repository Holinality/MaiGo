"""Write the song package's MP3 while preserving the decoded timeline."""
from pathlib import Path
import shutil

import numpy as np
import soundfile as sf


_MP3_SAMPLE_RATES = (8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000)


def _read_source(source):
    try:
        return sf.read(source,dtype='float32',always_2d=True)
    except sf.LibsndfileError:
        # Use the same decoder fallback as the generator's audio frontend.
        import librosa
        audio,rate=librosa.load(str(source),sr=None,mono=False)
        return np.atleast_2d(audio).T,rate


def _verify_timing(audio,rate,destination):
    from scipy.signal import correlate
    frames=len(audio)
    with sf.SoundFile(destination) as encoded:
        if encoded.samplerate!=rate or encoded.frames!=frames:
            raise ValueError('MP3 解码时长与输入音频不一致')
        width=min(frames,rate//2)
        search=min(max(1,rate//200),width//4)
        if not search:
            return
        for start in (0,(frames-width)//2,frames-width):
            reference=audio[start:start+width]
            encoded.seek(start)
            segment=encoded.read(width,dtype='float32',always_2d=True)
            channel=int(np.argmax(np.std(reference,axis=0)))
            x=reference[:,channel]-reference[:,channel].mean()
            y=segment[:,channel]-segment[:,channel].mean()
            if np.linalg.norm(x)<1e-6:
                continue
            center=width-1
            scores=correlate(y,x)[center-search:center+search+1]
            if abs(int(np.argmax(scores))-search)>1:
                raise ValueError('MP3 转码改变了音频时间轴')


def write_track_mp3(source,destination):
    """Copy an existing MP3, or encode and verify a gapless MP3."""
    source,destination=Path(source),Path(destination)
    try:
        info=sf.info(source)
    except sf.LibsndfileError:
        info=None
    is_mp3=info is not None and info.subtype=='MPEG_LAYER_III'

    stream=destination.open('xb+')
    try:
        with stream:
            if is_mp3:
                with source.open('rb') as original:
                    shutil.copyfileobj(original,stream)
                return
            audio,rate=_read_source(source)
            if audio.shape[1]>2:
                audio=audio.mean(axis=1,keepdims=True)
            if rate not in _MP3_SAMPLE_RATES:
                import librosa
                mp3_rate=min(_MP3_SAMPLE_RATES,key=lambda value:abs(value-rate))
                audio=librosa.resample(audio,orig_sr=rate,target_sr=mp3_rate,axis=0)
                rate=mp3_rate
            if not len(audio):
                raise ValueError('输入音频为空')
            sf.write(stream,audio,rate,format='MP3',subtype='MPEG_LAYER_III')
        _verify_timing(audio,rate,destination)
    except Exception:
        destination.unlink(missing_ok=True)
        raise
