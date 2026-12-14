"""Write the song package's MP3 while preserving the decoded timeline."""
from pathlib import Path
import shutil

import numpy as np
import soundfile as sf


_MP3_SAMPLE_RATES = (8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000)


class _SequentialMP3Reader(sf.SoundFile):
    def seekable(self):
        # SoundFile otherwise seeks to synchronize its read/write cursors
        # after every read, discarding mpg123's frame history at block edges.
        return False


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
    width=min(frames,rate//2)
    search=min(max(1,rate//200),width//4)
    starts=sorted({0,(frames-width)//2,frames-width}) if search else []
    segments={start:np.empty_like(audio[start:start+width]) for start in starts}
    with _SequentialMP3Reader(destination, mode='r') as encoded:
        if encoded.samplerate!=rate or encoded.frames!=frames:
            raise ValueError('MP3 解码时长与输入音频不一致')
        if encoded.channels!=audio.shape[1]:
            raise ValueError('MP3 解码声道数与输入音频不一致')
        # Decode from the start. Some MPEG decoders cannot reconstruct the
        # bit reservoir after an arbitrary seek near the last padded frame.
        block_size=65536
        for offset in range(0,frames,block_size):
            stop=min(offset+block_size,frames)
            block=encoded.read(stop-offset,dtype='float32',always_2d=True)
            if len(block)!=stop-offset:
                raise ValueError('MP3 解码时长与输入音频不一致')
            for start,segment in segments.items():
                begin,end=max(offset,start),min(stop,start+width)
                if begin<end:segment[begin-start:end-start]=block[begin-offset:end-offset]
        if len(encoded.read(1)):
            raise ValueError('MP3 解码时长与输入音频不一致')
    for start,segment in segments.items():
        reference=audio[start:start+width]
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
        try:
            _verify_timing(audio,rate,destination)
        except (ValueError,sf.LibsndfileError):
            # The default encoder can produce frames that mpg123 cannot
            # decode cleanly even when the gapless header gives the right
            # length. Re-encode the original PCM with a larger CBR budget,
            # then require the same actual decode and alignment checks.
            with destination.open('wb+') as retry:
                sf.write(retry,audio,rate,format='MP3',subtype='MPEG_LAYER_III',
                         bitrate_mode='CONSTANT',compression_level=.2)
            _verify_timing(audio,rate,destination)
    except Exception:
        destination.unlink(missing_ok=True)
        raise
