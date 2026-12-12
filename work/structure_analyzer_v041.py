"""Functional structure inference with vendored All-In-One 1.1.0."""
from __future__ import annotations
import hashlib,json,math
from pathlib import Path
import numpy as np

VENDOR=Path(__file__).with_name('vendor-structure')
MODEL='harmonix-fold0'
ANALYZER='allin1-1.1.0-harmonix-fold0-mct-torch-na'
LABELS=('unknown','start','end','intro','outro','break','bridge','inst','solo','verse','chorus')
ROLE_INDEX={name:i for i,name in enumerate(LABELS)}
_MODEL_CACHE={}
_DEMUCS_CACHE={}


def _sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def _filterbank(sr=44100,n_fft=2048):
    bins=np.fft.rfftfreq(n_fft,1/sr)
    lo=math.ceil(12*math.log2(30/440));hi=math.floor(12*math.log2(17000/440))
    freq=440*2**(np.arange(lo,hi+1)/12)
    points=np.unique(np.abs(bins[:,None]-freq[None,:]).argmin(0))
    bank=np.zeros((len(bins),len(points)-2),np.float32)
    for col,(left,center,right) in enumerate(zip(points,points[1:],points[2:])):
        if center>left:bank[left:center+1,col]=np.linspace(0,1,center-left+1)
        if right>center:bank[center:right+1,col]=np.linspace(1,0,right-center+1)
    bank/=np.maximum(bank.sum(0,keepdims=True),1)
    if bank.shape[1]!=81:raise RuntimeError(f'All-In-One filterbank expected 81 bins, got {bank.shape[1]}')
    return bank


def _spectrogram_audio(audio,sr):
    from scipy.signal import resample_poly
    audio=np.asarray(audio,dtype=np.float32)
    if audio.ndim==2:audio=audio.mean(1)
    if sr!=44100:
        divisor=math.gcd(sr,44100);audio=resample_poly(audio,44100//divisor,sr//divisor).astype(np.float32)
    import torch
    window=torch.hann_window(2048,periodic=True)
    values=torch.stft(torch.from_numpy(audio),2048,441,2048,window,center=True,return_complex=True).abs().T.numpy()
    return np.log1p(values@_filterbank()).astype(np.float32)


def _demix_spectrograms(audio,device):
    from structure_runtime import prepare_structure_runtime
    prepare_structure_runtime(VENDOR)
    import soundfile as sf
    from scipy.signal import resample_poly
    import torch
    from demucs.pretrained import get_model
    from demucs.apply import apply_model
    model=_DEMUCS_CACHE.get('htdemucs')
    if model is None:
        model=get_model('htdemucs');model.eval().cpu();_DEMUCS_CACHE['htdemucs']=model
    wav,sr=sf.read(audio,dtype='float32',always_2d=True)
    if sr!=model.samplerate:
        divisor=math.gcd(sr,model.samplerate)
        wav=resample_poly(wav,model.samplerate//divisor,sr//divisor,axis=0).astype(np.float32)
    if wav.shape[1]==1 and model.audio_channels==2:wav=np.repeat(wav,2,axis=1)
    elif wav.shape[1]!=model.audio_channels:wav=wav[:,:model.audio_channels]
    mix=torch.from_numpy(wav.T.copy());ref=mix.mean(0)
    mean=ref.mean();std=ref.std().clamp_min(1e-8);mix=(mix-mean)/std
    with torch.inference_mode():
        sources=apply_model(model,mix[None],device=device,shifts=1,split=True,
                            overlap=.25,progress=False,num_workers=0)[0].cpu()
    sources=sources*std+mean;model.cpu()
    if device=='cuda':torch.cuda.empty_cache()
    by_name={name:sources[i].mean(0).numpy() for i,name in enumerate(model.sources)}
    return np.stack([_spectrogram_audio(by_name[name],model.samplerate)
                     for name in ('bass','drums','other','vocals')])


def analyze(audio,cache,device='cuda'):
    audio=Path(audio).resolve();cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    digest=_sha256(audio);output=cache/f'{digest}.structure.json'
    if output.is_file():
        value=json.loads(output.read_text(encoding='utf-8'))
        if value.get('analyzer')==ANALYZER:return value
    from structure_runtime import prepare_structure_runtime
    prepare_structure_runtime(VENDOR)
    spec=_demix_spectrograms(audio,device)
    length=min(map(len,spec));spec=spec[:,:length]
    from allin1.models import load_pretrained_model
    from allin1.postprocessing import postprocess_functional_structure
    key=(str((cache/'models').resolve()),device)
    model=_MODEL_CACHE.get(key)
    if model is None:
        model=load_pretrained_model(MODEL,cache_dir=cache/'models',device=device)
        model.eval();_MODEL_CACHE[key]=model
    import torch
    with torch.inference_mode():logits=model(torch.from_numpy(spec).unsqueeze(0).to(device))
    predicted=postprocess_functional_structure(logits,model.cfg)
    segments=[dict(start_seconds=float(s.start),end_seconds=float(s.end),label=str(s.label).lower()) for s in predicted]
    if not segments or all(s['label'] in ('unknown','start','end') for s in segments):
        raise RuntimeError('结构模型未产生可用音乐段落标签；拒绝伪造主副歌')
    value=dict(analyzer=ANALYZER,audio_sha256=digest,model=MODEL,segments=segments)
    temp=output.with_suffix('.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(output)
    return value


def dominant_role(segments, start, end):
    """Return the role covering at least half the interval, including split spans."""
    duration = end - start
    if not math.isfinite(duration) or duration <= 0:
        return 'unknown'
    overlap_by_role = {}
    midpoint_label = 'unknown'
    midpoint = (start + end) / 2
    for section in segments:
        left, right = section['start_seconds'], section['end_seconds']
        overlap = min(end, right) - max(start, left)
        if overlap <= 0:
            continue
        label = section['label'] if section['label'] in ROLE_INDEX else 'unknown'
        overlap_by_role[label] = overlap_by_role.get(label, 0.0) + overlap
        if left <= midpoint < right:
            midpoint_label = label
    if not overlap_by_role:
        return 'unknown'
    role, support = max(overlap_by_role.items(), key=lambda item: (item[1], item[0] == midpoint_label))
    return role if support + 1e-9 >= duration * 0.5 else 'unknown'


def align(segments,times):
    return np.asarray([ROLE_INDEX[dominant_role(segments,start,end)] for start,end in times],np.int64)

