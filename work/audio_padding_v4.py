"""Length-aware local frontend; no padding participates in GroupNorm.

Inspired by the reference project's per-sample local pooling contract, not
copied code. MCT uses strided convolutions and GroupNorm rather than pooling:
cropping after the frontend is too late, because normalization already saw
the padded frames. Equal-length examples are grouped to retain batched CUDA.
"""
import torch
from torch.nn.utils.rnn import pad_sequence

LEGACY_AUDIO='batch-padded-v1'
LENGTH_AWARE_AUDIO='valid-length-v2'
DUAL_LENGTH_AWARE_AUDIO='native-mert-valid-length-v3'


def validate_audio_policy(policy):
    if policy not in (LEGACY_AUDIO,LENGTH_AWARE_AUDIO,DUAL_LENGTH_AWARE_AUDIO):
        raise ValueError('未知音频有效长度策略：'+str(policy))
    return policy


def local_features(frontend,audio,lengths,*,uniform_fast_path=False):
    if audio.ndim!=3 or not audio.shape[0] or not audio.shape[1]:
        raise ValueError('音频必须是非空 [batch, frames, features]')
    if lengths.shape!=(len(audio),) or lengths.dtype not in (torch.int32,torch.int64):
        raise ValueError('音频有效长度必须是每个样本一个整数')
    sizes=lengths.detach().cpu().tolist()
    if any(size<1 or size>audio.shape[1] for size in sizes):
        raise ValueError('音频有效长度超出输入范围')
    if uniform_fast_path and min(sizes) == max(sizes):
        memory = frontend(audio[:, :sizes[0]].transpose(1, 2)).transpose(1, 2)
        return memory, torch.zeros(memory.shape[:2], dtype=torch.bool, device=memory.device)
    groups={}
    for index,size in enumerate(sizes):groups.setdefault(size,[]).append(index)
    rows=[None]*len(audio)
    for size,indices in groups.items():
        selected=torch.tensor(indices,device=audio.device,dtype=torch.long)
        values=frontend(audio.index_select(0,selected)[:,:size].transpose(1,2)).transpose(1,2)
        for local,index in enumerate(indices):rows[index]=values[local]
    memory=pad_sequence(rows,batch_first=True)
    valid=torch.tensor([len(row) for row in rows],device=audio.device)
    padding=torch.arange(memory.shape[1],device=audio.device)[None,:]>=valid[:,None]
    return memory,padding
