"""A whole-song neural planning head over the frozen MaiGo dual-stream encoders.

Input is audio and requested difficulty only. The 12 plan fields and the
16-bin rhythm distribution share a single variable-length song forward.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F

SCHEMA = 'maigo-dx-song-transformer-v1'
OBJECTIVE = 'whole-song-section-contrast-recall-v1'


def section_layout(roles, valid):
    """Group adjacent bars by acoustic role. No cut at a fixed bar count."""
    boundary = (roles[:, 1:] != roles[:, :-1]) | ~(valid[:, :-1] & valid[:, 1:])
    ids = F.pad(boundary.long(), (1, 0), value=1).cumsum(1)
    same = (ids[:, :, None] == ids[:, None, :]) & valid[:, :, None] & valid[:, None, :]
    weights = same.float()
    return weights / weights.sum(-1, keepdim=True).clamp_min(1)


def recall_mask(valid):
    ix = torch.arange(valid.size(1), device=valid.device)
    return ((ix[:, None]-ix).abs() >= 3)[None] & valid[:, :, None] & valid[:, None, :]


class SongTransformer(nn.Module):
    def __init__(self, base_width=384, width=128, dropout=.12):
        super().__init__()
        self.base_width = base_width
        self.width = width
        # Explicit training-only feature statistics are saved with the head.
        self.register_buffer('mean', torch.zeros(2*base_width+164))
        self.register_buffer('std', torch.ones_like(self.mean))
        self.register_buffer('center', torch.zeros(12))
        self.register_buffer('scale', torch.ones(12))
        self.native = nn.Linear(base_width, width)
        self.mert = nn.Linear(base_width, width)
        self.frame = nn.Linear(160, width)
        self.condition = nn.Sequential(nn.Linear(4, width), nn.GELU(), nn.Linear(width, width))
        self.role = nn.Embedding(11, width)
        self.input_norm = nn.LayerNorm(width)
        self.drop = nn.Dropout(dropout)
        self.local = nn.Sequential(nn.Conv1d(width, width, 5, padding=2), nn.GELU(),
                                   nn.Conv1d(width, width, 3, padding=1))
        self.section = nn.Sequential(nn.Linear(2*width+2, width), nn.GELU(), nn.LayerNorm(width))
        self.relation = nn.Linear(width, 32)
        self.recalled = nn.Linear(width, width, bias=False)
        self.gate = nn.Linear(2*width, width)
        self.sequence = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(width, 4, 3*width, dropout, activation='gelu',
                                       batch_first=True, norm_first=True),
            num_layers=2, norm=nn.LayerNorm(width), enable_nested_tensor=False)
        self.plan = nn.Linear(width, 12)
        self.rhythm = nn.Linear(width, 16)

    def forward(self, x, roles, valid):
        b, n, _ = x.shape
        d = self.base_width
        if valid.shape != (b,n) or roles.shape != (b,n) or x.shape[-1] != self.mean.numel():
            raise ValueError('Inconsistent whole-song features or bar counts')
        pad = ~valid.unsqueeze(-1)
        x = ((x.float().masked_fill(pad, 0.) - self.mean)/self.std).clamp(-6., 6.)
        kind = self.role(roles.masked_fill(~valid, 0))
        condition = self.condition(x[..., -4:])
        audio = self.native(x[..., :d]) + self.mert(x[..., d:2*d]) + self.frame(x[..., 2*d:-4])
        h = self.input_norm(self.drop(audio) + kind + condition).masked_fill(pad, 0.)
        # Mask between convolutions as well as at the inputs, so padded
        # activations cannot feed back into the last real bar of a song.
        z = self.local[1](self.local[0](h.transpose(1,2)))
        h = (h + self.local[2](z.masked_fill(pad.transpose(1,2),0.)).transpose(1,2)).masked_fill(pad,0.)
        layout = section_layout(roles, valid)
        section = layout.to(h.dtype) @ h
        position = torch.arange(n, device=x.device)
        first = torch.where(layout > 0, position, n).amin(-1)
        last = torch.where(layout > 0, position, -1).amax(-1)
        phase = ((position-first)/(last-first).clamp_min(1)).masked_fill(~valid, 0.)
        length = (last-first+1).clamp_min(0).float().log1p() / 4.
        form = self.section(torch.cat([section, h-section, phase[...,None], length[...,None]], -1))
        # Attend to actual musical returns, even in a distant section. A
        # soft gate can decline a response. Empty keys have exactly zero mass.
        keys = F.normalize(self.relation(h).float(), dim=-1)
        affinity = (keys @ keys.transpose(-1,-2)) * 7.
        mask = recall_mask(valid)
        attn = affinity.float().masked_fill(~mask, -1.e4).softmax(-1) * mask
        recall = self.recalled(attn.to(h.dtype) @ h)
        gate = self.gate(torch.cat([h, recall], -1)).sigmoid()
        states = self.sequence(h + form + gate*recall, src_key_padding_mask=~valid)
        plan = self.plan(states).float() * self.scale + self.center
        logits = self.rhythm(states).float()
        return plan.masked_fill(pad, 0.), logits.masked_fill(pad, 0.), affinity.float()

    @torch.no_grad()
    def predict(self, features, roles, valid):
        if self.training or not valid.any(1).all():
            raise ValueError('Song planner requires eval mode and real audio')
        p, r, _ = self(features, roles, valid)
        p = p.clamp_min(0.)
        p[..., 1] = torch.maximum(p[..., 1], p[..., 0])
        p[..., 2:6] = p[..., 2:6].clamp_max(1.)
        p[..., 7:] = p[..., 7:].clamp_max(1.)
        if not torch.isfinite(p).all() or not torch.isfinite(r).all():
            raise ValueError('Invalid song-head prediction')
        return p, r


def song_loss(net, output, target, groove, roles, valid):
    """Learn local detail, real section averages, contrasts, and distant replies."""
    pred, logits, affinity = output
    valid3 = valid[..., None]
    target = target.masked_fill(~valid3, 0.)
    groove = groove.masked_fill(~valid3, 0.)
    residual = ((pred-target)/net.scale).masked_fill(~valid3, 0.)
    # Use bounded influence for sparse fields (e.g. fireworks).
    weight = pred.new_tensor([2.,2.,1.2,1.,1.,.3,.3,.8,.8,1.,.2,1.])
    def reduce(err, mask):
        point = F.smooth_l1_loss(err, torch.zeros_like(err), reduction='none', beta=1.5)
        return ((point*weight).sum(-1)*mask).sum() / (weight.sum()*mask.sum().clamp_min(1))
    local = reduce(residual,valid)
    layout = section_layout(roles, valid)
    shape = reduce(layout @ residual,valid)
    # Supervise the actual change, including negative and near-zero changes.
    # A constant mean per song cannot minimize this error.
    change = sum(reduce(residual[:,k:]-residual[:,:-k], valid[:,k:] & valid[:,:-k])
                 for k in (1,2,4)) / 3
    heard = valid & (groove.sum(-1)>0)
    rhythm = -(groove*logits.log_softmax(-1)).sum(-1)
    rhythm = (rhythm*heard).sum()/heard.sum().clamp_min(1)
    # Teacher similarities are used only in the loss, never as model inputs.
    mask = recall_mask(heard)
    patterns = torch.cat([F.normalize(groove, dim=-1),
                          F.normalize(target[..., [2,3,4,7,8,9,11]], dim=-1)], -1)
    same = (patterns @ patterns.transpose(-1,-2)) * 4.
    teacher = same.masked_fill(~mask,-1.e4).softmax(-1) * mask
    scores = affinity.masked_fill(~mask,-1.e4).log_softmax(-1)
    recall = (teacher*(teacher.clamp_min(1.e-9).log()-scores)).sum()/heard.sum().clamp_min(1)
    total = local + .7*shape + .32*change + .32*rhythm + .045*recall
    return total, torch.stack([total,local,shape,change,rhythm,recall]).detach()
