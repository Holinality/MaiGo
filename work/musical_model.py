"""Shared multi-scale musical planner + conditional event-sequence renderer.

Only audio/metadata enter forward. Official chart statistics are supervision,
never conditioning inputs, avoiding ground-truth leakage at inference.
"""
import torch
from torch import nn
import torch.nn.functional as F
from train_syntax_v3 import SyntaxTransformer
from musical_structure import PLAN_FIELDS

class MusicalChartTransformer(SyntaxTransformer):
    def __init__(self,config):
        super().__init__(config)
        d=config.d_model
        self.bar_project=nn.Linear(config.audio_features,d)
        self.bar_encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(d,config.nhead,config.dim_ff,
             config.dropout,batch_first=True,norm_first=True,activation='gelu'),2,norm=nn.LayerNorm(d))
        self.section_encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(d,config.nhead,config.dim_ff,
             config.dropout,batch_first=True,norm_first=True,activation='gelu'),1,norm=nn.LayerNorm(d))
        self.plan_fusion=nn.Sequential(nn.Linear(d*2,d),nn.GELU(),nn.LayerNorm(d))
        self.plan_head=nn.Linear(d,len(PLAN_FIELDS));self.rhythm_head=nn.Linear(d,16)

    def encode_multiscale_memory(self,audio,audio_lengths,global_audio,metadata,bar_audio,bar_lengths):
        memory,memory_padding=self.encode_audio(audio,audio_lengths,global_audio,metadata)
        size=bar_audio.shape[1]
        mask=torch.arange(size,device=bar_audio.device)[None,:]>=bar_lengths[:,None]
        bars=self.bar_encoder(self.audio_pos(self.bar_project(bar_audio)+self.metadata(metadata)[:,None,:]),src_key_padding_mask=mask)
        padded=(size+7)//8*8
        groups=F.pad(bars.masked_fill(mask[:,:,None],0),(0,0,0,padded-size)).reshape(bars.shape[0],-1,8,bars.shape[2])
        weights=F.pad((~mask).float(),(0,padded-size)).reshape(bars.shape[0],-1,8)
        sections=groups.sum(2)/weights.sum(2).clamp_min(1)[:,:,None]
        section_mask=weights.sum(2)==0
        sections=self.section_encoder(self.audio_pos(sections),src_key_padding_mask=section_mask)
        broad=sections.repeat_interleave(8,dim=1)[:,:size]
        plan=self.plan_fusion(torch.cat((bars,broad),-1))
        memory=torch.cat((memory,plan),1);memory_padding=torch.cat((memory_padding,mask),1)
        return memory,memory_padding,plan

    def encode_context(self,audio,audio_lengths,global_audio,metadata,bar_audio,bar_lengths):
        memory,memory_padding,plan=self.encode_multiscale_memory(
            audio,audio_lengths,global_audio,metadata,bar_audio,bar_lengths)
        return memory,memory_padding,self.plan_head(plan),self.rhythm_head(plan)

    def forward(self,audio,audio_lengths,global_audio,metadata,previous,bar_audio,bar_lengths,previous_padding=None):
        memory,memory_padding,plan,rhythm=self.encode_context(audio,audio_lengths,global_audio,metadata,bar_audio,bar_lengths)
        logits=self.decode_events(memory,memory_padding,previous,previous_padding)
        return dict(**logits,plan=plan,rhythm=rhythm)

def constraint_loss(logits,forbidden_tokens):
    if forbidden_tokens is None:return logits.sum()*0
    active=forbidden_tokens.any(-1)
    if logits.is_cuda:
        # Boolean gathers and a Python condition on a CUDA tensor synchronize
        # each batch. A fixed-size reduction also handles empty constraints.
        mass=(logits.float().softmax(-1)*forbidden_tokens).sum(-1)
        penalties=-torch.log1p(-mass.clamp(max=1-1e-6))
        return penalties.sum()/active.sum().clamp_min(1)
    if not active.any():return logits.sum()*0
    probabilities=logits[active].float().softmax(-1)
    mass=(probabilities*forbidden_tokens[active]).sum(-1)
    return -torch.log1p(-mass.clamp(max=1-1e-6)).mean()

def loss_metric_rows(rows):
    """Convert detached scalar logs to Python numbers in one device transfer.

    Keep the original Python weighting order and precision on the host. A
    missing loss can have a literal 0. instead of a tensor (e.g. empty bar).
    """
    tensors = [v for row in rows for v in row.values() if isinstance(v, torch.Tensor)]
    if tensors and tensors[0].is_cuda:
        numbers = iter(torch.stack(tensors).tolist())
    else:
        numbers = map(float, tensors)
    return [{k:next(numbers) if isinstance(v,torch.Tensor) else v
             for k,v in row.items()} for row in rows]


def musical_loss(predictions,target,plan_target,rhythm_target,plan_valid,forbidden_tokens=None,*,constraint_weight=.1):
    loss,parts=musical_loss_tensors(predictions,target,plan_target,rhythm_target,plan_valid,
                                    forbidden_tokens,constraint_weight=constraint_weight)
    return loss,loss_metric_rows([parts])[0]


def musical_loss_tensors(predictions,target,plan_target,rhythm_target,plan_valid,forbidden_tokens=None,*,constraint_weight=.1):
    token=F.cross_entropy(predictions['token'].flatten(0,1),target.flatten(),ignore_index=0)
    constraint=constraint_loss(predictions['token'],forbidden_tokens)
    valid=plan_valid.bool()
    if not valid.any():return token+constraint_weight*constraint,dict(token=token.detach(),plan=0.,rhythm=0.,joint=0.,constraint=constraint.detach())
    predicted=predictions['plan'][valid].float();expected=plan_target[valid].float()
    plan=F.smooth_l1_loss(predicted,expected)
    rhythm_valid=valid & (rhythm_target.sum(-1)>0)
    rhythm=-(rhythm_target[rhythm_valid]*predictions['rhythm'][rhythm_valid].float().log_softmax(-1)).sum(-1).mean() if rhythm_valid.any() else plan*0
    # Joint co-occurrence structure: not twelve independent type-count heads.
    centered_p=predicted-predicted.mean(0);centered_t=expected-expected.mean(0)
    joint=F.mse_loss(centered_p.T@centered_p/max(1,len(predicted)),centered_t.T@centered_t/max(1,len(expected)))
    total=token+.2*plan+.1*rhythm+.05*joint+constraint_weight*constraint
    return total,dict(token=token.detach(),plan=plan.detach(),rhythm=rhythm.detach(),joint=joint.detach(),constraint=constraint.detach())
