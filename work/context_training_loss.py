"""Original auxiliary objectives: temporal changes and song-wide allocation.

Motivation: HuaHuaOfficial's public hierarchical-budget planner separates
whole-song allocation from local rendering. No external code or weights copied.
Section roles come from the vendored All-In-One model; targets remain official
chart statistics, so the model learns how official charts differ by role.
"""
from collections import defaultdict
import math
import torch
from torch.nn import functional as F
from musical_model import musical_loss_tensors, loss_metric_rows
from context_objective_version import (ARTICULATION_DISTRIBUTION_OBJECTIVES,
                                       ARTICULATION_OBJECTIVE_VERSION, OBJECTIVE_VERSION,
                                       HAND_FLOW_OBJECTIVES, HAND_REACH_OBJECTIVES, SAMPLEWISE_OBJECTIVES,
                                       TEMPO_HAND_OBJECTIVE,
                                       ROLE_OBJECTIVE_VERSION, SUPPORTED_OBJECTIVES,
                                       TOUCH_ZONE_OBJECTIVES, uses_audio_objective)


def phrase_articulation_loss(predicted, expected, roles, valid):
    """Learn independent attack and chord density on valid bar-aligned slices.

    The second feature counts objects beyond the first object at each attack.
    Each known role contributes equally within a slice. Unknown and silent
    valid bars still contribute, and padded or unlabelled plan bars do not.
    """
    valid = valid.bool()
    if not valid.any():
        return predicted.sum() * 0

    def features(plan):
        rates = torch.expm1(plan[..., :2].float().clamp(min=0, max=5))
        attacks, objects = rates.unbind(dim=-1)
        extras = (objects - attacks).clamp_min(0)
        return torch.stack((plan[..., 0].float(), extras.log1p()), dim=-1)

    errors = F.smooth_l1_loss(features(predicted), features(expected), reduction='none').mean(dim=-1)
    if roles is None:
        return errors[valid].mean()
    # Group bars within each training slice, never across unrelated songs.
    same_role = roles.unsqueeze(-1).eq(roles.unsqueeze(-2))
    populations = (same_role & valid.unsqueeze(-2)).sum(dim=-1).clamp_min(1)
    weights = valid / populations
    slice_error = (errors * weights).sum(dim=-1) / weights.sum(dim=-1).clamp_min(1)
    return slice_error[valid.any(dim=-1)].mean()


def articulation_distribution_loss(predicted, expected, roles, valid):
    """Match where attacks and same-time extra objects appear in each song.

    The chart supplies both distributions and every transition. A signed
    predicted extra rate preserves a recovery gradient when the object head
    currently predicts fewer objects than attacks. Masking and normalization
    use this song's valid bars, including authored rests.
    """
    zero = predicted.sum() * 0
    valid = valid.bool()
    if not valid.any():
        return zero, zero, zero

    def masses(plan, authored=False):
        attacks, objects = plan[..., :2].float().clamp(0, 8).expm1().unbind(-1)
        extras = objects - attacks
        if authored:
            extras = extras.clamp_min(0)
        return torch.stack((attacks, extras), dim=-1).masked_fill(~valid[..., None], 0)

    actual = masses(predicted)
    expected_mass = masses(expected, authored=True)
    # The target scale is detached and per song/domain. Single-note passages
    # and multi-press passages therefore retain separate musical supervision.
    scale = (expected_mass.sum(1) / valid.sum(1).clamp_min(1)[:, None]).detach().clamp_min(.25)
    allocations = []
    for width in sorted({2, 4, 8, predicted.shape[1]}):
        padding = (-predicted.shape[1]) % width
        counts = F.pad(valid, (0, padding)).reshape(len(predicted), -1, width).sum(-1)
        active = counts > 0

        def pool(value):
            summed = F.pad(value, (0, 0, 0, padding)).reshape(len(value), -1, width, 2).sum(2)
            return torch.asinh(summed / (counts.clamp_min(1)[..., None] * scale[:, None]))

        allocations.append(F.smooth_l1_loss(pool(actual)[active], pool(expected_mass)[active]))

    actual_shape = torch.asinh(actual / scale[:, None])
    expected_shape = torch.asinh(expected_mass / scale[:, None])
    transitions = []
    for lag in (1, 2, 4):
        if predicted.shape[1] <= lag:
            continue
        paired = valid[:, :-lag] & valid[:, lag:]
        if paired.any():
            actual_delta = actual_shape[:, lag:] - actual_shape[:, :-lag]
            expected_delta = expected_shape[:, lag:] - expected_shape[:, :-lag]
            transitions.append(F.smooth_l1_loss(actual_delta[paired], expected_delta[paired]))

    contrasts = []
    if roles is not None:
        for index in range(len(predicted)):
            verse = valid[index] & roles[index].eq(9)
            chorus = valid[index] & roles[index].eq(10)
            if verse.any() and chorus.any():
                actual_delta = actual_shape[index, chorus].mean(0) - actual_shape[index, verse].mean(0)
                expected_delta = expected_shape[index, chorus].mean(0) - expected_shape[index, verse].mean(0)
                contrasts.append(F.smooth_l1_loss(actual_delta, expected_delta))
    return (sum(allocations) / len(allocations),
            sum(transitions) / len(transitions) if transitions else zero,
            sum(contrasts) / len(contrasts) if contrasts else zero)


def hand_flow_losses(predicted_plan, expected_plan, valid, logits, target, geometry_weights):
    """Learn measured motion/repeat changes and the real keys at close contacts.

    A large jump is positive supervision if it occurs in the source. Silence
    and padded bars do not define a geometry change. Token priorities are
    derived from the chart clock before batching.
    """
    zero_plan = predicted_plan.sum() * 0
    active = valid.bool() & (expected_plan[..., 0] > 0)
    neighbors = active[:, :-1] & active[:, 1:]
    flow = zero_plan
    if neighbors.any():
        fields = (7, 8, 11)  # Repeat share, circular motion, simultaneous share.
        actual = predicted_plan[..., fields].float()
        expected = expected_plan[..., fields].float()
        actual_change = (actual[:, 1:] - actual[:, :-1])[neighbors]
        expected_change = (expected[:, 1:] - expected[:, :-1])[neighbors]
        flow = F.smooth_l1_loss(actual_change, expected_change)
    if geometry_weights is None:
        return flow, logits.sum() * 0
    from chart_schema_v3 import ALPHABET
    first_key = ALPHABET.index('1') + 3
    last_key = first_key + 8
    selected = (geometry_weights > 0) & (target >= first_key) & (target < last_key)
    if not selected.any():
        return flow, logits.sum() * 0
    weights = geometry_weights[selected].float()
    ce = F.cross_entropy(logits[..., first_key:last_key].float()[selected],
                         target[selected] - first_key, reduction='none')
    return flow, (ce * weights).sum() / weights.sum()


def hand_reach_loss(logits,target,pairs):
    """Prefer the authored key over a harder same-clock outer Tap."""
    from context_objective_version import HAND_REACH_MARGIN
    if pairs is None:
        return logits.flatten()[:1].float().sum()*0
    positions,alternatives,extra_sectors=pairs.unbind(-1)
    rows=torch.arange(len(target),device=target.device)[:,None]
    authored=target[rows,positions]
    weights=extra_sectors.float().masked_fill(authored.eq(0),0)
    chosen=logits[rows,positions,authored].float()
    harder=logits[rows,positions,alternatives].float()
    error=F.softplus(harder-chosen+HAND_REACH_MARGIN).masked_fill(weights.eq(0),0)
    return (error*weights).sum()/weights.sum().clamp_min(1)


def tempo_hand_loss(logits, target, examples):
    """Contrast continuation with EACH, and moves with rapid repeated pads."""
    pos, other, pressure = examples.unbind(-1)
    rows = torch.arange(len(target),device=target.device)[:,None]
    pos, other = pos.long(), other.long()
    authored = target[rows,pos]
    pressure = pressure.float().masked_fill(authored.eq(0),0.)
    preferred = logits[rows,pos,authored].float()
    negative = logits[rows,pos,other].float()
    error = F.softplus(negative-preferred+.45*pressure).masked_fill(pressure.eq(0),0.)
    # Normalise by evidence count, so an 80 ms gap carries more weight
    # than a 125 ms gap even in a window with only one supervised pair.
    return (pressure*error).sum()/pressure.gt(0).sum().clamp_min(1)


def role_expression_loss(predicted,expected,roles,valid):
    """Match within-role variation, not just mean chorus density.

    Quantiles preserve peaks/rests and covariance preserves element mixtures.
    Targets come from each real chart. Equal role averaging prevents long
    verses dominating short choruses; a chorus receives extra *error* weight,
    never fabricated notes. A quiet real chorus remains a quiet target.
    """
    p,t=predicted.float(),expected.float();valid=valid.bool()
    zero=p.sum()*0;distribution=[];variation=[];weights=[]
    if roles is None or not valid.any():return zero,zero
    scale=t[valid].detach().abs().mean(0).clamp_min(.1)
    quantiles=torch.tensor([.1,.5,.9],device=p.device)
    for i in range(len(p)):
        for role in roles[i,valid[i]].unique().tolist():
            if role==0:continue
            active=valid[i] & roles[i].eq(role)
            if int(active.sum())<2:continue
            a,b=p[i,active]/scale,t[i,active]/scale
            distribution.append(F.smooth_l1_loss(torch.quantile(a,quantiles,dim=0),torch.quantile(b,quantiles,dim=0)))
            ac,bc=a-a.mean(0),b-b.mean(0)
            variation.append(F.smooth_l1_loss(ac.T@ac/len(a),bc.T@bc/len(b)))
            weights.append(1.5 if role==10 else 1.)
    if not weights:return zero,zero
    return (sum(x*w for x,w in zip(distribution,weights))/sum(weights),
            sum(x*w for x,w in zip(variation,weights))/sum(weights))


def configuration_token_loss(logits,target, *, distinguish_touch_end=True):
    """Extra true-label supervision for grammar carrying configurations.

    Tap digits/commas dominate character CE. Focus a bounded auxiliary term
    on actual Hold/Slide/Touch/Break/EACH markers; no invented target families.
    """
    from chart_schema_v3 import ALPHABET
    ids=torch.tensor([ALPHABET.index(c)+3 for c in 'h-<>pqvVszw*ABCDEbf/'],device=target.device)
    selected=torch.isin(target,ids)
    if distinguish_touch_end:
        from reference_context_v4 import E_ZONE, FIRST_KEY, LAST_KEY
        is_e = target.eq(E_ZONE)
        selected &= ~is_e
        pad = target[..., 1:]
        selected[..., :-1] |= is_e[..., :-1] & (pad >= FIRST_KEY) & (pad <= LAST_KEY)
    if not selected.any():return logits.sum()*0
    return F.cross_entropy(logits.float()[selected],target[selected])


def cross_song_plan_diversity(profiles):
    """Held-out ratio of predicted versus official between-song plan spread.

    Compare only the same chart type, difficulty and half-level band. A low
    value means different songs are being mapped to nearly one configuration.
    This is diagnostic, never a shortcut for whole-chart playability review.
    """
    groups=defaultdict(list)
    for group,song,predicted,expected in profiles:
        if len(groups[group])<64:groups[group].append((song,predicted,expected))
    predicted_sum=expected_sum=0.;pairs=0
    fields=(0,1,2,3,4,9,11)
    for rows in groups.values():
        for index,(song,predicted,expected) in enumerate(rows):
            for other_song,other_predicted,other_expected in rows[index+1:]:
                if song==other_song:continue
                expected_gap=float(torch.linalg.vector_norm(expected[list(fields)]-other_expected[list(fields)]))
                if expected_gap<=.05:continue
                predicted_sum+=float(torch.linalg.vector_norm(predicted[list(fields)]-other_predicted[list(fields)]))
                expected_sum+=expected_gap;pairs+=1
    return dict(ratio=predicted_sum/expected_sum if pairs else None,pairs=pairs)


def audio_transition_loss(predicted, expected, bar_audio, valid):
    """Match official configuration changes, emphasizing audible transitions.

    The chart supplies the direction and size of every change. Audio only
    weights *where* to pay attention; it never asserts that loud means dense.
    Acoustic novelty is detached so the model cannot manipulate the weights.
    """
    p,t=predicted.float(),expected.float()
    active=valid[:,1:].bool() & valid[:,:-1].bool()
    if not active.any():return p.sum()*0
    audio=bar_audio.float().detach()
    # Log-mel/chroma change plus onset/RMS change. Normalize within each song
    # so recording loudness and genre do not become a global difficulty rule.
    novelty=(audio[:,1:,:76]-audio[:,:-1,:76]).square().mean(-1).sqrt()
    novelty=novelty+.5*(audio[:,1:,76:78]-audio[:,:-1,76:78]).abs().mean(-1)
    scale=(novelty*active).sum(1,keepdim=True)/active.sum(1,keepdim=True).clamp_min(1)
    weights=1+(novelty/(scale+1e-5)).clamp(0,3)
    fields=(0,1,2,3,4,9,11)
    delta=(p[:,1:,list(fields)]-p[:,:-1,list(fields)])-(t[:,1:,list(fields)]-t[:,:-1,list(fields)])
    error=F.smooth_l1_loss(delta,torch.zeros_like(delta),reduction='none').mean(-1)
    return (error*weights)[active].mean()


def audio_counterfactual_loss(real, shuffled, expected, valid, different, margin=.02):
    """The correct song audio must explain its official plan better than other audio.

    This is a weak ranking objective, not a claim that audio alone determines
    chart geometry. Only genuinely different song audio pairs participate.
    """
    real,shuffled,expected=real.float(),shuffled.float(),expected.float()
    active=valid.bool() & different[:,None].bool()
    if not active.any():return real.sum()*0
    fields=(0,1,2,3,4,9,11)
    a=F.smooth_l1_loss(real[:,:,list(fields)],expected[:,:,list(fields)],reduction='none').mean(-1)
    b=F.smooth_l1_loss(shuffled[:,:,list(fields)],expected[:,:,list(fields)],reduction='none').mean(-1)
    count=active.sum(1).clamp_min(1)
    a=(a*active).sum(1)/count;b=(b*active).sum(1)/count
    return F.relu(margin+a-b)[different.bool()].mean()


def mert_chart_alignment_loss(predicted_plan, predicted_rhythm, expected_plan,
                              expected_rhythm, valid):
    """Ground MERT's chart-bar probe in the authored plan at the same bar."""
    valid = valid.bool()
    if not valid.any():
        return predicted_plan.sum() * 0, predicted_rhythm.sum() * 0
    plan = F.smooth_l1_loss(
        predicted_plan.float()[valid], expected_plan.float()[valid])
    rhythm_valid = valid & (expected_rhythm.sum(-1) > 0)
    if not rhythm_valid.any():
        return plan, predicted_rhythm.sum() * 0
    rhythm = -(
        expected_rhythm[rhythm_valid].float()
        * predicted_rhythm[rhythm_valid].float().log_softmax(-1)
    ).sum(-1).mean()
    return plan, rhythm


def displaced_bar_audio(bar_audio, bar_lengths):
    """Rotate each song's real bar features, preserving padding and lengths."""
    shifted=bar_audio.clone();different=[]
    for i,length in enumerate(bar_lengths.tolist()):
        if length<4:
            different.append(False);continue
        shifted[i,:length]=bar_audio[i,:length].roll(length//2,dims=0)
        different.append(bool((shifted[i,:length]-bar_audio[i,:length]).float().square().mean()>1e-6))
    return shifted,torch.tensor(different,device=bar_audio.device,dtype=torch.bool)


def semantic_role_contrast_loss(predicted,expected,roles,valid):
    """Match the official chorus-versus-verse delta within each song.

    No fixed rule says a chorus must contain more notes. The target delta is
    measured from that official chart, preserving genres with quieter choruses.
    """
    p,t=predicted.float(),expected.float();losses=[]
    fields=(0,1,2,3,4,9,11)
    for i in range(len(p)):
        verse=valid[i].bool()&(roles[i]==9);chorus=valid[i].bool()&(roles[i]==10)
        if verse.any() and chorus.any():
            pd=p[i,chorus][:,fields].mean(0)-p[i,verse][:,fields].mean(0)
            td=t[i,chorus][:,fields].mean(0)-t[i,verse][:,fields].mean(0)
            losses.append(F.smooth_l1_loss(pd,td))
    return sum(losses)/len(losses) if losses else p.sum()*0


def semantic_role_delta_error(predicted,expected,roles,valid):
    """Held-out official verse→chorus configuration error, not a quality claim."""
    p,t=predicted.float(),expected.float();errors=[]
    fields=(0,1,2,3,4,9,11)
    for i in range(len(p)):
        verse=valid[i].bool()&(roles[i]==9);chorus=valid[i].bool()&(roles[i]==10)
        if verse.any() and chorus.any():
            pd=p[i,chorus][:,fields].mean(0)-p[i,verse][:,fields].mean(0)
            td=t[i,chorus][:,fields].mean(0)-t[i,verse][:,fields].mean(0)
            errors.append((pd-td).abs().mean())
    return (torch.stack(errors).sum() if errors else p.sum()*0),len(errors)


def section_contrast_loss(predicted, expected, valid):
    """Learn official intensity/element contrasts, not 'louder means chorus'.

    Non-overlapping 4/8/16-bar means: supervising ordered pair differences
    penalizes flat plans and reversed buildups, without imposing extra notes.
    Only complete valid sections participate; no cross-song comparisons.
    """
    p,t=predicted.float(),expected.float(); losses=[]
    fields=(0,1,2,3,4,9,11)
    for width in (4,8,16):
        size=p.shape[1]//width*width
        if size<width*2:continue
        mask=valid[:,:size].bool().reshape(len(p),-1,width).all(-1)
        a=p[:,:size,list(fields)].reshape(len(p),-1,width,len(fields)).mean(2)
        b=t[:,:size,list(fields)].reshape(len(p),-1,width,len(fields)).mean(2)
        # All section pairs, not just adjacent bars: gradients do not dilute
        # a sustained chorus lift into a single boundary transition.
        pairs=mask[:,:,None]&mask[:,None,:]
        pairs=pairs & torch.triu(torch.ones_like(pairs),diagonal=1)
        if pairs.any():
            losses.append(F.smooth_l1_loss((a[:,:,None]-a[:,None,:])[pairs],
                                          (b[:,:,None]-b[:,None,:])[pairs]))
    return sum(losses)/len(losses) if losses else p.sum()*0

def structure_objectives(predicted, expected, valid):
    p,t=predicted.float(),expected.float()
    valid=valid.bool()
    adjacent=valid[:,1:] & valid[:,:-1]
    transition=(F.smooth_l1_loss((p[:,1:]-p[:,:-1])[adjacent],
                                (t[:,1:]-t[:,:-1])[adjacent]) if adjacent.any() else p.sum()*0)
    # Event-rate targets are log1p(rate). Compare relative mass over valid bars.
    target_rate=t[:,:,0].clamp(0,12).expm1().masked_fill(~valid,0)
    supported=valid.any(1) & (target_rate.sum(1)>0)
    if supported.any():
        target_prob=target_rate[supported]/target_rate[supported].sum(1,keepdim=True)
        # PLAN_FIELDS store log1p(count/rate).  Inference decodes them with
        # expm1, so training allocation must use the same inverse transform.
        # softplus(log1p(x)) changes the relative mass, especially for quiet
        # bars, and taught a different planner from the one used at export.
        rate=p[supported,:,0].clamp(0,12).expm1().masked_fill(~valid[supported],0)
        log_prob=(rate/rate.sum(1,keepdim=True).clamp_min(1e-8)).clamp_min(1e-8).log()
        allocation=F.kl_div(log_prob,target_prob,reduction='batchmean')
    else:allocation=p.sum()*0
    # Relative allocation alone cannot tell whether the whole song contains
    # 300 or 900 objects. Bind both event and object totals while keeping the
    # numerically stable log1p representation used by the plan head.
    totals=[]
    for index in (0,1):
        predicted_total=p[:,:,index].clamp(0,12).expm1().masked_fill(~valid,0).sum(1)
        expected_total=t[:,:,index].clamp(0,12).expm1().masked_fill(~valid,0).sum(1)
        active=valid.any(1)
        if active.any():totals.append(F.smooth_l1_loss(torch.log1p(predicted_total[active]),torch.log1p(expected_total[active])))
    budget=sum(totals)/len(totals) if totals else p.sum()*0
    return transition,allocation,budget

def configuration_objectives(predicted, expected, valid):
    """Supervise element mass at several scales and ordered phrase relations.

    Original implementation inspired by hierarchical WHAT planning. Existing
    PLAN_FIELDS overlap (Touch Hold belongs to both families), so these are
    separate masses, never a mutually exclusive softmax distribution.
    """
    p,t=predicted.float(),expected.float()
    valid=valid.bool(); zero=p.sum()*0
    # Shares use object rate except EACH, whose denominator is event rate.
    indices=(2,3,4,9,11)
    def masses(x):
        rate=x[:,:,:2].clamp(0,12).expm1()
        denominator=torch.stack([rate[:,:,0 if i==11 else 1] for i in indices],-1)
        return (denominator*x[:,:,indices].clamp(0,1)).masked_fill(~valid[:,:,None],0)
    pm,tm=masses(p),masses(t)
    budgets=[]
    for width in sorted({4,8,max(1,p.shape[1])}):
        padding=(-p.shape[1])%width
        mask=F.pad(valid,(0,padding)).reshape(len(p),-1,width).any(-1)
        if not mask.any():continue
        def pool(x):return F.pad(x,(0,0,0,padding)).reshape(len(p),-1,width,len(indices)).sum(2)
        a,b=pool(pm),pool(tm)
        # asinh has derivative 1 at zero, so a missing family can recover.
        budgets.append(F.smooth_l1_loss(torch.asinh(a[mask]),torch.asinh(b[mask])))
    relations=[]
    # Compare ordered cross-family moments within each song, not across batch
    # members. Swapping a buildup and release must change the objective.
    for lag in (1,4,8):
        if p.shape[1]<=lag:continue
        pairs=valid[:,:-lag]&valid[:,lag:]
        active=pairs.any(1)
        if not active.any():continue
        def moment(x):
            x=x[:,:,indices]
            return torch.einsum('btf,btg,bt->bfg',x[:,:-lag],x[:,lag:],pairs.float())/pairs.sum(1).clamp_min(1)[:,None,None]
        relations.append(F.smooth_l1_loss(moment(p)[active],moment(t)[active]))
    return (sum(budgets)/len(budgets) if budgets else zero,
            sum(relations)/len(relations) if relations else zero)


def plan_domain_loss(predicted,valid):
    """Prevent negative rate times negative share from masquerading as mass."""
    x=predicted.float()[valid.bool()]
    if not len(x):return predicted.sum()*0
    shares=x[:,(2,3,4,5,7,8,9,10,11)]
    return F.relu(-x).mean()+F.relu(shares-1).mean()


def context_loss(predictions,target,plan_target,rhythm_target,plan_valid,forbidden_tokens=None,
                 section_roles=None,bar_audio=None,counterfactual_plan=None,counterfactual_different=None,
                 counterfactual_mert_plan=None,counterfactual_mert_different=None,
                 objective_version=OBJECTIVE_VERSION,quality_weights=None,hand_flow_weights=None,*,
                 bar_lengths=None,hand_reach_pairs=None,tempo_examples=None,batched=False,defer_metrics=False):
    """Scale each chart window's loss by its quality, then average the windows.

    The window count stays independent of quality and of microbatch size.
    Older snapshots keep their pooled or locally normalized batch loss.
    """
    if objective_version not in SUPPORTED_OBJECTIVES:
        raise ValueError('未知 Transformer 训练目标：'+str(objective_version))
    samplewise=objective_version in SAMPLEWISE_OBJECTIVES
    if samplewise and bar_lengths is not None:
        if (len(bar_lengths)!=len(target) or any(type(size) is not int or not 1<=size<=plan_valid.shape[1]
                                                 for size in bar_lengths)):
            raise ValueError('训练片段的小节长度无效')
    unpadded_single=(samplewise and len(target)==1
                     and (bar_lengths is None or bar_lengths[0]==plan_valid.shape[1]))
    if quality_weights is None and (not samplewise or (unpadded_single and not batched)):
        loss,parts=_context_batch_loss(predictions,target,plan_target,rhythm_target,plan_valid,forbidden_tokens,
            section_roles,bar_audio,counterfactual_plan,counterfactual_different,
            counterfactual_mert_plan,counterfactual_mert_different,objective_version,hand_flow_weights,hand_reach_pairs,
            tempo_examples)
        return loss,loss_metric_rows([parts])[0]

    if samplewise:
        count=len(target)
        if not count:raise ValueError('训练批次没有片段')
        if quality_weights is None:
            weights=[1.]*count
        else:
            if quality_weights.shape!=(count,):raise ValueError('训练质量权重无效')
            weights=quality_weights.detach().float().tolist()
            if any(not math.isfinite(weight) or not 0<=weight<=4 for weight in weights):
                raise ValueError('训练质量权重无效')
        denominator=count
        # New jobs may opt into fixed-shape reductions. The original graph
        # remains the default for resumes and for omitted zero-weight rows.
        if batched and all(weights):
            from batched_context_loss import batch_loss
            return batch_loss(predictions,target,plan_target,rhythm_target,plan_valid,forbidden_tokens,
                              section_roles,bar_audio,counterfactual_plan,counterfactual_different,
                              counterfactual_mert_plan,counterfactual_mert_different,objective_version,
                              weights,hand_flow_weights,bar_lengths,hand_reach_pairs,tempo_examples,defer_metrics)
    else:
        weights=quality_weights.detach().float()
        if weights.shape!=(len(target),) or not torch.isfinite(weights).all() or torch.any((weights<0)|(weights>4)):
            raise ValueError('训练质量权重无效')
        denominator=weights.sum()
        if not denominator:raise ValueError('批次没有正向训练权重')

    logits=predictions['token']
    total=logits.flatten()[:1].float().sum()*0 if samplewise else logits.sum()*0
    rows=[]
    scales=[]
    def at(value,index):return value[index:index+1] if value is not None else None
    for index,weight in enumerate(weights):
        if not weight:continue
        # Multiscale terms use the sequence width as one of their scales.
        # Remove collate padding so a neighboring long chart cannot alter it.
        width=bar_lengths[index] if samplewise and bar_lengths is not None else None
        def bars(value):return value[index:index+1,:width] if value is not None else None
        prediction={key:(at(value,index) if key=='token' else bars(value)) for key,value in predictions.items()}
        loss,detail=_context_batch_loss(prediction,at(target,index),
            bars(plan_target),bars(rhythm_target),bars(plan_valid),at(forbidden_tokens,index),
            bars(section_roles),bars(bar_audio),bars(counterfactual_plan),at(counterfactual_different,index),
            bars(counterfactual_mert_plan),at(counterfactual_mert_different,index),
            objective_version,at(hand_flow_weights,index),at(hand_reach_pairs,index),at(tempo_examples,index))
        total=total+loss*weight
        rows.append(detail)
        scales.append(float(weight))
    parts={}
    for metric_weight,detail in zip(scales,loss_metric_rows(rows)):
        for key,value in detail.items():parts[key]=parts.get(key,0.)+value*metric_weight
    metric_denominator=float(denominator)
    return total/denominator,{key:value/metric_denominator for key,value in parts.items()}


def _context_batch_loss(predictions,target,plan_target,rhythm_target,plan_valid,forbidden_tokens,
                        section_roles,bar_audio,counterfactual_plan,counterfactual_different,
                        counterfactual_mert_plan,counterfactual_mert_different,
                        objective_version,hand_flow_weights,hand_reach_pairs,tempo_examples=None):
    # Full-chart hold occupancy and impossible slide endpoints are proven
    # negatives from the cache. Strengthen that signal in hand-flow training.
    constraint_weight = .22 if objective_version in HAND_FLOW_OBJECTIVES else .1
    base,parts=musical_loss_tensors(predictions,target,plan_target,rhythm_target,plan_valid,forbidden_tokens,
                            constraint_weight=constraint_weight)
    transition,allocation,budget=structure_objectives(predictions['plan'],plan_target,plan_valid)
    family_budget,configuration_relation=configuration_objectives(predictions['plan'],plan_target,plan_valid)
    domain=plan_domain_loss(predictions['plan'],plan_valid)
    contrast=section_contrast_loss(predictions['plan'],plan_target,plan_valid)
    semantic=(semantic_role_contrast_loss(predictions['plan'],plan_target,section_roles,plan_valid)
              if section_roles is not None else predictions['plan'].sum()*0)
    if 'mert_plan' in predictions and 'mert_rhythm' in predictions:
        mert_chart,mert_rhythm=mert_chart_alignment_loss(
            predictions['mert_plan'],predictions['mert_rhythm'],
            plan_target,rhythm_target,plan_valid)
        mert_counterfactual=(
            audio_counterfactual_loss(predictions['mert_plan'],counterfactual_mert_plan,
                                      plan_target,plan_valid,counterfactual_mert_different)
            if counterfactual_mert_plan is not None else mert_chart.sum()*0)
    else:
        mert_chart=predictions['plan'].sum()*0
        mert_rhythm=predictions['rhythm'].sum()*0
        mert_counterfactual=mert_chart
    audio_transition=(audio_transition_loss(predictions['plan'],plan_target,bar_audio,plan_valid)
                      if bar_audio is not None else predictions['plan'].sum()*0)
    counterfactual=(audio_counterfactual_loss(predictions['plan'],counterfactual_plan,plan_target,
                                              plan_valid,counterfactual_different)
                    if counterfactual_plan is not None else predictions['plan'].sum()*0)
    parts.update(transition=transition.detach(),allocation=allocation.detach(),budget=budget.detach())
    parts.update(family_budget=family_budget.detach(),configuration_relation=configuration_relation.detach())
    parts['plan_domain']=domain.detach()
    parts['section_contrast']=contrast.detach()
    parts['semantic_role_contrast']=semantic.detach()
    parts['mert_chart_alignment']=mert_chart.detach()
    parts['mert_rhythm_alignment']=mert_rhythm.detach()
    parts['mert_counterfactual']=mert_counterfactual.detach()
    parts['audio_transition']=audio_transition.detach()
    parts['audio_counterfactual']=counterfactual.detach()
    total=base+.1*transition+.05*allocation+.08*budget+.08*family_budget+.05*configuration_relation+.05*domain+.15*contrast+.25*semantic
    total=total+.16*mert_chart+.04*mert_rhythm
    if counterfactual_mert_plan is not None:
        total=total+.06*mert_counterfactual
    if uses_audio_objective(objective_version):
        # The new run explicitly values held-out section arcs. The official
        # verse/chorus delta, not a fixed chorus-density rule, is the target.
        total=total+.1*contrast+.35*semantic+.12*audio_transition+.08*counterfactual
    if objective_version in (ROLE_OBJECTIVE_VERSION, ARTICULATION_OBJECTIVE_VERSION,
                             *HAND_FLOW_OBJECTIVES):
        distribution,variation=role_expression_loss(predictions['plan'],plan_target,section_roles,plan_valid)
        configuration=configuration_token_loss(predictions['token'],target,
                                              distinguish_touch_end=objective_version in TOUCH_ZONE_OBJECTIVES)
        parts.update(role_distribution=distribution.detach(),role_variation=variation.detach(),
                     configuration_tokens=configuration.detach())
        total=total+.2*distribution+.08*variation+.08*configuration
    if objective_version in (ARTICULATION_OBJECTIVE_VERSION,*HAND_FLOW_OBJECTIVES):
        articulation = phrase_articulation_loss(predictions['plan'], plan_target, section_roles, plan_valid)
        parts['phrase_articulation'] = articulation.detach()
        total = total + .18 * articulation
    if objective_version in HAND_FLOW_OBJECTIVES:
        flow, geometry = hand_flow_losses(predictions['plan'], plan_target, plan_valid,
                                          predictions['token'], target, hand_flow_weights)
        parts.update(hand_flow=flow.detach(), hand_geometry=geometry.detach())
        total = total + .15 * flow + .10 * geometry
    if objective_version in HAND_REACH_OBJECTIVES:
        parts['hand_reach']=0.
        if hand_reach_pairs is not None:
            reach=hand_reach_loss(predictions['token'],target,hand_reach_pairs)
            parts['hand_reach']=reach.detach()
            total=total+.12*reach
    if objective_version == TEMPO_HAND_OBJECTIVE and tempo_examples is not None:
        recovery = tempo_hand_loss(predictions['token'],target,tempo_examples)
        parts['tempo_hand']=recovery.detach()
        total=total+.14*recovery
    if objective_version in ARTICULATION_DISTRIBUTION_OBJECTIVES:
        allocation, transition, contrast = articulation_distribution_loss(
            predictions['plan'], plan_target, section_roles, plan_valid)
        parts.update(articulation_allocation=allocation.detach(),
                     articulation_transition=transition.detach(),
                     articulation_role_contrast=contrast.detach())
        total = total + .10 * allocation + .10 * transition + .15 * contrast
        if 'mert_plan' in predictions:
            allocation, transition, contrast = articulation_distribution_loss(
                predictions['mert_plan'], plan_target, section_roles, plan_valid)
            parts.update(mert_articulation_allocation=allocation.detach(),
                         mert_articulation_transition=transition.detach(),
                         mert_articulation_role_contrast=contrast.detach())
            total = total + .05 * allocation + .05 * transition + .075 * contrast
    return total,parts
