"""Fixed-shape per-window reductions for MaiGo's sample-weighted objectives.

Never pool two songs before normalizing. Masks are also applied between
scales, so empty ranges cannot change another song's denominator.
"""
import torch
import torch.nn.functional as F

from chart_schema_v3 import ALPHABET
from context_objective_version import HAND_REACH_OBJECTIVES, HAND_REACH_MARGIN, TEMPO_HAND_OBJECTIVE
from reference_context_v4 import E_ZONE, FIRST_KEY, LAST_KEY


FIELDS = (0, 1, 2, 3, 4, 9, 11)
FAMILY = (2, 3, 4, 9, 11)


def _point(a, b):
    return F.smooth_l1_loss(a, b, reduction='none').mean(-1)


def _mean(values, valid):
    return values.masked_fill(~valid, 0.).sum(1) / valid.sum(1).clamp_min(1)


def _center(values, valid):
    return values.masked_fill(~valid[..., None], 0.).sum(1) / valid.sum(1).clamp_min(1)[:, None]


def _scales(values, masks):
    return _mean(torch.stack(values, 1), torch.stack(masks, 1))


def _pools(x, width):
    padding = (-x.size(1)) % width
    return F.pad(x, (0, 0, 0, padding)).reshape(len(x), -1, width, x.size(-1)).sum(2)


def _budget(p, t, valid, lengths, widths, scale=None):
    # A sample whose own width is 4 or 8 only has that scale once. A
    # different padded batch width must not duplicate the whole-song term.
    a = torch.cat((p, t), -1)
    losses = []
    whole = torch.ones_like(lengths, dtype=torch.bool)
    for width in (*widths, None):
        if width is None:
            counts = valid.sum(1, keepdim=True)
            mass = a.sum(1, keepdim=True)
        else:
            whole = whole & lengths.ne(width)
            counts = _pools(valid[..., None], width).squeeze(-1)
            mass = _pools(a, width)
        if scale is not None:
            mass = mass / (counts.clamp_min(1)[..., None] * scale[:, None].repeat(1, 1, 2))
        left, right = mass.asinh().chunk(2, -1)
        losses.append(_mean(_point(left, right), counts.gt(0)))
    return (sum(losses[:-1]) + losses[-1]*whole) / (len(widths) + whole.long())


def _role_contrast(p, t, roles, valid):
    if roles is None:
        return p[:, 0, 0]*0
    verse, chorus = valid & roles.eq(9), valid & roles.eq(10)
    def shift(x):
        return _center(x, chorus) - _center(x, verse)
    return _point(shift(p), shift(t)) * (verse.any(1) & chorus.any(1))


def _roles(p, t, roles, valid):
    """Per-role linearly interpolated quantiles and covariance, including ties."""
    if roles is None:
        return p[:, 0, 0]*0, p[:, 0, 0]*0, valid.float()
    ids = torch.arange(11, device=p.device)
    membership = roles[:, None].eq(ids[None, :, None]) & valid[:, None]
    sizes = membership.sum(-1)
    # Role 0 is included only in the phrase articulation average.
    populations = (membership * sizes[..., None]).sum(1).clamp_min(1)
    phrase_weights = valid / populations
    membership, sizes = membership[:, 1:], sizes[:, 1:]
    weights = sizes.ge(2).float() * (1 + .5*ids[1:].eq(10))
    scale = _center(t.detach().abs(), valid).clamp_min(.1)
    q = p.new_tensor([.1, .5, .9]) * (sizes - 1).clamp_min(0)[..., None]
    lo = q.floor().long()[..., None].expand(-1, -1, -1, p.size(-1))
    hi = q.ceil().long()[..., None].expand_as(lo)

    def features(x):
        values = (x / scale[:, None])[:, None].expand(-1, 10, -1, -1)
        inactive = ~membership[..., None]
        ordered = values.masked_fill(inactive, torch.inf).sort(dim=2).values
        lower = ordered.gather(2, lo).masked_fill(sizes.eq(0)[..., None, None], 0.)
        upper = ordered.gather(2, hi).masked_fill(sizes.eq(0)[..., None, None], 0.)
        quantiles = torch.lerp(lower, upper, (q - q.floor())[..., None])
        count = sizes.clamp_min(1)[..., None, None]
        avg = values.masked_fill(inactive, 0.).sum(2, keepdim=True) / count
        centered = (values - avg).masked_fill(inactive, 0.)
        return quantiles, (centered.transpose(-1, -2) @ centered) / count

    def weighted(a, b):
        return (_point(a, b).mean(-1)*weights).sum(1) / weights.sum(1).clamp_min(1.)

    qa, ca = features(p)
    qb, cb = features(t)
    return weighted(qa, qb), weighted(ca, cb), phrase_weights


def _articulation(p, t, valid, roles, lengths):
    def masses(x, authored):
        attack, objects = x[..., :2].clamp(0, 8).expm1().unbind(-1)
        extra = objects - attack
        return torch.stack((attack, extra.clamp_min(0) if authored else extra), -1)
    a, b = masses(p, False), masses(t, True)
    scale = _center(b.detach(), valid).clamp_min(.25)
    allocation = _budget(a, b, valid, lengths, (2, 4, 8), scale)
    a, b = (a/scale[:, None]).asinh(), (b/scale[:, None]).asinh()
    losses, masks = [], []
    for lag in (1, 2, 4):
        pairs = valid[:, :-lag] & valid[:, lag:]
        err = _point(a[:, lag:]-a[:, :-lag], b[:, lag:]-b[:, :-lag])
        losses.append(_mean(err, pairs))
        masks.append(pairs.any(1))
    return allocation, _scales(losses, masks), _role_contrast(a, b, roles, valid)


def _section(p, t, valid):
    losses, masks = [], []
    for width in (4, 8, 16):
        size = valid.size(1)//width*width
        if size < 2*width:
            continue
        mask = valid[:, :size].reshape(len(p), -1, width).all(-1)
        pairs = torch.triu(mask[:, :, None] & mask[:, None, :], diagonal=1)
        def changes(x):
            means = x[:, :size].reshape(len(p), -1, width, p.size(-1)).mean(2)
            return means[:, :, None] - means[:, None, :]
        losses.append(_mean(_point(changes(p), changes(t)).flatten(1), pairs.flatten(1)))
        masks.append(pairs.flatten(1).any(1))
    return _scales(losses, masks) if losses else p[:, 0, 0]*0


def _structure(p, t, valid, lengths):
    pr, tr = p[..., :2].clamp(0, 12).expm1(), t[..., :2].clamp(0, 12).expm1()
    budget = _point(pr.sum(1).log1p(), tr.sum(1).log1p())
    # Only the prediction is floored. Preserve even very quiet nonzero
    # targets and skip the allocation term for a silent chart.
    total = tr[..., 0].sum(1, keepdim=True)
    target_prob = tr[..., 0] / total.masked_fill(total.eq(0), 1.)
    rate = pr[..., 0] / pr[..., 0].sum(1, keepdim=True).clamp_min(1e-8)
    allocation = F.kl_div(rate.clamp_min(1e-8).log(), target_prob, reduction='none').sum(-1)
    def masses(x, rate):
        return rate[..., (1, 1, 1, 1, 0)] * x[..., FAMILY].clamp(0, 1)
    family = _budget(masses(p, pr), masses(t, tr), valid, lengths, (4, 8))
    relations, masks = [], []
    for lag in (1, 4, 8):
        if p.size(1) <= lag:
            continue
        pairs = valid[:, :-lag] & valid[:, lag:]
        def moment(x):
            x = x[..., FAMILY]
            return torch.einsum('btf,btg,bt->bfg', x[:, :-lag], x[:, lag:], pairs.float()) / (
                pairs.sum(1).clamp_min(1)[:, None, None])
        relations.append(_point(moment(p), moment(t)).mean(-1))
        masks.append(pairs.any(1))
    relation = _scales(relations, masks) if relations else budget*0
    return budget, allocation, family, relation


def _tokens(logits, target, forbidden, geometry, reach, tempo, objective):
    # Both full-vocabulary terms share the same cross entropy.
    cross = F.cross_entropy(logits.float().flatten(0, 1), target.flatten(),
                            ignore_index=0, reduction='none').view_as(target)
    parts = dict(token=_mean(cross, target.ne(0)), constraint=cross[:, 0]*0)
    if forbidden is not None:
        mass = (logits.float().softmax(-1)*forbidden).sum(-1)
        parts['constraint'] = _mean(-torch.log1p(-mass.clamp(max=1-1e-6)), forbidden.any(-1))
    ids = target.new_tensor([ALPHABET.index(c)+3 for c in 'h-<>pqvVszw*ABCDbf/'])
    selected = torch.isin(target, ids)
    selected[:, :-1] |= target[:, :-1].eq(E_ZONE) & target[:, 1:].ge(FIRST_KEY) & target[:, 1:].le(LAST_KEY)
    parts['configuration_tokens'] = _mean(cross, selected)
    parts['hand_geometry'] = cross[:, 0]*0
    if geometry is not None:
        key = target - (ALPHABET.index('1')+3)
        w = geometry.float().masked_fill(~((geometry > 0) & (key >= 0) & (key < 8)), 0.)
        scores = logits[..., FIRST_KEY:FIRST_KEY+8].float()
        ce = F.cross_entropy(scores.flatten(0, 1), key.clamp(0, 7).flatten(), reduction='none')
        norm = w.sum(1)
        parts['hand_geometry'] = (ce.view_as(w)*w).sum(1)/torch.where(norm > 0, norm, 1.)

    def preference(samples, fast):
        pos, alt, weight = samples.unbind(-1)
        pos, alt = pos.long(), alt.long()
        rows = torch.arange(len(target), device=target.device)[:, None]
        label = target[rows, pos]
        w = weight.float().masked_fill(label.eq(0), 0.)
        gap = logits[rows, pos, alt].float() - logits[rows, pos, label].float()
        err = F.softplus(gap + (.45*w if fast else HAND_REACH_MARGIN)).masked_fill(w.eq(0), 0.)
        divisor = w.gt(0).sum(1) if fast else w.sum(1)
        return (err*w).sum(1)/divisor.clamp_min(1)
    if objective in HAND_REACH_OBJECTIVES:
        parts['hand_reach'] = preference(reach, False) if reach is not None else cross[:, 0]*0
    if objective == TEMPO_HAND_OBJECTIVE and tempo is not None:
        parts['tempo_hand'] = preference(tempo, True)
    return parts


def batch_loss(predictions, target, plan_target, rhythm_target, plan_valid, forbidden_tokens,
               roles, bar_audio, fake, different, fake_mert, different_mert, objective,
               weights, geometry, lengths, reach, tempo, defer_metrics=False):
    n, width = plan_valid.shape
    lengths = plan_valid.new_tensor([width]*n if lengths is None else lengths, dtype=torch.long)
    valid = plan_valid.bool() & (torch.arange(width, device=target.device) < lengths[:, None])
    def masked(value):
        return value.float().masked_fill(~valid[..., None], 0.)
    p, t = masked(predictions['plan']), masked(plan_target)
    parts = _tokens(predictions['token'], target, forbidden_tokens, geometry, reach, tempo, objective)
    zero = p[:, 0, 0]*0
    rhythm = masked(rhythm_target)
    heard = valid & rhythm.sum(-1).gt(0)
    def beat_ce(logits):
        return _mean(-(rhythm * masked(logits).log_softmax(-1)).sum(-1), heard)
    parts['plan'] = _mean(_point(p, t), valid)
    parts['rhythm'] = beat_ce(predictions['rhythm'])
    def joint(x):
        c = (x - _center(x, valid)[:, None]).masked_fill(~valid[..., None], 0.)
        return c.transpose(1, 2) @ c / valid.sum(1).clamp_min(1)[:, None, None]
    parts['joint'] = F.mse_loss(joint(p), joint(t), reduction='none').mean((1, 2))
    pairs = valid[:, 1:] & valid[:, :-1]
    dp, dt = p[:, 1:]-p[:, :-1], t[:, 1:]-t[:, :-1]
    parts['transition'] = _mean(_point(dp, dt), pairs)
    parts['budget'], parts['allocation'], parts['family_budget'], parts['configuration_relation'] = (
        _structure(p, t, valid, lengths))
    shares = p[..., (2, 3, 4, 5, 7, 8, 9, 10, 11)]
    parts['plan_domain'] = _mean(F.relu(-p).mean(-1), valid) + _mean(F.relu(shares-1).mean(-1), valid)
    parts['section_contrast'] = _section(p[..., FIELDS], t[..., FIELDS], valid)
    parts['semantic_role_contrast'] = _role_contrast(p[..., FIELDS], t[..., FIELDS], roles, valid)

    def ranking(real, shifted, changed):
        if shifted is None:
            return zero
        def score(x):
            return _mean(_point(x[..., FIELDS], t[..., FIELDS]), valid)
        return F.relu(.02+score(real)-score(masked(shifted))) * (changed.bool() & valid.any(1))

    parts['mert_chart_alignment'] = parts['mert_rhythm_alignment'] = parts['mert_counterfactual'] = zero
    if 'mert_plan' in predictions and 'mert_rhythm' in predictions:
        m = masked(predictions['mert_plan'])
        parts['mert_chart_alignment'] = _mean(_point(m, t), valid)
        parts['mert_rhythm_alignment'] = beat_ce(predictions['mert_rhythm'])
        parts['mert_counterfactual'] = ranking(m, fake_mert, different_mert)
    parts['audio_counterfactual'] = ranking(p, fake, different)
    parts['audio_transition'] = zero
    if bar_audio is not None:
        diff = bar_audio.float().detach().diff(dim=1)
        novelty = diff[..., :76].square().mean(-1).sqrt() + .5*diff[..., 76:78].abs().mean(-1)
        strength = 1 + (novelty/(_mean(novelty, pairs)[:, None]+1e-5)).clamp(0, 3)
        delta = dp[..., FIELDS]-dt[..., FIELDS]
        parts['audio_transition'] = _mean(_point(delta, torch.zeros_like(delta))*strength, pairs)
    parts['role_distribution'], parts['role_variation'], phrase_weights = _roles(p, t, roles, valid)
    def phrase(x):
        a, b = x[..., :2].clamp(0, 5).expm1().unbind(-1)
        return torch.stack((x[..., 0], (b-a).clamp_min(0).log1p()), -1)
    parts['phrase_articulation'] = ((_point(phrase(p), phrase(t))*phrase_weights).sum(1) /
                                    phrase_weights.sum(1).clamp_min(1))
    active = valid & t[..., 0].gt(0)
    parts['hand_flow'] = _mean(_point(dp[..., (7, 8, 11)], dt[..., (7, 8, 11)]),
                               active[:, :-1] & active[:, 1:])
    for prefix, value in (('', p), ('mert_', predictions.get('mert_plan'))):
        if value is not None:
            allocation, transition, contrast = _articulation(
                masked(value) if prefix else value, t, valid, roles, lengths)
            parts[prefix+'articulation_allocation'] = allocation
            parts[prefix+'articulation_transition'] = transition
            parts[prefix+'articulation_role_contrast'] = contrast

    # Match _context_batch_loss's addition order and keep the original
    # Python double-precision metric aggregation after one compact transfer.
    total = parts['token']
    for name, coefficient in (
        ('plan', .2), ('rhythm', .1), ('joint', .05), ('constraint', .22),
        ('transition', .1), ('allocation', .05), ('budget', .08), ('family_budget', .08),
        ('configuration_relation', .05), ('plan_domain', .05), ('section_contrast', .15),
        ('semantic_role_contrast', .25), ('mert_chart_alignment', .16), ('mert_rhythm_alignment', .04),
        ('mert_counterfactual', .06), ('section_contrast', .1), ('semantic_role_contrast', .35),
        ('audio_transition', .12), ('audio_counterfactual', .08), ('role_distribution', .2),
        ('role_variation', .08), ('configuration_tokens', .08), ('phrase_articulation', .18),
        ('hand_flow', .15), ('hand_geometry', .10), ('hand_reach', .12), ('tempo_hand', .14),
        ('articulation_allocation', .10), ('articulation_transition', .10),
        ('articulation_role_contrast', .15), ('mert_articulation_allocation', .05),
        ('mert_articulation_transition', .05), ('mert_articulation_role_contrast', .075),
    ):
        if name in parts:
            total = total + coefficient*parts[name]
    loss = (total * total.new_tensor(weights)).mean()
    # Most steps never reach a progress report. Keep only detached values
    # until the worker knows it is time to publish a breakdown.
    keys = tuple(parts)
    parts_cpu = tuple(v.detach() for v in parts.values())
    def metrics():
        values = torch.stack(parts_cpu).tolist()
        return {k: sum(x*w for x, w in zip(row, weights))/n for k, row in zip(keys, values)}
    return loss, metrics if defer_metrics else metrics()
