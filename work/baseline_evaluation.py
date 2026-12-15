"""Evaluate named baselines on unchanged held-out songs before promotion.

Teacher-forced losses test learning, not finished-chart playability. A model
promotion also requires a separate paired generation matrix against the old
planner. Importing this module does not import torch or start CUDA work.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import time

EVALUATION_SCHEMA = 'maigo-heldout-evaluation-2'
COMPARISON_SCHEMA = 'maigo-baseline-comparison-1'
GENERATION_SCHEMA = 'maigo-generation-comparison-1'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _json(value):
    if isinstance(value, (str, Path)):
        return json.loads(Path(value).read_text(encoding='utf-8'))
    return value


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _digest(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def audit_split_isolation(cache, split):
    """Check the entire index, including train rows excluded by label policy."""
    if split not in ('validation', 'test'):
        raise ValueError('Only validation or test may be evaluated for baseline promotion')
    root = Path(cache)
    schema = _json(root / 'schema.json')
    if schema.get('complete') is not True:
        raise ValueError('The feature cache is incomplete')
    songs, charts, counts = defaultdict(set), defaultdict(set), Counter()
    with (root / 'index.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            group = row['split']
            if group not in ('train', 'validation', 'test'):
                raise ValueError('Unknown split in cache index')
            songs[row['audio_sha256']].add(group)
            charts[str(Path(row['chart']).resolve()).casefold()].add(group)
            counts[group] += 1
    if not counts['train'] or not counts[split]:
        raise ValueError('Both training and held-out samples are required')
    if any(len(groups) != 1 for groups in songs.values()):
        raise ValueError('Audio identity leaks between train/validation/test')
    if any(len(groups) != 1 for groups in charts.values()):
        raise ValueError('Chart identity leaks between train/validation/test')
    if any(counts[group] != schema.get('splits', {}).get(group, 0)
           for group in ('train', 'validation', 'test')):
        raise ValueError('Cache split counts disagree with the complete index')
    return dict(passed=True, policy='audio-and-chart-disjoint-v1',
                splits=dict(counts), train_songs=sum('train' in v for v in songs.values()),
                heldout_songs=sum(split in v for v in songs.values()))


def _input_identity(cache, catalog_audit):
    cache = Path(cache).resolve()
    code = hashlib.sha256()
    for name in ('context_training_loss.py','context_objective_version.py','context_dataset_v4.py',
                 'context_transformer_v4.py','musical_model.py','model_v2.py','audio_padding_v4.py',
                 'training_hand_flow.py','training_fixed_clock.py','tempo_playability.py'):
        code.update(name.encode('utf-8')+b'\0'+sha256(Path(__file__).with_name(name)).encode('ascii'))
    return dict(cache=str(cache), index_sha256=sha256(cache / 'index.jsonl'),
                schema_sha256=sha256(cache / 'schema.json'),
                catalog_sha256=sha256(catalog_audit),
                evaluator_sha256=sha256(__file__), implementation_sha256=code.hexdigest())


def _records_identity(records):
    digest = hashlib.sha256()
    for row in records:
        value = {key: row.get(key) for key in
                 ('audio_sha256', 'chart', 'difficulty', 'start', 'end', 'plan_file',
                  'chart_type', 'level')}
        digest.update(json.dumps(value, sort_keys=True, ensure_ascii=False).encode('utf-8'))
        digest.update(b'\n')
    return digest.hexdigest()


def evaluation_targets(batch, device):
    """Remove supervision from model inputs and preserve real bar lengths.

    Evaluation always uses the new objective on both checkpoints. In particular,
    the hand-reach pairs must reach the loss, rather than disappear in a model's
    permissive **kwargs, and batch padding must not change per-window losses.
    """
    target = batch.pop('target').to(device, non_blocking=True)
    padding = batch.pop('previous_padding', target.eq(0)).to(device, non_blocking=True)
    batch.pop('target_prefix', None)
    batch.pop('quality_weights', None)
    targets = {key: batch.pop(key).to(device, non_blocking=True) for key in
               ('plan_target', 'rhythm_target', 'plan_valid', 'forbidden_tokens')}
    for key in ('hand_flow_weights', 'hand_reach_pairs', 'tempo_examples'):
        if key in batch:
            targets[key] = batch.pop(key).to(device, non_blocking=True)
    targets['bar_lengths'] = batch['bar_lengths'].tolist()
    return target, padding, targets


class WindowLossTotals:
    """Equal authored-window means, including an uneven final microbatch."""
    def __init__(self):
        self.values = defaultdict(float)
        self.windows = 0
        self.tokens = 0
        self.hand_reach_windows = 0
        self.hand_reach_pairs = 0
        self.hand_reach_wins = 0
        self.tempo_windows = 0

    def add(self, loss, parts, target, pairs=None, logits=None, tempo_examples=None):
        count = len(target)
        loss_value = float(loss)
        if count < 1 or not _finite(loss_value):
            raise ValueError('Held-out evaluation produced empty or non-finite losses')
        part_values = {}
        for key, value in parts.items():
            scalar = float(value)
            if not _finite(scalar):
                raise ValueError('Held-out evaluation produced empty or non-finite losses')
            part_values[key] = scalar
        self.windows += count
        if tempo_examples is not None:
            self.tempo_windows += int(tempo_examples[...,2].gt(0).any(1).sum())
        self.tokens += int(target.ne(0).sum())
        self.values['loss'] += loss_value * count
        for key, scalar in part_values.items():
            self.values[key] += scalar * count
        if pairs is not None:
            positions, alternatives, distances = pairs.unbind(-1)
            active = distances.gt(0)
            self.hand_reach_windows += int(active.any(1).sum())
            self.hand_reach_pairs += int(active.sum())
            if logits is not None:
                import torch
                rows = torch.arange(len(target), device=target.device)[:, None]
                authored = logits[rows, positions, target[rows, positions]]
                alternative = logits[rows, positions, alternatives]
                self.hand_reach_wins += int(((authored > alternative) & active).sum())

    def metrics(self):
        if not self.windows:
            raise ValueError('No held-out windows were evaluated')
        result = {key: value / self.windows for key, value in self.values.items()}
        # context_loss includes zero for windows without a pair. The release
        # criterion compares the supervised-window error, like v3_worker.
        result['hand_reach'] = (self.values['hand_reach'] / self.hand_reach_windows
                                if self.hand_reach_windows else None)
        result['hand_reach_win_rate'] = (self.hand_reach_wins / self.hand_reach_pairs
                                         if self.hand_reach_pairs else None)
        result['selection_score'] = result['token'] + .10 * result['plan'] + .02 * result['configuration_tokens']
        if result['hand_reach'] is not None:
            result['selection_score'] += .02 * result['hand_reach']
        if self.tempo_windows:
            result['tempo_hand'] = self.values['tempo_hand'] / self.tempo_windows
            result['selection_score'] += .03 * result['tempo_hand']
        return result


def evaluate_checkpoint(checkpoint, cache, catalog_audit, output=None, *, split='validation',
                        batch_size=4, num_workers=0, hand_flow=True, fixed_clock=True,
                        max_windows=0, audio_probe_batches=64, hand_reach=True,
                        audio_padding_policy=None):
    """Evaluate every labelled held-out window by default, without augmentation.

    max_windows is an explicitly diagnostic option. Such partial runs cannot
    pass compare_heldout, even when their losses are lower.
    """
    if (isinstance(batch_size, bool) or not 1 <= batch_size <= 8 or
            isinstance(num_workers, bool) or not 0 <= num_workers <= 8 or
            max_windows < 0 or audio_probe_batches < 1):
        raise ValueError('Invalid evaluation layout')
    checkpoint, cache = Path(checkpoint).resolve(), Path(cache).resolve()
    catalog_audit = Path(catalog_audit).resolve()
    input_identity = _input_identity(cache, catalog_audit)
    isolation = audit_split_isolation(cache, split)
    checkpoint_digest = sha256(checkpoint)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from chart_schema_v3 import ALPHABET
    from context_dataset_v4 import ContextDataset, MERTContextDataset, collate, mert_collate
    from context_transformer_v4 import (ContextChartTransformer, ContextChartTransformer043,
                                        ContextChartTransformer060, MERTModelConfig)
    from context_training_loss import (context_loss, displaced_bar_audio,
                                       semantic_role_delta_error, cross_song_plan_diversity)
    from context_objective_version import OBJECTIVE_VERSION
    from model_v2 import ModelConfig
    from learning_profile_v4 import BASE_PROFILE
    from chart_geometry_v4 import LEGACY_GEOMETRY
    from musical_structure import MULTISCALE_AUDIO_SCHEMA
    if not torch.cuda.is_available():
        raise RuntimeError('Full baseline evaluation requires CUDA; refusing a silent CPU fallback')
    random.seed(20260904)
    np.random.seed(20260904)
    torch.manual_seed(20260904)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    capability = torch.cuda.get_device_capability()
    torch.backends.cuda.matmul.allow_tf32 = capability[0] >= 8
    torch.backends.cudnn.allow_tf32 = capability[0] >= 8
    weights = torch.load(checkpoint, map_location='cpu', weights_only=False)
    classes = {cls.architecture: cls for cls in
               (ContextChartTransformer, ContextChartTransformer043, ContextChartTransformer060)}
    architecture = weights.get('schema')
    if architecture not in classes or weights.get('alphabet') != ALPHABET:
        raise ValueError('Unsupported checkpoint architecture or alphabet')
    mert = architecture == ContextChartTransformer060.architecture
    if mert:
        from mert_audio import validate_schema
        validate_schema(weights)
        validate_schema(_json(cache / 'schema.json'))
    profile = weights.get('learning_profile') or BASE_PROFILE
    reference_policy = weights.get('reference_policy') or 'verified-only-v1'
    checkpoint_audio_policy = weights.get('audio_padding_policy') or 'batch-padded-v1'
    from audio_padding_v4 import validate_audio_policy
    audio_policy = validate_audio_policy(audio_padding_policy or checkpoint_audio_policy)
    plan_policy = weights.get('plan_context_policy') or 'reference-plan-v1'
    training = dict(updates=weights.get('updates'), initialized_from=weights.get('initialized_from'),
                    objective_version=weights.get('objective_version'),
                    checkpoint_audio_padding_policy=checkpoint_audio_policy)
    model_config = (MERTModelConfig if mert else ModelConfig)(**weights['model_config'])
    model = classes[architecture](model_config, profile, audio_policy, plan_policy)
    model.load_state_dict(weights['model'], strict=True)
    del weights
    model.cuda().eval()
    bar_schema = ('bar-mean80-v1' if architecture == ContextChartTransformer.architecture
                  else MULTISCALE_AUDIO_SCHEMA)
    dataset = (MERTContextDataset if mert else ContextDataset)(
        cache, split, catalog_audit, bar_schema, reference_policy, profile,
        LEGACY_GEOMETRY, 'off')
    available = len(dataset)
    if not available:
        raise ValueError('No labelled held-out samples remain after source audit')
    if max_windows:
        dataset.records = dataset.records[:max_windows]
    if hand_flow:
        dataset.prepare_hand_flow()
    reach = dataset.prepare_hand_reach(tempo=True) if hand_reach else None
    clock = dataset.prepare_fixed_clock() if fixed_clock else None
    records_digest = _records_identity(dataset.records)
    songs = sorted({row['audio_sha256'] for row in dataset.records})
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        collate_fn=mert_collate if mert else collate,
                        num_workers=num_workers, pin_memory=True,
                        **({'prefetch_factor': 2} if num_workers else {}))
    probe_indices = set(np.linspace(0, len(loader)-1,
                                   min(audio_probe_batches, len(loader)), dtype=int).tolist())
    use_amp = capability[0] >= 7
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    totals = WindowLossTotals()
    role_error_sum, role_count = 0., 0
    native_gain_sum, native_gain_count, mert_gain_sum, mert_gain_count = 0., 0, 0., 0
    profiles, seen_profiles = [], set()
    started = time.monotonic()

    def move(value):
        return {k: move(v) for k, v in value.items()} if isinstance(value, dict) else value.cuda(non_blocking=True)

    def gain(predicted, shifted, valid, different):
        fields = (0, 1, 2, 3, 4, 9, 11)
        mask = valid.bool() & different[:, None]
        if not mask.any():
            return 0., 0
        target = targets['plan_target'].float()[:, :, fields]
        true_error = (predicted.float()[:, :, fields] - target).abs().mean(-1)
        wrong_error = (shifted.float()[:, :, fields] - target).abs().mean(-1)
        return float((wrong_error - true_error)[mask].sum()), int(mask.sum())

    with torch.inference_mode():
        for index, batch in enumerate(loader):
            target, previous_padding, targets = evaluation_targets(batch, 'cuda')
            batch = move(batch)
            with torch.autocast('cuda', dtype=dtype, enabled=use_amp):
                predictions = model(**batch, previous_padding=previous_padding)
                targets.update(section_roles=batch['section_roles'], objective_version=OBJECTIVE_VERSION,
                               bar_audio=batch['bar_audio'])
                loss, parts = context_loss(predictions, target, **targets)
                if not torch.isfinite(loss) or any(not math.isfinite(float(v)) for v in parts.values()):
                    raise ValueError('Held-out evaluation produced non-finite losses')
                totals.add(loss, parts, target, targets.get('hand_reach_pairs'), predictions['token'],
                           targets.get('tempo_examples'))
                error, amount = semantic_role_delta_error(
                    predictions['plan'], targets['plan_target'], batch['section_roles'], targets['plan_valid'])
                role_error_sum += float(error)
                role_count += amount
                for local, record in enumerate(dataset.records[index*batch_size:(index+1)*batch_size]):
                    group = (record['chart_type'], record['difficulty'], round(record['level']*2)/2)
                    identity = group, record['audio_sha256']
                    mask = targets['plan_valid'][local].bool()
                    if identity in seen_profiles or not mask.any():
                        continue
                    seen_profiles.add(identity)
                    profiles.append((group, record['audio_sha256'],
                                     predictions['plan'][local][mask].float().mean(0).cpu(),
                                     targets['plan_target'][local][mask].float().mean(0).cpu()))
                if index in probe_indices:
                    context = {k: v for k, v in batch.items() if k != 'previous'}
                    use_native_probe = hasattr(model, 'predict_native_probe')
                    shifted, different = displaced_bar_audio(batch['bar_audio'], batch['bar_lengths'])
                    if different.any():
                        probe_inputs = dict(context, bar_audio=shifted)
                        wrong_plan = (model.predict_native_probe(**probe_inputs) if use_native_probe
                                      else model.encode_context(**probe_inputs)[2])
                        delta, amount = gain(predictions['plan'], wrong_plan, targets['plan_valid'], different)
                        native_gain_sum += delta
                        native_gain_count += amount
                    if mert:
                        shifted, different = displaced_bar_audio(batch['mert_bar'], batch['mert_bar_lengths'])
                        if different.any():
                            probe_inputs = dict(context, mert_bar=shifted)
                            wrong_plan = (model.predict_native_probe(**probe_inputs) if use_native_probe
                                          else model.encode_context(**probe_inputs)[2])
                            delta, amount = gain(predictions['plan'], wrong_plan, targets['plan_valid'], different)
                            mert_gain_sum += delta
                            mert_gain_count += amount
            if index % 100 == 0 or index + 1 == len(loader):
                print(json.dumps(dict(stage='baseline_evaluation', checkpoint=str(checkpoint),
                                      split=split, batch=index+1, batches=len(loader)), ensure_ascii=False), flush=True)
    if sha256(checkpoint) != checkpoint_digest or _input_identity(cache, catalog_audit) != input_identity:
        raise ValueError('Evaluation inputs changed while metrics were being collected')
    metrics = totals.metrics()
    metrics.update(chorus_delta_mae=role_error_sum/role_count if role_count else None,
                   audio_alignment_gain=native_gain_sum/native_gain_count if native_gain_count else None,
                   mert_alignment_gain=mert_gain_sum/mert_gain_count if mert_gain_count else None)
    diversity = cross_song_plan_diversity(profiles)
    metrics['cross_song_diversity_ratio'] = diversity['ratio']
    report = dict(schema=EVALUATION_SCHEMA, complete=True, created=time.time(),
                  checkpoint=str(checkpoint), checkpoint_sha256=checkpoint_digest,
                  architecture=architecture, model_config=model_config.__dict__,
                  training=training, batch_size=batch_size, num_workers=num_workers,
                  objective_version=OBJECTIVE_VERSION, reference_policy=reference_policy,
                  learning_profile=profile, audio_padding_policy=audio_policy, plan_context_policy=plan_policy,
                  audio_policy_override=audio_padding_policy,
                  inputs=input_identity, split=split, split_isolation=isolation,
                  full_split=totals.windows == available, available_windows=available, evaluated_windows=totals.windows,
                  heldout_songs=len(songs), sample_manifest_sha256=records_digest,
                  heldout_audio_sha256=songs, tokens=totals.tokens, augmentation=False,
                  loss_basis='chart_windows',
                  annotations=dict(hand_flow=bool(hand_flow), fixed_clock=bool(fixed_clock), hand_reach=bool(hand_reach)),
                  fixed_clock=clock, hand_reach=reach, quality_weighting=False,
                  hand_reach_windows=totals.hand_reach_windows, hand_reach_pairs=totals.hand_reach_pairs,
                  tempo_windows=totals.tempo_windows,
                  audio_probe_policy='evenly-spaced-v1', audio_probe_batches=len(probe_indices),
                  audio_probe_bars=native_gain_count, mert_probe_bars=mert_gain_count,
                  chorus_delta_windows=role_count, diversity_pairs=diversity['pairs'],
                  metrics=metrics, device=torch.cuda.get_device_name(), device_type='cuda',
                  duration_seconds=time.monotonic()-started,
                  limitations=['Teacher-forced likelihood is not a finished-chart playability test.',
                               'Prior chart context is authored; plan conditioning is predicted only.',
                               'Automatic generation scores do not replace human playtesting.'])
    if output is not None:
        from v3_worker import atomic
        atomic(output, report)
    return report


def compare_heldout(initial_report, candidate_report, *, min_relative_improvement=.01):
    """Fail closed unless both complete evaluations cover identical songs."""
    initial, candidate = _json(initial_report), _json(candidate_report)
    from context_objective_version import OBJECTIVE_VERSION
    issues = []
    for label, report in (('initial', initial), ('candidate', candidate)):
        if (report.get('schema') != EVALUATION_SCHEMA or report.get('complete') is not True or
                report.get('full_split') is not True or report.get('augmentation') is not False or
                report.get('quality_weighting') is not False or report.get('device_type') != 'cuda' or
                report.get('split') not in ('validation', 'test') or
                report.get('split_isolation', {}).get('passed') is not True):
            issues.append(label + ': incomplete or non-heldout evaluation')
        if report.get('heldout_songs', 0) < 16 or report.get('evaluated_windows', 0) < 128:
            issues.append(label + ': insufficient heldout song coverage')
        if report.get('annotations') != dict(hand_flow=True, fixed_clock=True, hand_reach=True):
            issues.append(label + ': hand-flow/fixed-clock/hand-reach annotations missing')
        if report.get('loss_basis') != 'chart_windows':
            issues.append(label + ': per-window loss reduction missing')
        if report.get('objective_version') != OBJECTIVE_VERSION:
            issues.append(label + ': current training objective was not evaluated')
        inputs = report.get('inputs', {})
        if (not all(_digest(inputs.get(key)) for key in
                    ('index_sha256', 'schema_sha256', 'catalog_sha256', 'evaluator_sha256', 'implementation_sha256')) or
                not _digest(report.get('sample_manifest_sha256'))):
            issues.append(label + ': evaluation input digests are incomplete')
        isolation = report.get('split_isolation', {})
        audio_ids = report.get('heldout_audio_sha256', [])
        if (isolation.get('policy') != 'audio-and-chart-disjoint-v1' or
                isolation.get('train_songs', 0) < 1 or
                isolation.get('splits', {}).get('train', 0) < 1 or
                isolation.get('splits', {}).get(report.get('split'), 0) < report.get('evaluated_windows', 0) or
                len(set(audio_ids)) != report.get('heldout_songs') or
                not all(_digest(value) for value in audio_ids)):
            issues.append(label + ': disjoint heldout evidence is incomplete')
        try:
            if sha256(report['checkpoint']) != report['checkpoint_sha256']:
                issues.append(label + ': checkpoint digest mismatch')
        except (OSError, KeyError, TypeError):
            issues.append(label + ': checkpoint is unavailable')
    for key in ('inputs', 'split', 'sample_manifest_sha256', 'evaluated_windows', 'tokens',
                'architecture', 'model_config', 'reference_policy', 'objective_version',
                'batch_size', 'audio_padding_policy', 'audio_policy_override', 'plan_context_policy',
                'audio_probe_policy', 'audio_probe_batches', 'audio_probe_bars', 'mert_probe_bars',
                'chorus_delta_windows', 'diversity_pairs', 'heldout_audio_sha256',
                'hand_reach_windows', 'hand_reach_pairs', 'tempo_windows', 'loss_basis'):
        if initial.get(key) != candidate.get(key):
            issues.append('Evaluation contract differs: ' + key)
    if not initial.get('checkpoint_sha256') or initial.get('checkpoint_sha256') == candidate.get('checkpoint_sha256'):
        issues.append('Candidate must contain changed weights')
    before, after = initial.get('metrics', {}), candidate.get('metrics', {})
    improvement = None
    old, new = before.get('selection_score'), after.get('selection_score')
    if not _finite(old) or not _finite(new) or old <= 0:
        issues.append('Invalid token/plan/configuration composite')
    else:
        improvement = (old-new)/old
        if improvement < min_relative_improvement:
            issues.append('Heldout composite improved by less than the required fraction')
    # Lower is better for these chart-supervised errors. A small absolute
    # tolerance avoids making near-zero auxiliaries decide the release.
    for key, relative, absolute in (
            ('token', .01, .001), ('plan', .05, .0005),
            ('configuration_tokens', .03, .001), ('rhythm', .05, .001),
            ('constraint', .05, .0005), ('hand_flow', .05, .0005),
            ('hand_geometry', .03, .001), ('chorus_delta_mae', .05, .001),
            ('hand_reach', .05, .001), ('tempo_hand', .05, .001),
            ('articulation_allocation', .05, .001),
            ('articulation_transition', .05, .001), ('articulation_role_contrast', .05, .001)):
        old, new = before.get(key), after.get(key)
        if not _finite(old) or not _finite(new):
            issues.append('Required metric unavailable: ' + key)
        elif new > old + max(absolute, abs(old)*relative):
            issues.append('Metric regressed: ' + key)
    for key in ('audio_alignment_gain', 'mert_alignment_gain'):
        old, new = before.get(key), after.get(key)
        if not _finite(old) or not _finite(new):
            issues.append('Audio displacement evidence unavailable: ' + key)
        elif new <= 0 or new < old - max(.001, abs(old)*.10):
            issues.append('Audio alignment regressed or is not positive: ' + key)
    old, new = before.get('hand_reach_win_rate'), after.get('hand_reach_win_rate')
    if (not _finite(old) or not _finite(new) or not 0 <= old <= 1 or not 0 <= new <= 1 or
            candidate.get('hand_reach_windows', 0) < 32 or candidate.get('hand_reach_pairs', 0) < 128):
        issues.append('Insufficient contextual hand-reach evidence')
    elif new < old - .02:
        issues.append('Contextual hand-reach ranking win rate regressed')
    old, new = before.get('cross_song_diversity_ratio'), after.get('cross_song_diversity_ratio')
    if (not _finite(old) or not _finite(new) or old <= 0 or new <= 0 or
            candidate.get('diversity_pairs', 0) < 32):
        issues.append('Cross-song diversity evidence unavailable')
    elif abs(math.log(new)) > abs(math.log(old)) + .10:
        issues.append('Cross-song diversity moved farther from authored spread')
    if candidate.get('chorus_delta_windows', 0) < 8:
        issues.append('Insufficient verse-to-chorus evidence')
    return dict(passed=not issues, issues=issues,
                initial_checkpoint=initial.get('checkpoint'), initial_sha256=initial.get('checkpoint_sha256'),
                candidate_checkpoint=candidate.get('checkpoint'), candidate_sha256=candidate.get('checkpoint_sha256'),
                relative_improvement=improvement, minimum_relative_improvement=min_relative_improvement,
                metrics_before=before, metrics_after=after,
                split=candidate.get('split'), heldout_songs=candidate.get('heldout_songs'),
                evaluated_windows=candidate.get('evaluated_windows'),
                evaluation_inputs=candidate.get('inputs'), sample_manifest_sha256=candidate.get('sample_manifest_sha256'))


def build_comparison_report(initial_report, candidate_report, generation_report,
                            baseline_checkpoint, output=None):
    """Combine distinct held-out-learning and real-generation release gates."""
    initial, candidate, generation = _json(initial_report), _json(candidate_report), _json(generation_report)
    heldout = compare_heldout(initial, candidate)
    generation = dict(generation)
    issues = []
    baseline = Path(baseline_checkpoint).resolve()
    baseline_digest = sha256(baseline)
    if (generation.get('schema') != GENERATION_SCHEMA or generation.get('passed') is not True or
            generation.get('candidate_sha256') != candidate.get('checkpoint_sha256') or
            generation.get('baseline_sha256') != baseline_digest):
        issues.append('Generation matrix is unvalidated or bound to different weights')
    cases = generation.get('cases', [])
    audio_ids={row.get('audio_sha256') for row in cases if isinstance(row,dict)}
    sample_keys=[row.get('sample_key') for row in cases if isinstance(row,dict)]
    if (len(cases)<12 or len(audio_ids)<6 or len(set(sample_keys))!=len(cases)
            or any(not _digest(value) or value not in candidate.get('heldout_audio_sha256',[]) for value in audio_ids)):
        issues.append('Generation matrix requires 12 unique paired cases from six held-out audio identities')
    capabilities = {(row.get('chart_type'), row.get('mode')) for row in cases}
    required = {(kind, mode) for kind in ('standard', 'dx') for mode in ('audio', 'fit')}
    if not required.issubset(capabilities):
        issues.append('Generation matrix must include standard/DX and Audio/Fit')
    if not cases or any(row.get('passed') is not True or not row.get('sample_key') for row in cases):
        issues.append('Each paired generation case requires a successful result and sample identity')
    for audio_id in audio_ids:
        if {row.get('mode') for row in cases if row.get('audio_sha256')==audio_id}!={'audio','fit'}:
            issues.append('Every generation song requires both Audio and Fit results')
    generation['passed'] = not issues
    generation['gate_issues'] = issues
    report = dict(schema=COMPARISON_SCHEMA, created=time.time(),
                  candidate_checkpoint=candidate.get('checkpoint'), candidate_sha256=candidate.get('checkpoint_sha256'),
                  baseline_checkpoint=str(baseline), baseline_sha256=baseline_digest,
                  comparisons=dict(heldout=heldout, generation=generation),
                  passed=heldout['passed'] is True and generation['passed'] is True,
                  limitations=['This gate records measured improvement, not a promise of official-chart quality.',
                               'Automatic metrics require subsequent human playtesting.'])
    if output is not None:
        from v3_worker import atomic
        atomic(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--catalog-audit', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=('validation', 'test'), default='validation')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--max-windows', type=int, default=0, help='Diagnostic only; blocks promotion')
    parser.add_argument('--audio-probe-batches', type=int, default=64)
    parser.add_argument('--skip-hand-flow', action='store_true', help='Diagnostic only; blocks promotion')
    parser.add_argument('--skip-fixed-clock', action='store_true', help='Diagnostic only; blocks promotion')
    parser.add_argument('--skip-hand-reach', action='store_true', help='Diagnostic only; blocks promotion')
    parser.add_argument('--audio-padding-policy',
                        choices=('batch-padded-v1','valid-length-v2','native-mert-valid-length-v3'),
                        help='Use one explicit inference policy for both checkpoints in a controlled comparison')
    args = parser.parse_args()
    evaluate_checkpoint(args.checkpoint, args.cache, args.catalog_audit, args.output, split=args.split,
                        batch_size=args.batch_size, num_workers=args.num_workers,
                        max_windows=args.max_windows, audio_probe_batches=args.audio_probe_batches,
                        hand_flow=not args.skip_hand_flow, fixed_clock=not args.skip_fixed_clock,
                        hand_reach=not args.skip_hand_reach, audio_padding_policy=args.audio_padding_policy)


if __name__ == '__main__':
    main()
