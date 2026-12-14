import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from baseline_evaluation import (COMPARISON_SCHEMA, EVALUATION_SCHEMA, GENERATION_SCHEMA,
                                  audit_split_isolation, build_comparison_report,
                                  compare_heldout, sha256, evaluation_targets, WindowLossTotals)
from context_objective_version import OBJECTIVE_VERSION


class EvaluationGateTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.old = self.root / 'initial.pt'
        self.new = self.root / 'candidate.pt'
        self.planner = self.root / 'planner.pt'
        for path in (self.old, self.new, self.planner):
            path.write_bytes(path.name.encode())

    def report(self, path):
        metrics = dict(selection_score=1., token=.97, plan=.1,
                       configuration_tokens=1., rhythm=1., constraint=.1,
                       hand_flow=.1, hand_geometry=1., chorus_delta_mae=.1,
                       articulation_allocation=.1, articulation_transition=.1,
                       articulation_role_contrast=.1,
                       hand_reach=.1, hand_reach_win_rate=.8,tempo_hand=.1,
                       audio_alignment_gain=.02, mert_alignment_gain=.02,
                       cross_song_diversity_ratio=.5)
        return dict(schema=EVALUATION_SCHEMA, complete=True, full_split=True,
                    augmentation=False, quality_weighting=False, device_type='cuda',
                    split='test', split_isolation=dict(passed=True, policy='audio-and-chart-disjoint-v1',
                                                       train_songs=100, splits=dict(train=1000, test=200)),
                    heldout_songs=20, evaluated_windows=200, tokens=20000,
                    annotations=dict(hand_flow=True, fixed_clock=True, hand_reach=True),
                    loss_basis='chart_windows', hand_reach_windows=100, hand_reach_pairs=400,
                    checkpoint=str(path), checkpoint_sha256=sha256(path),
                    inputs=dict(index_sha256='a'*64, schema_sha256='b'*64, catalog_sha256='c'*64,
                                evaluator_sha256='d'*64, implementation_sha256='f'*64),
                    sample_manifest_sha256='e'*64, architecture='mert', model_config={'d_model': 8},
                    reference_policy='same', objective_version=OBJECTIVE_VERSION,
                    audio_probe_policy='evenly-spaced-v1', audio_probe_batches=64,
                    audio_probe_bars=500, mert_probe_bars=500, chorus_delta_windows=50,
                    diversity_pairs=100, heldout_audio_sha256=[format(i, '064x') for i in range(20)], metrics=metrics)

    def improved_pair(self):
        old, new = self.report(self.old), self.report(self.new)
        new['metrics'].update(selection_score=.97, token=.94, cross_song_diversity_ratio=.55)
        return old, new

    def generation_cases(self):
        return [dict(chart_type='standard' if song<3 else 'dx',mode=mode,passed=True,
                     sample_key=str(song)+'-'+mode,audio_sha256=format(song,'064x'))
                for song in range(6) for mode in ('audio','fit')]

    def test_improved_complete_same_song_evaluations_pass(self):
        old, new = self.improved_pair()
        report = compare_heldout(old, new)
        self.assertIs(report['passed'], True)
        self.assertAlmostEqual(report['relative_improvement'], .03)

    def test_checkpoint_digest_is_rechecked(self):
        old, new = self.improved_pair()
        self.new.write_bytes(b'replaced')
        self.assertIn('candidate: checkpoint digest mismatch', compare_heldout(old, new)['issues'])

    def test_partial_weighted_augmented_train_cpu_or_small_evaluations_fail(self):
        mutations = [dict(full_split=False), dict(quality_weighting=True), dict(augmentation=True),
                     dict(split='train'), dict(device_type='cpu'), dict(heldout_songs=1),
                     dict(evaluated_windows=10), dict(annotations={}), dict(complete=False),
                     dict(loss_basis='tokens'), dict(hand_reach_windows=0), dict(hand_reach_pairs=0),
                     dict(split_isolation={'passed': 1})]
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                old, new = self.improved_pair()
                new.update(mutation)
                self.assertIs(compare_heldout(old, new)['passed'], False)

    def test_changed_dataset_or_objective_cannot_claim_improvement(self):
        for key in ('inputs', 'sample_manifest_sha256', 'objective_version', 'reference_policy'):
            old, new = self.improved_pair()
            new[key] = {'changed': True} if key == 'inputs' else 'different'
            self.assertIs(compare_heldout(old, new)['passed'], False)

    def test_same_or_insufficiently_changed_weights_fail(self):
        old, new = self.improved_pair()
        new['metrics']['selection_score'] = .995
        self.assertIs(compare_heldout(old, new)['passed'], False)
        new = copy.deepcopy(old)
        self.assertIs(compare_heldout(old, new)['passed'], False)

    def test_improved_loss_cannot_hide_missing_or_regressed_quality_metric(self):
        for key, value in (('hand_geometry', 2.), ('articulation_transition', 1.),
                           ('chorus_delta_mae', None), ('audio_alignment_gain', -.01),
                           ('cross_song_diversity_ratio', .1), ('token', float('nan'))):
            old, new = self.improved_pair()
            new['metrics'][key] = value
            self.assertIs(compare_heldout(old, new)['passed'], False)

    def test_hand_reach_supervision_and_win_rate_cannot_regress(self):
        for key, value in (('hand_reach', .2), ('hand_reach', None), ('hand_reach_win_rate', .7),
                           ('tempo_hand', .2), ('tempo_hand', None)):
            old, new = self.improved_pair()
            new['metrics'][key] = value
            self.assertIs(compare_heldout(old, new)['passed'], False)

    def test_shared_legacy_objective_cannot_bypass_new_comparison(self):
        old, new = self.improved_pair()
        old['objective_version'] = new['objective_version'] = 'maigo-0.6-articulation-distribution-20261206'
        self.assertIs(compare_heldout(old, new)['passed'], False)

    def test_both_learning_and_paired_generation_matrix_are_required(self):
        old, new = self.improved_pair()
        generation = dict(schema=GENERATION_SCHEMA, passed=True,
                          candidate_sha256=sha256(self.new), baseline_sha256=sha256(self.planner),
                          cases=self.generation_cases())
        report = build_comparison_report(old, new, generation, self.planner)
        self.assertEqual(report['schema'], COMPARISON_SCHEMA)
        self.assertIs(report['passed'], True)
        self.assertIs(report['comparisons']['heldout']['passed'], True)
        generation['cases'].pop()
        self.assertIs(build_comparison_report(old, new, generation, self.planner)['passed'], False)
        generation['cases'] = [dict(chart_type='dx', mode='audio', passed='true', sample_key='one')]
        self.assertIs(build_comparison_report(old, new, generation, self.planner)['passed'], False)

    def test_generation_result_cannot_refer_to_different_weights(self):
        old, new = self.improved_pair()
        generation = dict(schema=GENERATION_SCHEMA, passed=True,
                          candidate_sha256='other', baseline_sha256=sha256(self.planner),
                          cases=self.generation_cases())
        self.assertIs(build_comparison_report(old, new, generation, self.planner)['passed'], False)

    def test_index_rejects_same_audio_or_chart_in_distinct_splits(self):
        cache = self.root / 'cache'
        cache.mkdir()
        (cache/'schema.json').write_text(json.dumps(dict(complete=True, splits=dict(train=1, test=1))),
                                         encoding='utf-8')
        rows = [dict(audio_sha256='a', chart='one', split='train'),
                dict(audio_sha256='b', chart='two', split='test')]
        def write():
            (cache/'index.jsonl').write_text('\n'.join(json.dumps(row) for row in rows), encoding='utf-8')
        write()
        self.assertIs(audit_split_isolation(cache, 'test')['passed'], True)
        rows[1]['audio_sha256'] = 'a'
        write()
        with self.assertRaisesRegex(ValueError, 'Audio identity'):
            audit_split_isolation(cache, 'test')
        rows[1].update(audio_sha256='b', chart='one')
        write()
        with self.assertRaisesRegex(ValueError, 'Chart identity'):
            audit_split_isolation(cache, 'test')


class EvaluationReductionTests(unittest.TestCase):
    def test_real_loss_is_equal_window_and_receives_hand_pairs_and_real_bar_lengths(self):
        import torch
        from context_training_loss import context_loss
        from chart_schema_v3 import VOCAB_SIZE
        generator = torch.Generator().manual_seed(812)
        logits = torch.randn(3, 4, VOCAB_SIZE, generator=generator)
        plan = torch.rand(3, 9, 12, generator=generator)
        expected = torch.rand(3, 9, 12, generator=generator)
        target = torch.tensor([[3, 2, 0, 0], [4, 5, 2, 0], [6, 7, 8, 2]])
        lengths = [4, 6, 9]
        pairs = torch.tensor([[[0, 11, 2]], [[0, 0, 0]], [[1, 11, 3]]])

        def evaluate(groups):
            accumulator = WindowLossTotals()
            for start, end in groups:
                bars = max(lengths[start:end])
                rhythm = torch.zeros(end-start, bars, 16)
                batch = dict(target=target[start:end].clone(), previous=target[start:end].clone(),
                    quality_weights=torch.full((end-start,), 4.), target_prefix=torch.zeros(end-start),
                    plan_target=expected[start:end, :bars], rhythm_target=rhythm,
                    plan_valid=torch.arange(bars)[None, :] < torch.tensor(lengths[start:end])[:, None],
                    forbidden_tokens=torch.empty(end-start, 0, 2, dtype=torch.long),
                    bar_lengths=torch.tensor(lengths[start:end]), hand_reach_pairs=pairs[start:end])
                actual, padding, targets = evaluation_targets(batch, 'cpu')
                self.assertNotIn('hand_reach_pairs', batch)
                self.assertNotIn('quality_weights', batch)
                self.assertNotIn('target_prefix', batch)
                self.assertEqual(targets['bar_lengths'], lengths[start:end])
                self.assertEqual(batch['bar_lengths'].tolist(), lengths[start:end])
                self.assertEqual(padding.tolist(), actual.eq(0).tolist())
                predictions = dict(token=logits[start:end], plan=plan[start:end, :bars], rhythm=rhythm)
                loss, parts = context_loss(predictions, actual, objective_version=OBJECTIVE_VERSION, **targets)
                accumulator.add(loss, parts, actual, targets['hand_reach_pairs'], predictions['token'])
            return accumulator

        all_at_once = evaluate([(0, 3)])
        uneven = evaluate([(0, 2), (2, 3)])
        singles = evaluate([(0, 1), (1, 2), (2, 3)])
        for key, value in all_at_once.metrics().items():
            self.assertAlmostEqual(value, uneven.metrics()[key], places=5, msg=key)
            self.assertAlmostEqual(value, singles.metrics()[key], places=5, msg=key)
        self.assertEqual(all_at_once.windows, 3)
        self.assertEqual(all_at_once.tokens, 9)
        self.assertEqual(all_at_once.hand_reach_windows, 2)
        self.assertEqual(all_at_once.hand_reach_pairs, 2)
        self.assertGreater(all_at_once.metrics()['hand_reach'], 0)

    def test_empty_and_nonfinite_batches_fail(self):
        import torch
        totals = WindowLossTotals()
        with self.assertRaisesRegex(ValueError, 'No held-out'):
            totals.metrics()
        with self.assertRaisesRegex(ValueError, 'non-finite'):
            totals.add(float('nan'), {}, torch.tensor([[1]]))


class NamedPipelineCompatibilityTests(unittest.TestCase):
    def test_old_job_is_rejected_without_silently_rewriting_its_objective(self):
        from train_named_baseline import validate_training_config
        config = dict(model_name='Anon', init_checkpoint='initial.pt',
                      objective_version='maigo-0.6-articulation-distribution-20261206')
        original = copy.deepcopy(config)
        with self.assertRaisesRegex(ValueError, 'Prepare a new fine-tuning job'):
            validate_training_config(config)
        self.assertEqual(config, original)
        config['objective_version'] = OBJECTIVE_VERSION
        validate_training_config(config)
        config['resume'] = 'checkpoint.pt'
        with self.assertRaisesRegex(ValueError, 'fresh Anon'):
            validate_training_config(config)

    def test_both_checkpoints_evaluate_under_the_candidates_explicit_audio_policy(self):
        from train_named_baseline import evaluation_command
        config = dict(cache='full-cache', catalog_audit='source-audit.json')
        policy = 'native-mert-valid-length-v3'
        for checkpoint in ('initial.pt', 'candidate.pt'):
            args = list(map(str, evaluation_command(checkpoint, config, 'metrics.json', policy)))
            self.assertEqual(args[args.index('--audio-padding-policy')+1], policy)
            self.assertEqual(args[args.index('--split')+1], 'test')
            self.assertNotIn('--max-windows', args)
        with self.assertRaisesRegex(ValueError, 'missing its audio padding'):
            evaluation_command('candidate.pt', config, 'metrics.json', None)


if __name__ == '__main__':
    unittest.main()
