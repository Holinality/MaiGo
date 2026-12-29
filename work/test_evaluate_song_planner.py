import math
import unittest

import torch

from evaluate_song_planner import errors, legal_plan, paired_rows, summarize


class PairedEvaluationTests(unittest.TestCase):
    def test_masks_and_signed_changes_do_not_bridge_a_gap(self):
        row = dict(roles=torch.tensor([2, 2, 3, 3, 3, 3]),
                   valid=torch.tensor([True, True, True, False, True, True]),
                   plan=torch.zeros(6, 12), rhythm=torch.zeros(6, 16))
        row['rhythm'][[0, 3], 5] = 1
        plan = torch.tensor([1., 3., 5., float('nan'), 11., 11.])[:, None].expand(-1, 12)
        logits = torch.zeros(6, 16)
        logits[3] = float('nan')
        scores = errors(row, plan, logits)
        self.assertEqual(scores['event_rate'].tolist(), [1, 3, 5, 11, 11])
        self.assertEqual(scores['within_section_delta_mae'].tolist(), [2, 0])
        self.assertEqual(scores['section_mean_mae'].tolist(), [2, 5, 11])
        self.assertEqual(scores['section_delta_mae'].tolist(), [3])
        self.assertAlmostEqual(scores['rhythm_ce'].item(), math.log(16))

    def test_reject_substitution_and_duplicate_baseline(self):
        def entry(split, name):
            return dict(plan_file=name + '.plan.npz', audio_sha256=name,
                        level=13., split=split, difficulty=5, valid=torch.ones(2, dtype=torch.bool))
        rows = [entry('validation', 'one'), entry('validation', 'two'), entry('train', 'train')]
        data = dict(schema='maigo-song-features-v1', base_sha256='base', catalog_sha256='catalog',
                    rows=rows)
        manifest = dict(checkpoint_sha256='base', catalog_sha256='catalog', guidance=False,
                        references=False, prior=False, sustain=False, counts={'validation': 2},
                        entries=[dict(file=r['plan_file'], split=r['split'], level=r['level'],
                                      bars=2, audio_sha256=r['audio_sha256']) for r in rows[:2]])
        self.assertEqual(paired_rows(data, manifest, 'validation'), rows[:2])
        manifest['entries'][1]['audio_sha256'] = 'wrong'
        with self.assertRaises(ValueError):
            paired_rows(data, manifest, 'validation')
        manifest['entries'][1] = manifest['entries'][0]
        with self.assertRaises(ValueError):
            paired_rows(data, manifest, 'validation')

    def test_one_vote_per_song_and_no_missing_metric_win(self):
        def score(*values):
            return {'m': [torch.tensor(v, dtype=torch.float64) for v in values]}
        songs = {'a': dict(e12=score([0.], [2., 1.]), song=score([0.], [0., 0.])),
                 'b': dict(e12=score([0.]), song=score([1.])),
                 'c': dict(e12=score([]), song=score([]))}
        metric = summarize(songs, 'e12')['m']
        self.assertEqual((metric['songs'], metric['better'], metric['worse']), (2, 1, 1))
        self.assertEqual(metric['delta'], 0.)
        self.assertEqual(metric['pooled_e12'], .75)
        self.assertEqual(metric['pooled_song'], .25)
        original = torch.tensor([[2., -1., 4., *([0.] * 9)]])
        self.assertEqual(legal_plan(original)[0, :3].tolist(), [2., 2., 1.])
        self.assertEqual(original[0, 1], -1.)


if __name__ == '__main__':
    unittest.main()
