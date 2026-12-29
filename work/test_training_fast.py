"""Coverage, probe, resume and incremental dataset invariants."""
from pathlib import Path
import json
import tempfile
import unittest

import torch

from context_training_loss import displaced_bar_audio
from prepare_song_features import _register, _prior_rows, _identity, _extend_identity, digest
from resume_sampler import SkipBatches
from training_fast import UpdateBatches, displaced_bars, training_inputs


class FastTrainingTests(unittest.TestCase):
    def test_exact_update_membership_and_resume(self):
        lengths = [2, 90, 15, 54, 1, 48, 4, 23] * 10
        src = [dict(tokens=[1]*k) for k in lengths]
        # Include a duplicate, a partial update, and a partial last batch.
        order = list(range(len(lengths))) + [1, 0]
        batches = [order[i:i+4] for i in range(0, len(order), 4)]
        for n in [1,3,4,6,7,12]:
            sampler = UpdateBatches(batches, src, n)
            rows = list(sampler)
            self.assertEqual(len(sampler), len(batches))
            self.assertEqual(rows[::4], batches[::4])
            self.assertEqual(rows[-1], batches[-1])
            self.assertEqual(list(map(len, rows)), list(map(len, batches)))
            for i in range(0, len(batches), n):
                self.assertCountEqual(sum(rows[i:i+n], []), sum(batches[i:i+n], []))
            def work(records):
                return sum(len(r)*max(lengths[k] for k in r) for r in records)
            self.assertLessEqual(work(rows), work(batches))
            if n == 6:
                self.assertLess(work(rows), work(batches))
            self.assertEqual(list(SkipBatches(sampler, 6)), rows[6:])

    def test_audio_probes_and_padding(self):
        for dtype in (torch.float32, torch.float16):
            x = torch.arange(6*11*3).view(6,11,3).to(dtype)
            x[4,:] = 1
            lens = torch.tensor([1,3,4,9,7,11])
            a, mask = displaced_bars(x, lens)
            b, expected = displaced_bar_audio(x, lens)
            torch.testing.assert_close(a, b)
            torch.testing.assert_close(mask, expected)

    def test_invalid_cpu_labels_before_transfer(self):
        for val, tag in [(3,0),(2,-1),(1,11)]:
            with self.assertRaises(ValueError):
                training_inputs(dict(chart_type=torch.tensor([val]),
                                     section_roles=torch.tensor([[tag]]),
                                     bar_audio=torch.zeros(1,1,3)),True)

    def test_incremental_no_leak_or_duplicate(self):
        a = dict(audio_sha256='d'*64, split='train', plan_file='a',difficulty=4)
        groups, files = {}, set()
        _register(a, groups, files, set())
        old = {(a['audio_sha256'], 4)}
        for b in (a, dict(a,plan_file='b'),dict(a,plan_file='c',difficulty=5,split='test')):
            with self.assertRaises(ValueError):
                _register(b, groups, files, old)
        _register(dict(a,plan_file='d',difficulty=5), groups, files, old)
        self.assertEqual(files, {'a','d'})

    def test_cache_provenance(self):
        from build_song_cache import MERT, KIND
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            audit, index, features = root/'audit', root/'index.jsonl', root/'features.pt'
            audit.write_text('{}')
            index.write_text('x')
            ck = dict(MERT, catalog_sha256='old')
            schema = dict(MERT, cache_kind=KIND, catalog_sha256=digest(audit),
                          index_sha256=digest(index))
            current = _identity(root, schema, audit, ck)
            self.assertEqual(current,(digest(audit),digest(index)))
            self.assertEqual(_extend_identity(None, current), current)
            self.assertNotEqual(_extend_identity(('a','b'),current),current)
            with self.assertRaises(ValueError):
                _identity(root, MERT, audit, ck)
            index.write_text('y')
            with self.assertRaises(ValueError):
                _identity(root, schema, audit, ck)
            torch.save(dict(schema='maigo-song-features-v1',rows=[1],base_sha256='model',
                            catalog_sha256='old',index_sha256='index'),features)
            self.assertEqual(_prior_rows(features, 'model','old'), ([1],('old','index')))
            for model, catalog in [('other','old'),('model','other')]:
                with self.assertRaises(ValueError):
                    _prior_rows(features, model, catalog)


if __name__ == '__main__':
    unittest.main()
