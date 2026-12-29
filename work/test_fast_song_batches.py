"""CPU-only checks for packing, train-only normalization and legacy features."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from fast_song_batches import FIELDS, PackedSongs, place_splits
from train_song_planner import batches, pack, split_rows, stats, train


CPU = torch.device('cpu')


def rows(n, split='train'):
    g = torch.Generator().manual_seed(413)
    items = []
    for i in range(n):
        length = 4 + (i*5) % 9
        mask = torch.ones(length, dtype=torch.bool)
        mask[1] = False
        x = torch.randn(length, 196, generator=g).half()
        x[0, 0] = i
        x[1] = 512  # A masked bar is not part of the normalizer.
        items.append(dict(x=x, valid=mask, roles=torch.arange(length) % 8,
                          plan=torch.rand(length, 12, generator=g),
                          rhythm=torch.rand(length, 16, generator=g).softmax(-1),
                          split=split, audio_sha256=f'{split}-{i}', plan_file=f'{split}-{i}.plan.npz'))
    return items


class PackedSongTests(unittest.TestCase):
    def test_variable_lengths_and_rng_order_exactly_match_classic_batches(self):
        data = rows(77)
        packed = PackedSongs(data)
        self.assertEqual(len(packed.fields[0]), 1+sum(len(r['valid']) for r in data))
        self.assertTrue(all(t.is_contiguous() for t in packed.fields))
        expected_rng, actual_rng = random.Random(43), random.Random(43)
        for shuffled in (False, True, True):
            classic = batches(data, 6, expected_rng if shuffled else None)
            fresh = packed.batches(6, CPU, actual_rng if shuffled else None)
            for expected, actual in zip(classic, fresh, strict=True):
                for key, left, right in zip(FIELDS, pack(expected, CPU), actual, strict=True):
                    self.assertTrue(torch.equal(left, right), key)
                    self.assertEqual(left.dtype, right.dtype)
            self.assertEqual(expected_rng.getstate(), actual_rng.getstate())

    def test_stats_exclude_padding_invalid_bars_and_other_splits(self):
        data = rows(275)
        data[0]['x'][1] = float('nan')
        packed = PackedSongs(data)
        for key in ('x', 'plan'):
            for a, b in zip(packed.stats(key), stats(data, key), strict=True):
                torch.testing.assert_close(a, b)
        for split in ('validation', 'test'):
            with self.assertRaisesRegex(ValueError, 'training split'):
                PackedSongs(rows(1, split)).stats('x')
        invalid = rows(2)
        invalid[0]['roles'] = invalid[0]['roles'][:-1]
        with self.assertRaisesRegex(ValueError, 'roles'):
            PackedSongs(invalid)

    def test_same_audio_in_other_split_rejected_before_packing(self):
        data = rows(1)+rows(1,'validation')
        data[1]['audio_sha256'] = data[0]['audio_sha256'].upper()+' '
        with self.assertRaisesRegex(ValueError, 'leakage'):
            split_rows(dict(schema='maigo-song-features-v1', rows=data))

    def test_cpu_low_memory_and_racing_allocation_preserve_host_data(self):
        parts = PackedSongs(rows(3)), PackedSongs(rows(2, 'validation'))
        self.assertEqual(place_splits(parts, CPU, 2), 'cpu')
        before = [list(p.fields) for p in parts]
        # No GPU access. Force both memory decisions and a failed transfer.
        with patch('torch.cuda.mem_get_info', return_value=(0, 0)):
            self.assertEqual(place_splits(parts, torch.device('cuda'), 2), 'stream')
        with (patch('torch.cuda.mem_get_info', return_value=(1 << 35, 1 << 35)),
              patch.object(torch.Tensor, 'to', side_effect=torch.cuda.OutOfMemoryError)):
            self.assertEqual(place_splits(parts, torch.device('cuda'), 2), 'stream')
        for part, original in zip(parts, before):
            for field, value in zip(part.fields, original):
                self.assertIs(field, value)

    def test_tiny_cpu_epoch_and_base_catalog_identity(self):
        data = rows(6) + rows(2, 'validation') + rows(1, 'test')
        data[-1]['x'].fill_(1024)
        data[-2]['x'] += 2
        cache = dict(schema='maigo-song-features-v1', rows=data, base_sha256='frozen',
                     catalog_sha256='new', index_sha256='index')
        previous = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous)
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            features = root/'features.pt'
            heads = []
            for engine in ('classic', 'fast'):
                if engine == 'fast':
                    cache['base_catalog_sha256'] = 'base'
                torch.save(cache, features)
                args = SimpleNamespace(out=root/engine, device='cpu', seed=17, engine=engine,
                                       features=features, batch_size=4, epochs=1, patience=1, lr=.0005)
                train(args)
                head = torch.load(args.out/'best.pt', map_location='cpu', weights_only=True)
                self.assertEqual(head['base_catalog_sha256'], cache.get('base_catalog_sha256', 'new'))
                self.assertEqual(head['updates'], 2)
                self.assertEqual(json.loads((args.out/'config.json').read_text())['engine'], engine)
                torch.testing.assert_close(head['model']['mean'], stats(data[:6],'x')[0])
                heads.append(head)
            self.assertEqual(heads[0]['validation'], heads[1]['validation'])
            for key in heads[0]['model']:
                torch.testing.assert_close(heads[0]['model'][key], heads[1]['model'][key])


if __name__ == '__main__':
    unittest.main()
