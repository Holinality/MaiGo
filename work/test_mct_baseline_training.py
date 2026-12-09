from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import mct_v4_train as training


def _make_bank(db):
    db.executescript(
        'CREATE TABLE phrases(id INTEGER PRIMARY KEY, song TEXT, split TEXT, beats REAL, x BLOB, y BLOB, level REAL);'
        'CREATE TABLE risk_probes(policy TEXT, phrase_id INTEGER, split TEXT, kind TEXT, features BLOB, label REAL);'
    )
    rng = np.random.default_rng(42)
    for key, (song, split) in enumerate((
        ('A', 'train'), ('A', 'train'), ('B', 'train'), ('C', 'validation'), ('D', 'validation'),
    ), start=1):
        x = rng.normal(size=246).astype(np.float32).tobytes()
        y = rng.normal(size=16).astype(np.float32).tobytes()
        db.execute('INSERT INTO phrases VALUES(?,?,?,?,?,?,?)', (key, song, split, 8, x, y, 13))
        for kind, label in (('official', 0.), ('conflict', 1.)):
            risk = rng.normal(size=28).astype(np.float32).tobytes()
            db.execute('INSERT INTO risk_probes VALUES(?,?,?,?,?,?)',
                       (training.POLICY, key, split, kind, risk, label))
    db.commit()


class BaselineTrainingTests(unittest.TestCase):
    def test_phrase_split_rejects_same_song_even_on_other_phrase_lengths(self):
        with closing(sqlite3.connect(':memory:')) as db:
            _make_bank(db)
            _, validation = training._load_phrase_splits(db)
            self.assertEqual(validation[-1], ['C', 'D'])
            db.execute("INSERT INTO phrases(id,song,split,beats) VALUES(6,'A','test',16)")
            with self.assertRaisesRegex(ValueError, '同一歌曲跨'):
                training._load_phrase_splits(db)

    def test_risk_split_checks_source_split_and_nonbinary_labels(self):
        with closing(sqlite3.connect(':memory:')) as db:
            _make_bank(db)
            train, validation = training._load_risk_splits(db)
            self.assertEqual((len(train[0]), len(validation[0])), (6, 4))
            db.execute("UPDATE risk_probes SET label=.5 WHERE phrase_id=1")
            with self.assertRaisesRegex(ValueError, '标签无效'):
                training._load_risk_splits(db)
            db.execute("UPDATE risk_probes SET split='validation' WHERE phrase_id=1")
            with self.assertRaisesRegex(ValueError, '分组不一致'):
                training._load_risk_splits(db)

    def test_fixed_audio_donors_are_cross_song_even_for_an_imbalanced_split(self):
        for group in (np.array([0, 1, 0, 2, 1]), np.array([0, 1, 0, 0, 0])):
            with self.subTest(group=group):
                sizes = np.bincount(group)
                donors = training._cross_song_audio_indices(group, sizes)
                self.assertTrue(np.all(group[donors] != group))
                np.testing.assert_array_equal(donors, training._cross_song_audio_indices(group, sizes))
                if sizes.max() * 2 <= len(group):
                    np.testing.assert_array_equal(np.sort(donors), np.arange(len(group)))
        self.assertIsNone(training._cross_song_audio_indices(np.zeros(3, dtype=int), [3]))

    def test_selection_error_gives_equal_weight_to_each_song(self):
        group = np.array([0, 0, 0, 0, 1])
        sizes = np.bincount(group)
        majority_fit = np.array([0., 0., 0., 0., 1.])
        consistent_fit = np.full(5, .3)
        self.assertLess(majority_fit.mean(), consistent_fit.mean())
        self.assertGreater(training._song_mean(majority_fit, group, sizes),
                           training._song_mean(consistent_fit, group, sizes))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_best_planner_retains_epoch_and_weights_only_compatibility(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_float32_matmul_precision, torch.get_float32_matmul_precision())
        with tempfile.TemporaryDirectory() as raw:
            folder = Path(raw)
            with closing(sqlite3.connect(folder / 'phrases.sqlite')) as db:
                _make_bank(db)
            (folder / 'manifest.json').write_text(json.dumps(dict(
                schema=training.SCHEMA, bank_schema=2, complete=True,
            )), encoding='utf-8')
            with patch.object(training, 'prepare_risks'), \
                 patch.object(training, 'validation_gate', return_value={'accepted': True}):
                result = training.train(folder, folder, epochs=2, batch_size=2)
            ready = json.loads((folder / 'ready.json').read_text(encoding='utf-8'))
            evaluation = json.loads((folder / 'evaluation.json').read_text(encoding='utf-8'))
            checkpoint = torch.load(folder / 'planner.pt', map_location='cpu', weights_only=True)
            best = min(evaluation['history'], key=lambda row: row['validation_song_mae'])
            self.assertEqual(checkpoint['evaluation'], best)
            self.assertEqual(result['best_epoch'], best['epoch'])
            self.assertEqual(ready['validated_epoch'], best['epoch'])
            self.assertEqual(ready['selection_metric'], 'validation_song_mae')
            self.assertEqual(evaluation['audio_evidence'], best['audio_evidence'])


if __name__ == '__main__':
    unittest.main()
