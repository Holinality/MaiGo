"""No model, network or GPU. Test only GUI metadata and offline inventories."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import music_model_access as access
from model_registry import register_candidate


class ModelAccessTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        # Windows runners may give TEMP an 8.3 alias. Mirror the desktop's
        # resolved ROOT so requests use the actual registered absolute path.
        self.root = Path(tmp.name).resolve(strict=True)
        self.base = self.root / 'output-mct-v4'
        for context in (patch.object(access.dashboard, 'ROOT', self.root),
                        patch.object(access.dashboard, 'BASE', self.base),
                        patch.object(access, 'external_engine_item', return_value=None),
                        patch.object(access.mert_audio, 'MODEL_CACHE', self.root / 'mert')):
            context.start()
            self.addCleanup(context.stop)
        self.weight = self.base / 'job' / 'checkpoint-u4959.pt'
        self.record(self.weight)

    def record(self, path, **changes):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'metadata only')
        m = access.mert_audio
        item = dict(schema=access.dashboard.TRANSFORMER_SCHEMA, complete=True, managed=True,
                    updates=4959, next_epoch=4, next_batch=0,
                    file=path.name, size=path.stat().st_size, mert_model=m.MODEL_ID,
                    mert_audio_schema=m.SCHEMA, mert_revision=m.MODEL_REVISION,
                    mert_features=m.HIDDEN_SIZE, mert_rate=m.FEATURE_RATE,
                    mert_bar_alignment=m.MERT_BAR_ALIGNMENT)
        item.update(changes)
        path.with_suffix('.json').write_text(json.dumps(item), encoding='utf-8')

    def select(self, path=None, **changes):
        params = dict(chart_type='dx', difficulty=5, mode='fit', level=13.5)
        params.update(changes)
        return access.validated_checkpoint(self.weight if path is None else path, **params)

    def test_gui_record_needs_no_mert_snapshot_to_read_feature_cache(self):
        self.assertFalse(access.offline_mert_ready())
        self.assertEqual(self.select()['path'], str(self.weight.resolve()))
        self.assertEqual(self.select(mode='audio')['updates'], 4959)
        self.assertEqual(self.select(difficulty=5., level='13.5')['updates'], 4959)

    def test_reject_unregistered_files_or_nonweights_even_with_matching_metadata(self):
        outside = self.root / 'elsewhere' / self.weight.name
        script = self.weight.with_name('checkpoint-task.py')
        for path in (outside, script):
            self.record(path)
            with self.assertRaises(ValueError):
                self.select(path)

    def test_registry_name_requires_a_real_content_bound_identity(self):
        external = self.root / 'models' / 'Anon' / self.weight.name
        self.record(external)
        self.record(self.weight, model_name='Anon')
        with self.assertRaises(ValueError):
            self.select('Anon')
        register_candidate(self.root, 'Anon', external)
        self.assertEqual(self.select('Anon')['path'], str(external.resolve()))
        self.assertEqual(self.select('anon@default')['path'], str(external.resolve()))
        self.assertEqual(self.select(external)['path'], str(external.resolve()))
        external.write_bytes(b'X' * external.stat().st_size)
        with self.assertRaises(ValueError):
            self.select('Anon')
        with self.assertRaises(ValueError):
            self.select(external)

    def test_preserve_bound_local_mert_identity_for_directory_validation(self):
        self.record(self.weight, mert_local_model_sha256='a' * 64)
        self.assertEqual(self.select()['mert_local_model_sha256'], 'a' * 64)

    def test_reject_incomplete_legacy_or_invalid_encoder_record(self):
        for changes in (dict(complete=False), dict(size=0), dict(mert_revision='unknown'),
                        dict(schema=access.dashboard.PREVIOUS_TRANSFORMER_SCHEMA),
                        dict(learning_profile='plan-sustain-v1', enhanced_updates=0),
                        dict(mert_local_model_sha256='invalid')):
            self.record(self.weight, **changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.select()

    def test_capability_and_bound_planner_are_both_checked(self):
        permit = dict(capabilities=['dx:fit:d5'])
        with patch('generation_permits.load_checkpoint_permit', return_value=permit), \
             patch.object(access.dashboard, 'artifacts', return_value=('bank', {'checkpoint': 'planner.pt'})), \
             patch.object(access, 'supports', return_value=True) as allowed:
            for params in (dict(mode='audio'), dict(chart_type='standard'), dict(difficulty=6)):
                with self.assertRaises(ValueError):
                    self.select(**params)
            self.select()
            allowed.assert_called_once_with(str(self.weight.resolve()), 'planner.pt', 'fit', 'dx', 5)
            allowed.return_value = False
            with self.assertRaises(ValueError):
                self.select()

    def test_invalid_options_fail_before_discovery(self):
        with patch.object(access, '_choices', side_effect=AssertionError('unexpected scan')):
            for params in (dict(difficulty=8),dict(difficulty=True),dict(mode='other'),
                           dict(chart_type='unknown'),dict(level=float('nan')),dict(level=16)):
                with self.assertRaises(ValueError):
                    self.select(**params)

    def test_offline_snapshot_must_match_revision_code_and_weight_size(self):
        m = access.mert_audio
        folder = m.MODEL_CACHE / ('models--' + m.MODEL_ID.replace('/', '--')) / 'snapshots' / m.MODEL_REVISION
        folder.mkdir(parents=True)
        files = {name: hashlib.sha256(b'fixture').hexdigest() for name in access._SNAPSHOT_HASHES}
        with patch.object(access, '_SNAPSHOT_HASHES', files), patch.object(access, '_WEIGHT_BYTES', 7):
            for name in files:
                (folder / name).write_bytes(b'fixture')
            self.assertFalse(access.offline_mert_ready())
            (folder / 'pytorch_model.bin').write_bytes(b'partial-data')
            self.assertFalse(access.offline_mert_ready())
            (folder / 'pytorch_model.bin').write_bytes(b'fixture')
            self.assertTrue(access.offline_mert_ready())
            (folder / 'modeling_MERT.py').write_bytes(b'changed')
            self.assertFalse(access.offline_mert_ready())


if __name__ == '__main__':
    unittest.main()
