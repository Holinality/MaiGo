from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import sys
import tempfile
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import mert_audio


class MERTAudioTests(unittest.TestCase):
    def test_complete_pinned_snapshot_prevents_optional_network_lookups(self):
        with tempfile.TemporaryDirectory() as raw:
            cache = Path(raw)
            snapshot = cache / 'models--m-a-p--MERT-v1-330M' / 'snapshots' / mert_audio.MODEL_REVISION
            snapshot.mkdir(parents=True)
            for name in ('config.json', 'preprocessor_config.json', 'configuration_MERT.py', 'modeling_MERT.py'):
                (snapshot / name).touch()
            extractor = mert_audio.MERTExtractor(device='cpu')
            with patch.object(mert_audio, 'MODEL_CACHE', cache), patch(
                    'transformers.Wav2Vec2FeatureExtractor.from_pretrained',
                    side_effect=RuntimeError('processor reached')) as load:
                for complete in (False, True):
                    if complete:
                        (snapshot / 'pytorch_model.bin').touch()
                    with self.assertRaisesRegex(RuntimeError, 'processor reached'):
                        extractor._encoder()
                    self.assertEqual(load.call_args.kwargs.get('local_files_only', False), complete)

    def test_feature_geometry_and_window_alignment(self):
        local = np.arange(8 * mert_audio.HIDDEN_SIZE, dtype=np.float16).reshape(
            8, mert_audio.HIDDEN_SIZE)
        global_features = mert_audio.pool_global(local, bins=4)
        self.assertEqual(global_features.shape, (4, mert_audio.HIDDEN_SIZE))
        window, song = mert_audio.window(local, global_features, 1 / 75, 3 / 75,
                                         before_seconds=0, after_seconds=0)
        self.assertEqual(window.shape, (2, mert_audio.HIDDEN_SIZE))
        self.assertTrue(np.array_equal(song, global_features))

    def test_chart_bars_pool_the_matching_mert_frames(self):
        local = np.zeros((8, mert_audio.HIDDEN_SIZE), np.float16)
        local[:, 0] = np.arange(8)
        bars = mert_audio.pool_bars(local, [[0, .05], [.05, .1]])
        self.assertEqual(bars.shape, (2, mert_audio.HIDDEN_SIZE))
        self.assertLess(float(bars[0, 0]), float(bars[1, 0]))
        self.assertTrue(np.isfinite(bars).all())

    def test_file_extraction_is_cached_by_content(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            audio = root / 'track.wav'
            audio.write_bytes(b'fixture waveform')
            cache = root / 'features'
            local = np.ones((4, mert_audio.HIDDEN_SIZE), np.float16)
            global_features = np.ones((32, mert_audio.HIDDEN_SIZE), np.float16)
            extractor = mert_audio.MERTExtractor(device='cpu')
            with patch.object(mert_audio, 'FEATURE_CACHE', cache), \
                 patch.dict(sys.modules, {'librosa': SimpleNamespace(
                     load=lambda *args, **kwargs: (np.zeros(16, np.float32), 24000))}), \
                 patch.object(extractor, 'extract_signal',
                              return_value=(local, global_features)) as extract:
                first = extractor.extract_file(audio)
                second = extractor.extract_file(audio)
            self.assertEqual(extract.call_count, 1)
            np.testing.assert_array_equal(first[0], second[0])
            np.testing.assert_array_equal(first[1], second[1])
            digest = hashlib.sha256(audio.read_bytes()).hexdigest()
            key = hashlib.sha256('\0'.join((
                mert_audio.SCHEMA, mert_audio.MODEL_ID, mert_audio.MODEL_REVISION, digest,
            )).encode('utf-8')).hexdigest()
            self.assertTrue((cache / (key + '.npz')).is_file())

    def test_local_model_content_changes_feature_identity(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            audio = root / 'track.wav'
            audio.write_bytes(b'fixture waveform')
            model = root / 'model'
            model.mkdir()
            (model / 'config.json').write_text('{}', encoding='utf-8')
            weights = model / 'pytorch_model.bin'
            weights.write_bytes(b'version one')
            cache = root / 'features'
            with patch.object(mert_audio, 'FEATURE_CACHE', cache), \
                 patch.dict(sys.modules, {'librosa': SimpleNamespace(
                     load=lambda *args, **kwargs: (np.zeros(16, np.float32), 24000))}):
                for number in (1, 2, 3):
                    if number == 3:
                        weights.write_bytes(b'version two')
                    extractor = mert_audio.MERTExtractor(
                        device='cpu', model_path=model if number != 1 else None)
                    expected = np.full((4, mert_audio.HIDDEN_SIZE), number, np.float16)
                    with patch.object(extractor, 'extract_signal', return_value=(
                        expected, mert_audio.pool_global(expected),
                    )) as extract:
                        local, _ = extractor.extract_file(audio)
                        self.assertEqual(extract.call_count, 1)
                        np.testing.assert_array_equal(local, expected)
            self.assertEqual(len(list(cache.glob('*.npz'))), 3)

    def test_concurrent_feature_publications_use_private_temp_files(self):
        with tempfile.TemporaryDirectory() as raw:
            cache = Path(raw) / 'features.npz'
            local = np.ones((4, mert_audio.HIDDEN_SIZE), np.float16)
            global_features = mert_audio.pool_global(local)
            concurrent = Barrier(2)
            original = np.savez
            stream_paths = []

            def save(stream, **arrays):
                stream_paths.append(stream.name)
                self.assertFalse(cache.exists())
                concurrent.wait(timeout=5)
                original(stream, **arrays)

            with patch.object(np, 'savez', side_effect=save), ThreadPoolExecutor(2) as pool:
                jobs = [pool.submit(mert_audio._publish_features, cache, local, global_features)
                        for _ in range(2)]
                for job in jobs:
                    np.testing.assert_array_equal(job.result()[0], local)
            self.assertEqual(len(set(stream_paths)), 2)
            np.testing.assert_array_equal(mert_audio._load_cached_features(cache)[0], local)
            self.assertEqual(list(cache.parent.iterdir()), [cache])

    def test_feature_cache_read_retries_transient_permission_error(self):
        with tempfile.TemporaryDirectory() as raw:
            cache = Path(raw) / 'features.npz'
            local = np.ones((4, mert_audio.HIDDEN_SIZE), np.float16)
            np.savez(cache, local=local, global_features=mert_audio.pool_global(local))
            with patch.object(Path, 'open', side_effect=(PermissionError('replacing'), cache.open('rb'))) as open_cache:
                read_local, _ = mert_audio._load_cached_features(cache)
            self.assertEqual(open_cache.call_count, 2)
            np.testing.assert_array_equal(read_local, local)

    def test_corrupt_feature_cache_is_rewritten(self):
        with tempfile.TemporaryDirectory() as raw:
            cache = Path(raw) / 'features.npz'
            cache.write_bytes(b'PK\x03\x04partial old feature')
            local = np.ones((4, mert_audio.HIDDEN_SIZE), np.float16)
            global_features = mert_audio.pool_global(local)
            self.assertIsNone(mert_audio._load_cached_features(cache))
            mert_audio._publish_features(cache, local, global_features)
            np.testing.assert_array_equal(mert_audio._load_cached_features(cache)[0], local)

    def test_local_model_fingerprint_is_validated_when_present(self):
        complete = dict(mert_audio_schema=mert_audio.SCHEMA, mert_model=mert_audio.MODEL_ID,
                        mert_revision=mert_audio.MODEL_REVISION, mert_features=mert_audio.HIDDEN_SIZE,
                        mert_rate=75, mert_bar_alignment=mert_audio.MERT_BAR_ALIGNMENT)
        complete['mert_local_model_sha256'] = 'a' * 64
        self.assertEqual(mert_audio.validate_schema(complete)['mert_local_model_sha256'], 'a' * 64)
        complete['mert_local_model_sha256'] = 'invalid'
        with self.assertRaisesRegex(ValueError, 'mert_local_model_sha256'):
            mert_audio.validate_schema(complete)

    def test_checkpoint_extraction_requires_matching_local_model_content(self):
        official = dict(mert_audio_schema=mert_audio.SCHEMA, mert_model=mert_audio.MODEL_ID,
                        mert_revision=mert_audio.MODEL_REVISION, mert_features=mert_audio.HIDDEN_SIZE,
                        mert_rate=75, mert_bar_alignment=mert_audio.MERT_BAR_ALIGNMENT)
        with tempfile.TemporaryDirectory() as raw:
            original = Path(raw) / 'original'
            original.mkdir()
            (original / 'pytorch_model.bin').write_bytes(b'custom weights fixture')
            local = dict(official, mert_local_model_sha256=mert_audio._local_model_sha256(original))
            moved = original.rename(Path(raw) / 'moved')
            audio = Path(raw) / 'track.wav'
            features = object()
            with (patch.object(mert_audio.MERTExtractor, 'extract_file', autospec=True,
                               return_value=features) as extract,
                  patch.object(mert_audio.MERTExtractor, 'close', autospec=True) as close):
                with self.assertRaisesRegex(ValueError, '--mert-model'):
                    mert_audio.extract_checkpoint_features(audio, 'cpu', local)
                with self.assertRaisesRegex(ValueError, '官方'):
                    mert_audio.extract_checkpoint_features(audio, 'cpu', official, moved)
                self.assertIs(mert_audio.extract_checkpoint_features(audio, 'cpu', official), features)
                self.assertIsNone(extract.call_args.args[0].model_path)
                self.assertIs(mert_audio.extract_checkpoint_features(audio, 'cpu', local, moved), features)
                self.assertEqual(extract.call_args.args[0].model_path, moved.resolve())
                (moved / 'pytorch_model.bin').write_bytes(b'different weights fixture')
                with self.assertRaisesRegex(ValueError, '摘要与检查点不一致'):
                    mert_audio.extract_checkpoint_features(audio, 'cpu', local, moved)
                self.assertEqual(extract.call_count, 2)
                self.assertEqual(close.call_count, 2)

    def test_schema_validation_rejects_partial_contracts(self):
        complete = {
            'mert_audio_schema': mert_audio.SCHEMA,
            'mert_model': mert_audio.MODEL_ID,
            'mert_revision': mert_audio.MODEL_REVISION,
            'mert_features': mert_audio.HIDDEN_SIZE,
            'mert_rate': 75,
            'mert_bar_alignment': mert_audio.MERT_BAR_ALIGNMENT,
        }
        self.assertEqual(mert_audio.validate_schema(complete)['mert_rate'], 75)
        for field in complete:
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, field):
                    mert_audio.validate_schema(
                        {key: value for key, value in complete.items() if key != field}
                    )


if __name__ == '__main__':
    unittest.main()
