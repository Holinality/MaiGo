from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import mert_audio


class MERTAudioTests(unittest.TestCase):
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
