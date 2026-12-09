from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from mert_audio import SCHEMA, HIDDEN_SIZE
from train_syntax_v3 import build_cache


class FakeMERT:
    def __init__(self, device, model_path):
        self.local_model_sha256 = ('e' * 64) if model_path else None

    def extract_file(self, path):
        return (np.ones((12, HIDDEN_SIZE), np.float16),
                np.ones((32, HIDDEN_SIZE), np.float16))

    def close(self):
        pass


class MERTCacheTests(unittest.TestCase):
    def test_cache_persists_both_native_and_mert_identities(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            song = root / 'song'
            song.mkdir()
            (song / 'track.mp3').write_bytes(b'audio fixture')
            (song / 'maidata.txt').write_text(
                '&title=fixture\n&first=0\n&lv_5=12\n&inote_5=(120){4}1,2,3,4,E\n',
                encoding='utf-8')
            cache = root / 'cache'
            with patch('train_syntax_v3.extract_audio',
                       return_value=np.ones((2000, 80), np.float32)), \
                 patch('structure_analyzer_v041.analyze',
                       return_value={'analyzer': 'fixture-structure', 'segments': [
                           {'start_seconds': 0., 'end_seconds': 20., 'label': 'verse'}]}), \
                 patch('mert_audio.MERTExtractor', FakeMERT):
                result = build_cache(song, cache, semantic_structure=True,
                                     multiscale_audio=True, mert_audio=True, mert_device='cpu')
            schema = json.loads((cache / 'schema.json').read_text(encoding='utf-8'))
            record = json.loads((cache / 'index.jsonl').read_text(encoding='utf-8').splitlines()[0])
            self.assertEqual(schema['mert_audio_schema'], SCHEMA)
            self.assertEqual(schema['mert_rate'], 75)
            self.assertEqual(result['mert_audio_schema'], SCHEMA)
            self.assertTrue(record['mert_file'].endswith('.mert.npy'))
            self.assertTrue((cache / record['mert_global_file']).is_file())
            with np.load(cache / record['plan_file'], allow_pickle=False) as plan:
                self.assertIn('mert_bar_audio', plan.files)
                self.assertIn('bar_times', plan.files)
                self.assertEqual(plan['mert_bar_audio'].shape[1], HIDDEN_SIZE)
            self.assertNotIn('mert_local_model_sha256', schema)

            with patch('train_syntax_v3.extract_audio',
                       return_value=np.ones((2000, 80), np.float32)), \
                 patch('mert_audio.MERTExtractor', FakeMERT):
                local = build_cache(song, root / 'local-cache', semantic_structure=False,
                                    multiscale_audio=True, mert_audio=True, mert_device='cpu',
                                    mert_model=root / 'local-model')
            self.assertEqual(local['mert_local_model_sha256'], 'e' * 64)


if __name__ == '__main__':
    unittest.main()
