"""CPU-only contract tests with tiny local fixtures and no model downloads."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import build_song_cache as builder
from song_plan_data import songs


class BuildSongCacheTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / 'source'
        self.cache = self.root / 'cache-syntax-v3' / 'first'
        self.catalog = self.root / 'output-mct-v4/catalog-local'
        self.catalog.mkdir(parents=True)
        (self.catalog/'snapshot.json').write_text('{"charts":[],"retrieved_at":null}', encoding='utf-8')
        self.audio = np.ones((345, 80), np.float32)
        self.mert = np.ones((300, 1024), np.float16)
        self.chart('example', 'Demo[DX]')
        self.sha = builder._sha(self.source/'example/track.wav')
        self.sections = [dict(start_seconds=0., end_seconds=4., label='verse')]
        folder = self.root / 'output-mct-v4/structure-cache'
        folder.mkdir()
        self.structure = folder / (self.sha + '.structure.json')
        self.structure.write_text(json.dumps(dict(analyzer=builder.structure.ANALYZER,
            model=builder.structure.MODEL, audio_sha256=self.sha, segments=self.sections)), encoding='utf-8')
        for item in (patch.object(builder, 'ROOT', self.root),
                     patch.object(builder.mert, 'MERTExtractor', side_effect=AssertionError('inference')),
                     patch.object(builder.structure, 'analyze', side_effect=AssertionError('structure'))):
            item.start()
            self.addCleanup(item.stop)

    def chart(self, folder, title):
        path = self.source / folder
        path.mkdir(parents=True)
        (path/'track.wav').write_bytes(b'fixture audio')
        text = f'&title={title}\n&lv_2=5\n&inote_2=(120){{4}}1,2,3,4,5,6,7,8,E\n'
        (path/'maidata.txt').write_text(text, encoding='utf-8')

    def build(self):
        with patch('dataset_v2.extract_audio', return_value=self.audio) as native, \
             patch.object(builder.mert, '_load_cached_features', return_value=(self.mert, None)) as mert:
            meta = builder.build(self.source, self.cache, device='cpu')
        self.assertEqual(native.call_count, 1)
        self.assertEqual(mert.call_count, 1)
        return meta

    def test_dx_only_weak_labels_manual_override_and_audio_deduplication(self):
        self.chart('standard', 'Demo[SD]')
        self.chart('untagged', 'Demo')
        self.chart('[SD] conflict', 'Demo[DX]')
        self.chart('another', 'Demo2[DX]')
        (self.source/'another/mct_sections.json').write_text(
            '[{"start":0,"end":4,"label":"chorus"}]', encoding='utf-8')
        meta = self.build()
        self.assertTrue(meta['complete'])
        self.assertEqual((meta['songs'], meta['plans']), (1, 2))
        self.assertEqual(meta['cache_kind'], 'maigo-song-cache-v1')
        self.assertEqual(builder.mert.validate_schema(meta), builder.MERT)
        audit = self.cache/'source-audit.json'
        self.assertEqual(meta['catalog_sha256'], builder._sha(audit))
        self.assertEqual(meta['index_sha256'], builder._sha(self.cache/'index.jsonl'))
        examples = list(songs(self.cache, audit))
        self.assertEqual({r['audio_sha256'] for r in examples}, {self.sha})
        self.assertEqual({r['level'] for r in examples}, {5.})
        expected = {0: 'validation', 1: 'test'}.get(int(self.sha[:8], 16) % 10, 'train')
        self.assertEqual({r['split'] for r in examples}, {expected})
        self.assertEqual({r['section_roles'][0] for r in examples},
                         {builder.structure.ROLE_INDEX[k] for k in ('verse', 'chorus')})
        self.assertTrue(all(r['mert_bar_audio'].shape == (2, 1024) for r in examples))
        self.assertFalse(list(self.cache.glob('*.mert.npy')))
        self.assertEqual(len(list(self.cache.glob('*.plan.npz'))), 2)

    def test_existing_event_cache_uses_prior_split_and_features(self):
        meta = self.build()
        index = self.cache/'index.jsonl'
        row = json.loads(index.read_bytes())
        row['split'] = 'test' if row['split'] != 'test' else 'validation'
        index.write_text((json.dumps(row) + '\n') * 2, encoding='utf-8')
        for key in ('cache_kind', 'index_sha256', 'catalog_sha256'):
            del meta[key]
        (self.cache/'schema.json').write_text(json.dumps(meta), encoding='utf-8')
        np.save(self.cache/(self.sha+'.mert.npy'), self.mert * 3)
        new = self.root/'second'
        with patch('dataset_v2.extract_audio', side_effect=AssertionError('native')), \
             patch.object(builder.mert, '_load_cached_features', side_effect=AssertionError('MERT')):
            builder.build(self.source, new, prior_cache=self.cache, device='cpu')
        example, = songs(new, new/'source-audit.json')
        self.assertEqual(example['split'], row['split'])
        np.testing.assert_array_equal(example['mert_bar_audio'], self.mert[:2] * 3)
        with self.assertRaises(FileExistsError):
            builder.build(self.source, new, device='cpu')
        row2 = dict(row, split='train')
        with index.open('a') as stream:
            stream.write(json.dumps(row2) + '\n')
        with self.assertRaisesRegex(ValueError, '跨分组'):
            builder.build(self.source, self.root/'bad', prior_cache=self.cache, device='cpu')

    def test_mismatched_encoder_or_source_is_never_published(self):
        meta = self.build()
        meta['mert_revision'] = 'wrong'
        (self.cache/'schema.json').write_text(json.dumps(meta), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'MERT'):
            builder.build(self.source, self.root/'second', prior_cache=self.cache, device='cpu')
        self.structure.write_text('{}', encoding='utf-8')
        self.cache = self.root/'incomplete'
        with self.assertRaisesRegex(ValueError, '结构缓存'):
            self.build()
        self.assertFalse(json.loads((self.cache/'schema.json').read_bytes())['complete'])


if __name__ == '__main__':
    unittest.main()
