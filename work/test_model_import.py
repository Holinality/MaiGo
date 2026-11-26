import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import model_import
from mct_v4_dashboard import TRANSFORMER_SCHEMA
from mert_audio import MERT_BAR_ALIGNMENT, MODEL_ID, MODEL_REVISION, SCHEMA


def write_checkpoint(folder, stem, updates, saved_at):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'{stem}.pt'
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('weights/data.pkl', b'fixture')
    sidecar = folder / f'{stem}.json'
    sidecar.write_text(json.dumps({
        'schema': TRANSFORMER_SCHEMA,
        'mert_audio_schema': SCHEMA,
        'mert_model': MODEL_ID,
        'mert_revision': MODEL_REVISION,
        'mert_features': 1024,
        'mert_rate': 75,
        'mert_bar_alignment': MERT_BAR_ALIGNMENT,
        'file': path.name,
        'size': path.stat().st_size,
        'complete': True,
        'updates': updates,
        'next_epoch': 1,
        'next_batch': updates,
        'saved_at': saved_at,
    }), encoding='utf-8')
    return path


class ModelImportTests(unittest.TestCase):
    def test_only_newest_complete_external_checkpoint_is_registered(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            external = root / 'training'
            old = write_checkpoint(external / 'old', 'checkpoint-old', 5, 10)
            new = write_checkpoint(external / 'new', 'checkpoint-new', 6, 20)
            config = root / 'roots.json'
            config.write_text(json.dumps({
                'roots': [str(external)],
                'latest_only': True,
                'refresh_seconds': 1,
            }), encoding='utf-8')
            model_import._CACHE.clear()
            with patch.object(model_import, 'CONFIG', config):
                item = model_import.newest_external_checkpoint((TRANSFORMER_SCHEMA,))
                self.assertEqual(Path(item['path']), new.resolve())
                newer = write_checkpoint(external / 'newer', 'checkpoint-newer', 7, 30)
                model_import._CACHE.clear()
                refreshed = model_import.external_engine_item((TRANSFORMER_SCHEMA,))
            self.assertEqual(Path(refreshed['path']), newer.resolve())
            self.assertTrue(refreshed['imported'])
            self.assertIn('自动导入', refreshed['label'])
            self.assertNotEqual(Path(refreshed['path']), old)

    def test_incomplete_or_size_mismatched_checkpoint_is_ignored(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            external = root / 'training'
            path = write_checkpoint(external / 'bad', 'checkpoint-bad', 5, 10)
            sidecar = path.with_suffix('.json')
            data = json.loads(sidecar.read_text(encoding='utf-8'))
            data['size'] += 1
            sidecar.write_text(json.dumps(data), encoding='utf-8')
            config = root / 'roots.json'
            config.write_text(json.dumps({'roots': [str(external)]}), encoding='utf-8')
            model_import._CACHE.clear()
            with patch.object(model_import, 'CONFIG', config):
                self.assertIsNone(model_import.newest_external_checkpoint((TRANSFORMER_SCHEMA,)))


if __name__ == '__main__':
    unittest.main()
