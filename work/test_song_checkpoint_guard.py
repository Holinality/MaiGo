"""Inference-only song plans must never become event-training cursors."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import mct_v4_dashboard as dashboard
import mert_audio
from model_registry import is_generation_only
import v3_worker


class SongCheckpointTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        base = self.root / 'jobs'
        self.old = base / 'paused' / 'checkpoint-old.pt'
        self.song = self.root / 'models' / 'song' / 'checkpoint-song.pt'
        self.record(self.old)
        self.record(self.song, generation_only=True, song_planner_schema='test-song-head')
        registered = [dict(path=str(self.song.resolve()), model_name='SongHead', state='candidate',
                           revision='test', is_default=False)]
        for mock in (patch.multiple(dashboard, ROOT=self.root, BASE=base,
                                    RECORD=base/'active.json', SETTINGS=base/'config.json'),
                     patch.object(dashboard, 'process', return_value=None),
                     patch('model_registry.named_models', return_value=registered)):
            mock.start()
            self.addCleanup(mock.stop)

    @staticmethod
    def record(path, **flags):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'fixture')
        data = dict(schema=dashboard.TRANSFORMER_SCHEMA, complete=True, size=path.stat().st_size,
                    file=path.name, updates=42, next_epoch=13, next_batch=0,
                    mert_model=mert_audio.MODEL_ID, mert_revision=mert_audio.MODEL_REVISION,
                    mert_audio_schema=mert_audio.SCHEMA, mert_features=mert_audio.HIDDEN_SIZE,
                    mert_rate=mert_audio.FEATURE_RATE, mert_bar_alignment=mert_audio.MERT_BAR_ALIGNMENT,
                    **flags)
        path.with_suffix('.json').write_text(json.dumps(data), encoding='utf-8')

    def test_status_keeps_registered_candidate_only_in_generation_picker(self):
        with (patch.object(dashboard, 'artifacts', return_value=('', {})),
              patch.object(dashboard, 'semantic_cache_state', return_value={}),
              patch('model_import.external_engine_item', return_value=None),
              patch('v3_dashboard.status', return_value={'config': {}}),
              patch('mert_audio.available', return_value=False),
              patch('v4_overview.overview', return_value={}),
              patch('mct_v4_view.view', return_value={})):
            status = dashboard.status()
        self.assertEqual([x['path'] for x in status['transformer_checkpoints']], [str(self.old.resolve())])
        choices = {x['path']: x for x in status['generation_checkpoints']}
        self.assertEqual(set(choices), {str(self.old.resolve()), str(self.song.resolve())})
        song = choices[str(self.song.resolve())]
        self.assertIn('全曲规划', song['label'])
        self.assertIn('仅生成', song['label'])
        self.assertFalse(song['is_default'])
        self.assertFalse(song['generation_permit'])
        self.assertFalse(dashboard.transformer_checkpoints(certified_only=True))

    def test_new_head_does_not_expand_permit_or_skip_training_validation(self):
        permit = {'capabilities': ['dx:audio:d5']}
        with patch('generation_permits.load_checkpoint_permit', return_value=permit):
            selected = next(i for i in dashboard.transformer_checkpoints(generation_only=True)
                            if i['path'] == str(self.song.resolve()))
        self.assertEqual(selected['capabilities'], ['dx:audio:d5'])
        self.assertFalse(dashboard.generation_ready(dict(selected, mert_revision='not-supported')))

    def test_explicit_resume_and_finetune_reject_inference_only_selection(self):
        with patch.object(dashboard.subprocess, 'Popen') as launch:
            for action in ('transformer-resume', 'transformer-finetune'):
                with self.subTest(action=action), self.assertRaisesRegex(ValueError, '仅用于生成'):
                    dashboard.action(action, dict(checkpoint=str(self.song)))
            launch.assert_not_called()
        candidates = dashboard.transformer_checkpoints()
        self.assertEqual(dashboard.select_finetune_checkpoint(candidates)['path'], str(self.old.resolve()))
        self.assertIsNone(dashboard.select_finetune_checkpoint([x for x in candidates if is_generation_only(x)]))

    def test_real_checkpoint_is_checked_independently_of_the_sidecar(self):
        for flags in (dict(generation_only=True), dict(song_planner_schema='v1'),
                      dict(song_planner={}), dict(generation_only=False, song_planner={'head': {}})):
            with self.subTest(flags=flags), patch('torch.load', return_value=flags):
                with self.assertRaisesRegex(ValueError, '仅用于生成'):
                    v3_worker._training_checkpoint(self.old)
        cursor = dict(model={}, optimizer={}, next_epoch=13, next_batch=17)
        with patch('torch.load', return_value=cursor):
            self.assertIs(v3_worker._training_checkpoint(self.old), cursor)

    def test_worker_rejects_sidecar_before_loading_weights_or_dataset(self):
        with patch('torch.load') as load:
            for key in ('resume', 'init_checkpoint'):
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, '仅用于生成'):
                    v3_worker.train({key: str(self.song)}, None, None, None)
            load.assert_not_called()

    def test_resume_control_remains_bound_to_original_job(self):
        dashboard.RECORD.write_text(json.dumps(dict(folder=str(self.old.parent))), encoding='utf-8')
        with patch.object(dashboard, 'process', return_value=object()), patch.object(dashboard, 'atomic') as write:
            dashboard.action('resume', {})
            write.assert_called_once_with(self.old.parent/'control.json', dict(action='run'))


if __name__ == '__main__':
    unittest.main()
