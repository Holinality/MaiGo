"""End-to-end CUDA train, resume and strict-load test for the 0.6 MERT model."""
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from checkpoint_store import latest
from context_transformer_v4 import ContextChartTransformer060, MERTModelConfig
from learning_profile_v4 import ENHANCED_PROFILE
from mert_audio import (MERT_BAR_ALIGNMENT, MODEL_ID, MODEL_REVISION,
                        SCHEMA as MERT_SCHEMA)
from sustain_context_v4 import STATE_WIDTH
from test_context_training_integration import TinyDataset
from v3_worker import Reporter, train


class TinyMERTDataset(TinyDataset):
    sustain_active_windows = 1

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.records = [dict(record) for record in self.records] * 9

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        item = super().__getitem__(index)
        item.update(
            bar_audio=np.ones((3, 112), np.float32),
            mert_audio=np.ones((6, 1024), np.float16),
            global_mert=np.ones((32, 1024), np.float16),
            mert_bar_audio=np.ones((3, 1024), np.float16),
            sustain_state=np.ones((1, STATE_WIDTH), np.float32),
            sustain_length=1,
        )
        return item


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
class MERTTrainingIntegrationTests(unittest.TestCase):
    def test_train_resume_and_strict_generation_load(self):
        small = MERTModelConfig(
            d_model=32,
            nhead=4,
            encoder_layers=1,
            decoder_layers=1,
            dim_ff=64,
            dropout=0,
        )
        with tempfile.TemporaryDirectory(prefix='mct-mert-test-') as raw:
            root = Path(raw)
            cache = root / 'cache'
            cache.mkdir()
            (cache / 'schema.json').write_text(
                json.dumps({
                    'mert_audio_schema': MERT_SCHEMA,
                    'mert_model': MODEL_ID,
                    'mert_revision': MODEL_REVISION,
                    'mert_features': 1024,
                    'mert_rate': 75,
                    'mert_bar_alignment': MERT_BAR_ALIGNMENT,
                }),
                encoding='utf-8',
            )
            audit = root / 'audit.json'
            audit.write_text('{"charts":[]}', encoding='utf-8')
            first = root / 'first'
            first.mkdir()
            config = dict(
                architecture=ContextChartTransformer060.architecture,
                catalog_audit=str(audit),
                batch_size=1,
                gradient_accumulation=1,
                epochs=1,
                learning_rate=.0002,
                weight_decay=.01,
                num_workers=0,
                clip_grad_norm=1.,
                hours=0,
                compile=False,
                model_config=asdict(small),
            )
            with patch('context_dataset_v4.MERTContextDataset', TinyMERTDataset):
                train(config, cache, first, Reporter(first))
                checkpoint = latest(first)
                saved = torch.load(
                    checkpoint, map_location='cpu', weights_only=False
                )
                self.assertEqual(
                    saved['schema'], ContextChartTransformer060.architecture
                )
                self.assertEqual(saved['mert_audio_schema'], MERT_SCHEMA)
                self.assertEqual(saved['mert_features'], 1024)
                self.assertEqual(saved['mert_rate'], 75)
                self.assertEqual(saved['mert_bar_alignment'], MERT_BAR_ALIGNMENT)
                self.assertEqual(saved['model_version'], '0.6.0')
                self.assertEqual(saved['learning_profile'], ENHANCED_PROFILE)
                self.assertIn('best.json', [p.name for p in first.iterdir()])
                progress = json.loads(
                    (first / 'progress.json').read_text(encoding='utf-8'))
                self.assertIn('mert_chart_alignment', progress['loss_parts'])
                self.assertIn('mert_rhythm_alignment', progress['loss_parts'])

                second = root / 'second'
                second.mkdir()
                resumed_config = dict(
                    config,
                    epochs=2,
                    resume=str(checkpoint),
                )
                train(resumed_config, cache, second, Reporter(second))
                resumed = torch.load(
                    latest(second), map_location='cpu', weights_only=False
                )
                self.assertEqual(resumed['next_epoch'], 3)
                self.assertGreater(resumed['updates'], saved['updates'])

                from generate_context_v4 import InferenceTransformer060, load_model

                model, provenance = load_model(
                    latest(second), 'dx', 5, 12., torch.device('cpu')
                )
                self.assertIsInstance(model, InferenceTransformer060)
                self.assertEqual(provenance['mert_audio_schema'], MERT_SCHEMA)
                self.assertEqual(
                    provenance['mert_model'], 'm-a-p/MERT-v1-330M'
                )


if __name__ == '__main__':
    unittest.main()
