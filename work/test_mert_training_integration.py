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
from mert_audio import (MERT_BAR_ALIGNMENT, MODEL_ID,
                        SCHEMA as MERT_SCHEMA)
from sustain_context_v4 import STATE_WIDTH
from test_context_training_integration import TinyDataset
from test_mert_cache_audit import make_cache
from v3_worker import Reporter, benchmark_layout, train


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


class BenchmarkLayoutTests(unittest.TestCase):
    def test_default_covers_both_counterfactuals_and_at_least_two_updates(self):
        self.assertEqual(benchmark_layout({'gradient_accumulation': 4}, 100), (8, 64))
        self.assertEqual(benchmark_layout({'gradient_accumulation': 64}, 250), (64, 128))
        self.assertEqual(benchmark_layout({'gradient_accumulation': 4}, 16), (8, 8))
        self.assertEqual(benchmark_layout({'gradient_accumulation': 4}, 3), (0, 3))
        self.assertEqual(benchmark_layout({'gradient_accumulation': 4, 'benchmark_measure_batches': 12}, 16), (4, 12))
        with self.assertRaisesRegex(ValueError, 'only 16 available'):
            benchmark_layout({'gradient_accumulation': 4, 'benchmark_measure_batches': 17}, 16)


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
class MERTTrainingIntegrationTests(unittest.TestCase):
    def test_benchmark_records_warmed_steps_and_both_counterfactuals_without_checkpoint(self):
        class VariedBarsDataset(TinyMERTDataset):
            def __getitem__(self, index):
                item = super().__getitem__(index)
                for key, width in (('bar_audio', 112), ('mert_bar_audio', 1024)):
                    item[key] = np.broadcast_to(np.arange(4, dtype=item[key].dtype)[:, None], (4, width)).copy()
                for key in ('plan_target', 'rhythm_target', 'plan_valid', 'section_roles'):
                    item[key] = np.concatenate((item[key], item[key][-1:]))
                return item

        small = MERTModelConfig(d_model=32, nhead=4, encoder_layers=1, decoder_layers=1,
                                dim_ff=64, dropout=0)
        with tempfile.TemporaryDirectory(prefix='mct-mert-benchmark-') as raw:
            root = Path(raw)
            cache = root / 'cache'
            make_cache(cache, root)
            audit = root / 'audit.json'
            audit.write_text('{"charts":[]}', encoding='utf-8')
            config = dict(architecture=ContextChartTransformer060.architecture, catalog_audit=str(audit),
                          batch_size=1, gradient_accumulation=1, epochs=1, learning_rate=.0002,
                          weight_decay=.01, num_workers=0, clip_grad_norm=1., hours=0,
                          compile=False, model_config=asdict(small),
                          benchmark_warmup_batches=1, benchmark_measure_batches=8)
            with patch('context_dataset_v4.MERTContextDataset', VariedBarsDataset):
                train(config, cache, root, Reporter(root), benchmark=True)
            result = json.loads((root / 'benchmark.json').read_text(encoding='utf-8'))
            self.assertEqual(result['warmup_batches'], 1)
            self.assertEqual(len(result['steps_seconds']), 8)
            self.assertEqual(result['measured']['supervised_tokens'], 24)
            self.assertEqual(result['measured']['optimizer_updates'], 8)
            self.assertEqual(result['by_path']['standard']['batches'], 6)
            self.assertEqual(result['by_path']['native_and_mert']['batches'], 1)
            self.assertEqual(result['by_path']['native']['batches'], 1)
            self.assertIsNone(latest(root))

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
            make_cache(cache, root)
            schema_path = cache / 'schema.json'
            schema = json.loads(schema_path.read_text(encoding='utf-8'))
            local_digest = 'a' * 64
            schema['mert_local_model_sha256'] = local_digest
            schema_path.write_text(json.dumps(schema), encoding='utf-8')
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
                self.assertEqual(saved['mert_local_model_sha256'], local_digest)
                sidecar = json.loads(checkpoint.with_suffix('.json').read_text(encoding='utf-8'))
                self.assertEqual(sidecar['mert_local_model_sha256'], local_digest)
                self.assertEqual(saved['model_version'], '0.6.1')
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
                for folder, epoch in ((first, 1), (second, 2)):
                    progress = json.loads((folder / 'progress.json').read_text(encoding='utf-8'))
                    history = (folder / 'history.jsonl').read_text(encoding='utf-8').splitlines()
                    row = json.loads(history[-1])
                    self.assertEqual(row['epoch'], epoch)
                    for key in ('validation_rhythm_loss', 'validation_mert_rhythm_loss',
                                'validation_mert_plan_loss'):
                        self.assertGreater(row[key], 0.)
                        self.assertTrue(np.isfinite(row[key]))
                        self.assertEqual(progress[key], row[key])

                from generate_context_v4 import InferenceTransformer060, load_model

                model, provenance = load_model(
                    latest(second), 'dx', 5, 12., torch.device('cpu')
                )
                self.assertIsInstance(model, InferenceTransformer060)
                self.assertEqual(provenance['mert_audio_schema'], MERT_SCHEMA)
                self.assertEqual(provenance['mert_local_model_sha256'], local_digest)
                self.assertEqual(
                    provenance['mert_model'], 'm-a-p/MERT-v1-330M'
                )

                schema['mert_local_model_sha256'] = 'b' * 64
                schema_path.write_text(json.dumps(schema), encoding='utf-8')
                for key, job in (
                    ('续训', resumed_config),
                    ('后训练初始', dict(config, init_checkpoint=str(checkpoint))),
                ):
                    with self.subTest(operation=key), self.assertRaisesRegex(ValueError, key + '检查点的 MERT'):
                        train(job, cache, second, Reporter(second))


if __name__ == '__main__':
    unittest.main()
