import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from context_dataset_v4 import ContextDataset, collate
from generation_permits import write_publication_receipt
from quality_score_training import (
    DIMENSIONS, POLICY, apply_window_weights, collect_generation_feedback,
    source_window_scores, validate_feedback,
)


class ScoreTrainingTests(unittest.TestCase):
    def test_feedback_uses_measured_facets_and_bound_publications(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name, architecture, hand in (('valid', 'mert', 20), ('other', 'old', 95), ('stale', 'mert', 1)):
                folder = root / name
                folder.mkdir()
                output, audio, checked = (folder / n for n in ('maidata.txt', 'track.mp3', 'checked.json'))
                output.write_text('&inote_5=(120){4}1,2,E', encoding='utf-8')
                audio.write_bytes(b'audio fixture')
                checked.write_text(json.dumps(dict(
                    engine='MaiMuriDX', passed=True, sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                    parse_errors=0, static_count=0, dynamic_count=0)), encoding='utf-8')
                write_publication_receipt(output, audio, checked, {}, {}, mode='audio', chart_type='dx')
                report = dict(schema='mct-chart-score/2-human-calibrated', score=100,
                              dimensions=dict(onset_alignment=dict(score=90), human_likeness=dict(
                                  dimensions=dict(hand_ergonomics=dict(score=hand),
                                                  phrase_flow=dict(score=80),
                                                  motif_grammar=dict(score=70)))))
                (folder / 'composition.json').write_text(
                    json.dumps(dict(passed=True, transformer=dict(architecture=architecture), chart_score=report)),
                    encoding='utf-8')
                if name == 'stale':
                    output.write_text('edited chart', encoding='utf-8')
            damaged = root / 'damaged'
            damaged.mkdir()
            (damaged / 'composition.json').write_text('[]', encoding='utf-8')
            feedback = collect_generation_feedback(root, architecture='mert')
            self.assertEqual(len(feedback['reports']), 1)
            self.assertEqual(feedback['medians']['hand_ergonomics'], 20)
            self.assertGreater(feedback['priorities']['hand_ergonomics'],
                               feedback['priorities']['onset_alignment'])
            self.assertNotIn('score', feedback)
            frozen = json.loads(json.dumps(feedback))
            self.assertEqual(validate_feedback(frozen), feedback)

    def test_weak_generated_dimension_prefers_sources_that_demonstrate_it(self):
        def rows():
            return [dict(chart_type='dx', difficulty=5, level=13.8, bpm=175,
                         source_scores=dict(zip(DIMENSIONS, values)))
                    for values in ((95, 20, 70, 70), (20, 95, 70, 70),
                                   (60, 60, 70, 70), (60, 60, 70, 70))]
        feedback = dict(policy=POLICY, priorities=dict.fromkeys(DIMENSIONS, 1.))
        feedback['priorities'].update(hand_ergonomics=2., onset_alignment=.5)
        data = rows()
        summary = apply_window_weights(data, feedback)
        self.assertGreater(data[1]['score_weight'], data[0]['score_weight'])
        self.assertTrue(all(.8 <= row['score_weight'] <= 1.2 for row in data))
        self.assertEqual(summary['windows'], 4)
        self.assertEqual(summary['feedback'], feedback)

    def test_different_difficulty_and_authored_rest_are_not_downweighted(self):
        rows = [dict(chart_type='dx', difficulty=5, level=13.8, bpm=175,
                     source_scores={name: 100 for name in DIMENSIONS}) for _ in range(4)]
        hard = dict(chart_type='dx', difficulty=5, level=14.8, bpm=175,
                    source_scores={name: 20 for name in DIMENSIONS})
        fast = dict(chart_type='dx', difficulty=5, level=13.8, bpm=300,
                    source_scores={name: 20 for name in DIMENSIONS})
        rest = dict(chart_type='dx', difficulty=5, level=13.8, bpm=175, source_scores={})
        rows += [hard, rest, fast]
        apply_window_weights(rows)
        self.assertEqual(hard['score_weight'], 1.)
        self.assertEqual(rest['score_weight'], 1.)
        self.assertEqual(fast['score_weight'], 1.)

    def test_real_source_scores_become_collated_loss_weights(self):
        from chart_schema_v3 import ALPHABET, SCHEMA, parse_chart, training_windows
        from musical_structure import summarize
        from structure_analyzer_v041 import ANALYZER
        from train_syntax_v3 import SyntaxDataset

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cache = root / 'cache'
            cache.mkdir()
            (cache / 'schema.json').write_text(json.dumps(
                dict(schema=SCHEMA, alphabet=ALPHABET, complete=True, semantic_structure=ANALYZER)))
            audio = np.zeros((800, 80), np.float32)
            audio[:, 77] = 1
            audio[::43, 76] = .8
            np.save(cache / 'audio.npy', audio)
            np.save(cache / 'audio.global.npy', np.ones((8,80), np.float32))
            records = []
            for index, notes in enumerate(('1,2,3,4,5,6,7,8,',
                                           '1/8,2/7,3/6,4/5,1/8,2/7,3/6,4/5,',
                                           '1,5,1,5,1,5,1,5,',
                                           '1h[4:1],2,3h[4:1],4,5h[4:1],6,7h[4:1],8,')):
                chart = root / f'{index}.txt'
                text = '&inote_5=(120){4}' + notes + 'E'
                chart.write_text(text, encoding='utf-8')
                cells = parse_chart(text, 5)
                signature = hashlib.sha256((str(chart.resolve()) + '5' + text).encode()).hexdigest()
                plan_name = signature + '.plan.npz'
                plan = summarize(cells, audio, 22050, 256)
                np.savez(cache / plan_name, **plan)
                window = next(training_windows(cells))
                records.append(dict(window, chart=str(chart), difficulty=5, level=13.8, bpm=175,
                                    chart_type='dx', catalog=dict(quality_weight=2. if index == 0 else 1.),
                                    audio_sha256='audio', audio_file='audio.npy', plan_file=plan_name,
                                    prior_tokens=[], forbidden_tokens=[]))
            dataset = object.__new__(ContextDataset)
            SyntaxDataset.__init__(dataset, cache, 'train', load_index=False)
            dataset.records = records
            dataset.references = {}
            dataset.reference_policy = 'verified-only-v1'
            dataset.split = 'train'
            dataset.geometry_policy = 'unaugmented-v1'
            dataset.epoch = 0
            dataset.causal_prefix_policy = 'off'
            progress = []
            score_cache = root / 'score-cache'
            summary = dataset.prepare_score_training(
                score_cache=score_cache, progress=lambda done, total: progress.append((done, total)))
            self.assertEqual((summary['windows'], summary['charts']), (4, 4))
            self.assertEqual(summary['scored_windows'], 4)
            self.assertEqual(set(records[0]['source_scores']), set(DIMENSIONS))
            self.assertEqual(progress[-1], (4, 4))
            self.assertEqual(dataset.prepare_score_training(score_cache=score_cache)['cache_hits'], 4)
            first = next(score_cache.glob('*.json'))
            broken = json.loads(first.read_text())
            first_key = next(iter(broken['scores']))
            broken['scores'][first_key]['hand_ergonomics'] = float('nan')
            first.write_text(json.dumps(broken))
            self.assertEqual(dataset.prepare_score_training(score_cache=score_cache)['cache_hits'], 3)
            legacy = dataset.prepare_score_training(score_cache=score_cache, legacy_hand_flow=True)
            self.assertEqual(legacy['cache_hits'], 0)
            self.assertNotEqual(legacy['source_score_policy'], summary['source_score_policy'])
            self.assertEqual(dataset.prepare_score_training(score_cache=score_cache,
                                                       legacy_hand_flow=True)['cache_hits'], 4)
            self.assertEqual(dataset.prepare_score_training(score_cache=score_cache)['cache_hits'], 4)
            item = dataset[0]
            self.assertAlmostEqual(item['quality_weight'], 2 * records[0]['score_weight'])
            batch = collate([dataset[index] for index in range(4)])
            expected = torch.tensor([dataset[index]['quality_weight'] for index in range(4)])
            self.assertTrue(torch.equal(batch['quality_weights'], expected))
            self.assertTrue(any(abs(records[0]['score_weight'] - row['score_weight']) > 1e-7 for row in records[1:]))
            dataset.split = 'validation'
            self.assertEqual(dataset[0]['quality_weight'], 1.)


if __name__ == '__main__':
    unittest.main()
