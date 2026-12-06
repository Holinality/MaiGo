import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import numpy as np

from accent_priority import AccentProfile
from audio_when import freeze, select_positions
from context_dataset_v4 import ContextDataset
from mct_v4_core import HOP, SR, audio_grid_supported
from mct_v4_timing import detect_timing
from quality_weights_v4 import apply_source_quality
from rhythm_evidence import onset_evidence, onset_peaks, quiet_frames
from section_labels_v043 import SIDECAR
from structure_analyzer_v041 import ROLE_INDEX
from train_syntax_v3 import build_cache


class AudioSectionTests(unittest.TestCase):
    def test_single_acoustic_hit_does_not_gain_neighboring_peak_frames(self):
        rate = SR / HOP
        frames = np.zeros((round(1.5 * rate), 80), dtype=np.float32)
        frames[:, 77] = 1.
        frames[60, 76] = 1.
        evidence = onset_evidence(frames, rate)
        self.assertEqual(onset_peaks(evidence, rate).tolist(), [60])
        self.assertEqual(evidence[59], 0.)
        self.assertEqual(evidence[61], 0.)

    def test_mixed_subdivisions_follow_supported_attacks_and_exportable_gaps(self):
        rate = SR / HOP
        expected = tuple(map(Fraction, ('0', '1/4', '1/2', '2/3', '5/6', '1')))
        evidence = np.zeros(round(2 * rate), dtype=np.float32)
        for beat in expected:
            evidence[round(float(beat) * .5 * rate)] = .95
        chosen = select_positions(evidence, 0, .5, 2, len(expected))
        self.assertEqual(chosen, expected)
        self.assertTrue(all(audio_grid_supported(b - a) for a, b in zip(chosen, chosen[1:])))

    def test_slow_attack_envelopes_keep_a_straight_rhythm_on_its_grid(self):
        rate = SR / HOP
        expected = tuple(Fraction(index, 2) for index in range(12))
        for bpm in (120, 175, 240):
            with self.subTest(bpm=bpm):
                beat_seconds = 60 / bpm
                evidence = np.zeros(round(8 * rate), dtype=np.float32)
                for beat in expected:
                    evidence[round((float(beat) * beat_seconds + .032) * rate)] = .9
                self.assertEqual(select_positions(evidence, 0, beat_seconds, 6, len(expected)), expected)

    def test_acoustically_supported_triplets_survive_the_straight_grid_prior(self):
        rate = SR / HOP
        for bpm in (120, 175, 240):
            for division in (3, 6):
                with self.subTest(bpm=bpm, division=division):
                    expected = tuple(Fraction(index, division) for index in range(12))
                    beat_seconds = 60 / bpm
                    evidence = np.zeros(round(8 * rate), dtype=np.float32)
                    for beat in expected:
                        evidence[round((float(beat) * beat_seconds + .005) * rate)] = .9
                    self.assertEqual(select_positions(
                        evidence, 0, beat_seconds, 12 / division, len(expected)), expected)

    def test_manual_clock_does_not_depend_on_automatic_onsets(self):
        result = detect_timing(np.zeros((10, 80), np.float32), 188, -.143)
        self.assertEqual((result['bpm'], result['offset'], result['source']), (188, -.143, 'manual'))
        self.assertFalse(result['needs_beat_review'])

    def test_rest_evidence_does_not_mask_faint_transients(self):
        rate = SR / HOP
        frames = np.zeros((round(4 * rate), 80), dtype=np.float32)
        evidence = np.zeros(len(frames), np.float32)
        for second in (1, 1.5, 2):
            evidence[round(second * rate)] = .7
        quiet = quiet_frames(frames, evidence, rate)
        self.assertTrue(quiet[round(.5 * rate)])
        self.assertFalse(quiet[round(1.5 * rate)])
        self.assertEqual(select_positions(evidence, 0, .5, 8, 3, quiet=quiet),
                         (Fraction(2), Fraction(3), Fraction(4)))
        profile = AccentProfile(frames, 0, 4, 120, evidence=evidence)
        self.assertLess(profile.grid_cost([dict(beat='3')]), profile.grid_cost([dict(beat='1')]))
        locked = AccentProfile(frames, 0, 4, 120, source_clock=((.5, 120),), evidence=evidence)
        self.assertEqual(locked.grid_cost([dict(beat='1')]), 0.)

    def test_freeze_preserves_a_whole_rest(self):
        rate = SR / HOP
        frames = np.zeros((round(8 * rate), 80), dtype=np.float32)
        evidence = np.zeros(len(frames), np.float32)
        frames[round(4.2 * rate):, 77] = 1
        evidence[round(5 * rate)] = .8
        segments = [dict(start_seconds=0, end_seconds=4, begin_beat=0),
                    dict(start_seconds=4, end_seconds=8, begin_beat=8)]
        plan = dict(phrases=[dict(role='body', attacks=8)] * 2)
        result = freeze(frames, segments, plan, [8], 0, 120, [], evidence=evidence)
        self.assertEqual(result['phrases'][0]['role'], 'silence')
        self.assertEqual(result['phrases'][0]['local_beats'], [])
        self.assertEqual(len(result['event_times']), 8)
        self.assertTrue(all(Fraction(t) >= 4 for t in result['event_times']))

    def test_audit_freezes_manual_sections_and_applies_to_an_existing_cache(self):
        frames = np.ones((round(8 * SR / HOP), 80), dtype=np.float32)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'source'
            song = source / 'Case Sensitive'
            song.mkdir(parents=True)
            chart = song / 'maidata.txt'
            chart.write_text('&title=Test\n&lv_5=12\n&inote_5=(120){4}1,2,3,4,5,6,7,8,E\n', encoding='utf-8')
            (song / 'track.wav').write_bytes(b'identity')
            label = song / SIDECAR
            label.write_text('[{"start":0,"end":2,"label":"主歌"},{"start":2,"end":4,"label":"副歌"}]', encoding='utf-8')
            report = apply_source_quality(dict(charts=[
                dict(chart=str(chart), difficulty=5, constant=12., chart_type='dx', status='verified')]), source)
            audit = root / 'audit.json'
            audit.write_text(json.dumps(report), encoding='utf-8')
            cache = root / 'cache'
            label.write_text('[{"start":0,"end":4,"label":"intro"}]', encoding='utf-8')
            with patch('train_syntax_v3.extract_audio', return_value=frames), patch(
                    'structure_analyzer_v041.analyze', side_effect=AssertionError('manual tags must bypass detector')):
                result = build_cache(source, cache, section_annotations=report['section_annotations'])
            self.assertEqual(result['manual_section_songs'], 1)
            row = json.loads((cache / 'index.jsonl').read_text(encoding='utf-8').splitlines()[0])
            with np.load(cache / row['plan_file']) as data:
                arrays = {k: data[k].copy() for k in data.files}
            self.assertEqual(arrays['section_roles'].tolist(), [ROLE_INDEX['verse'], ROLE_INDEX['chorus']])
            arrays['section_roles'][:] = 0
            np.savez_compressed(cache / row['plan_file'], **arrays)
            dataset = ContextDataset(cache, row['split'], audit)
            self.assertEqual(dataset[0]['section_roles'].tolist(), [ROLE_INDEX['verse'], ROLE_INDEX['chorus']])
            report.pop('section_annotations')
            audit.write_text(json.dumps(report), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '人工段落标注已移除'):
                ContextDataset(cache, row['split'], audit)
