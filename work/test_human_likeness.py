import unittest

import numpy as np

from human_likeness import analyze, quality_gate


def chart(events):
    body = ''.join(f'{event},' for event in events)
    return f'&first=0\n&inote_5=(120){{4}}{body}E\n'


class HumanLikenessTests(unittest.TestCase):
    def test_mirrored_each_is_unordered_in_chart_scoring_only(self):
        from chart_schema_v3 import parse_chart
        from human_likeness import _motif_signature, _phrase_rows
        text = chart(['4/6', '4/7', '1', '2', '3/5', '2/5', '8', '7'])
        rows = _phrase_rows(parse_chart(text, 5), width=4)
        self.assertNotEqual(_motif_signature(rows[0]), _motif_signature(rows[1]))
        self.assertEqual(_motif_signature(rows[0])[1][0], (0, 2))
        score = analyze(text, 5)['dimensions']['motif_grammar']
        self.assertEqual(score['unique_motifs'], 1)
        self.assertEqual(score['adjacent_reuse_ratio'], 1.)

    def test_each_preserves_which_key_is_held(self):
        first = ['1h[4:1]/3', '4', '5', '6']
        for pair, unique in [('3/1h[4:1]', 1), ('1/3h[4:1]', 2)]:
            text = chart(first + [pair] + first[1:])
            score = analyze(text, 5)['dimensions']['motif_grammar']
            self.assertEqual(score['unique_motifs'], unique)

    def test_standalone_scoring_locates_an_occupied_hand_after_a_quiet_phrase(self):
        # One hand is still holding button 1 when two new keys arrive on beat 16.
        events = ['1h[1:5]'] + [''] * 7 + ['4'] + [''] * 7
        blocked = analyze(chart(events + ['2/6']), 5)['dimensions']['hand_ergonomics']
        free = analyze(chart(['1'] + events[1:] + ['2/6']), 5)['dimensions']['hand_ergonomics']
        self.assertGreater(blocked['maximum_join_cost'], free['maximum_join_cost'])
        worst = blocked['highest_cost_joins'][0]
        self.assertEqual((worst['segment_index'], worst['start_seconds']), (2, 8.0))

    def test_style_coherence_prefers_one_charter_and_close_tempo(self):
        cells = None
        text = chart(['1', '2', '3', '4', '5', '6', '7', '8'])
        coherent = analyze(
            text, 5,
            style_sources=[
                dict(designer='Designer A', source_bpm=120, target_bpm=122),
                dict(designer='Designer A', source_bpm=118, target_bpm=122),
            ],
        )
        mixed = analyze(
            text, 5,
            style_sources=[
                dict(designer='Designer A', source_bpm=180, target_bpm=90),
                dict(designer='Designer B', source_bpm=80, target_bpm=180),
            ],
        )
        self.assertGreater(
            coherent['dimensions']['charter_style']['score'],
            mixed['dimensions']['charter_style']['score'],
        )

    def test_emotional_contour_rewards_chart_density_following_audio(self):
        text = chart(
            ['1', '2'] + [','] * 6
            + ['1', '2', '3', '4', '5', '6', '7', '8'] + [','] * 0
            + ['1', '2', '3', '4', '5', '6', '7', '8',
               '1', '2', '3', '4', '5', '6', '7', '8']
        )
        frames = round(24 * 22050 / 256)
        audio = np.zeros((frames, 80), dtype=np.float32)
        sections = [
            dict(start_seconds=0, end_seconds=4, label='intro'),
            dict(start_seconds=4, end_seconds=8, label='verse'),
            dict(start_seconds=8, end_seconds=12, label='chorus'),
        ]
        for index, onset in enumerate((.1, 1.5, 4.)):
            left = round(index * 4 * 22050 / 256)
            right = round((index + 1) * 4 * 22050 / 256)
            audio[left:right, 76] = onset
            audio[left:right, 77] = onset * .7
            audio[left:right, 43:64] = onset
        report = analyze(text, 5, audio=audio, sections=sections)
        emotion = report['dimensions']['emotional_contour']
        self.assertIsNotNone(emotion)
        self.assertGreater(emotion['rank_correlation'], .5)
        self.assertGreater(emotion['score'], 75)

    def test_quality_gate_rejects_fragmented_mechanical_patterns(self):
        report = dict(score=44, dimensions={
            'pulse_hierarchy': dict(score=30),
            'phrase_flow': dict(score=30),
            'hand_ergonomics': dict(score=30),
            'motif_grammar': dict(score=20),
            'emotional_contour': dict(score=10),
        })
        verdict = quality_gate(report)
        self.assertFalse(verdict['passed'])
        self.assertGreaterEqual(len(verdict['reasons']), 5)


if __name__ == '__main__':
    unittest.main()
