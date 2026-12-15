import json
import unittest

import numpy as np

from phrase_memory import PhraseMemory


def phrase(tokens, beats=None):
    if beats is None:
        beats = range(len(tokens))
    return {'events': [dict(beat=beat, objects=token.split('/')) for beat, token in zip(beats, tokens)]}


def memory(*, fit=False, other_role=False, flat=False, silent=False):
    frames = np.zeros((128, 78))
    frames[:, 77] = .8
    if not flat:
        frames[np.arange(128), 64 + np.arange(128) // 8 % 12] = 1.
    onsets = np.tile([.95, .01, .02, .2, .15, .01, .02, .3], 16)
    segments = [dict(start_seconds=i * 4., end_seconds=(i+1) * 4.,
                     begin_beat=i * 8, bpm=120) for i in range(2)]
    if silent:
        segments[1]['silence'] = True
    if fit:
        for segment in segments:
            segment['source_events'] = [dict(beat=str(segment['begin_beat'] + b),
                                             objects=['unused source geometry'])
                                        for b in range(8)]
    sections = [dict(start_seconds=0., end_seconds=4., label='verse'),
                dict(start_seconds=4., end_seconds=8., label='chorus' if other_role else 'verse')]
    return PhraseMemory(np.tile(frames, (2, 1)), segments, sections, np.tile(onsets, 2), 32.)


class PhraseMemoryTests(unittest.TestCase):
    def setUp(self):
        self.a = phrase(['1', '2', '3/6', '4', '2', '6', '4', '7'])
        self.response = phrase(['8', '7', '6/3', '5', '7', '4', '2', '6'])
        self.unrelated = phrase(['1h[8:1]', 'C', '1', 'A5', '6/7', '1', '3', '6/8'])

    def test_music_links_prefer_a_coherent_answer_over_pasting(self):
        mem = memory()
        self.assertEqual(mem.cost(0, [], self.a), 0.)
        self.assertLess(mem.cost(1, [self.a], self.response), 0.)
        self.assertLess(mem.cost(1, [self.a], self.response), mem.cost(1, [self.a], self.unrelated))
        self.assertGreater(mem.cost(1, [self.a], self.a), 0.)
        self.assertGreater(mem.cost(1, [self.a], self.a), mem.cost(1, [self.a], self.response))
        report = json.loads(json.dumps(mem.report([self.a, self.response])))
        self.assertEqual(report['links'], 1)
        self.assertEqual(report['phrases'][0]['kind'], 'variation')

    def test_fit_uses_the_destination_clock_and_current_beam(self):
        mem = memory(fit=True)
        late = dict(events=[dict(e, beat=.75 + i * .5) for i, e in enumerate(self.response['events'])])
        normal = mem.cost(1, [self.a], self.response)
        self.assertEqual(normal, mem.cost(1, [self.a], late))
        self.assertNotEqual(normal, mem.cost(1, [self.unrelated], late))
        self.assertEqual(mem.cost(1, [None], late), 0.)
        audio = memory()
        self.assertLess(audio.cost(1, [self.a], self.response), audio.cost(1, [self.a], late))

    def test_no_false_recall_across_roles_silence_or_flat_chroma(self):
        for mem in (memory(flat=True), memory(silent=True), memory(other_role=True)):
            self.assertEqual(mem.cost(1, [self.a], self.response), 0.)
            self.assertEqual(mem.report([self.a, self.response])['links'], 0)

    def test_global_mirror_is_distinct_from_a_cadence_change(self):
        mirrored = phrase(['8', '7', '6/3', '5', '7', '3', '5', '2'])
        mem = memory()
        self.assertEqual(mem.report([self.a, mirrored])['phrases'][0]['kind'], 'transformed')
        self.assertLess(mem.cost(1, [self.a], self.response), mem.cost(1, [self.a], mirrored))

    def test_tiling_uses_fit_timing_and_ignores_whole_bar_rotation(self):
        mem = memory(fit=True)
        hook = phrase(list('12342345'))
        repeat = phrase(list('34564321'))
        answer = phrase(list('34674217'))
        self.assertLess(mem.tiling_cost(0, [], hook), 0.)
        self.assertEqual(mem.tiling_cost(0, [], phrase(list('12341234'))), 0.)
        self.assertGreater(mem.tiling_cost(0, [], hook, wants_answer=True), 0.)
        self.assertGreater(mem.tiling_cost(1, [hook], repeat), 0.)
        self.assertEqual(mem.tiling_cost(1, [hook], answer), 0.)
        self.assertLess(mem.tiling_cost(1, [None], repeat), 0.)
        self.assertGreater(memory().tiling_cost(1, [hook], repeat), 0.)
        other = memory(fit=True)
        other.clocks[1] = (0, .5, 2, 3, 4, 5, 6, 7)
        self.assertEqual(other.tiling_cost(1, [hook], repeat), 0.)

    def test_complete_opening_only_on_identical_fit_clock(self):
        from types import SimpleNamespace
        from tempo_playability import TempoGuard
        from hand_flow import HandFlow
        mem=memory(fit=True)
        for segment in mem.segments:
            for e in segment['source_events']:
                e.update(start=str(int(e['beat'])/2),bpm=120)
        composer=SimpleNamespace(tempo_guard=TempoGuard(mem.segments,13.5),
            hand_flow=HandFlow(performance=True),strain_limits=np.array([20,40]),ys=np.ones(16))
        for key,row in enumerate((self.a,self.response)):
            row.update(id=key,y=np.zeros(16),beats=8)
            for event in row['events']:
                event['bpm']=120
        def variants():
            return mem.fit_returns(1,[(0,[self.a],{}, {})],[(1,self.response)],composer,np.zeros(16),set())
        candidate=variants()[0][1]
        self.assertEqual(candidate['bar_return']['segment'],0)
        self.assertEqual([e['objects'] for e in candidate['events']],
                         [e['objects'] for e in self.a['events'][:4]+self.response['events'][4:]])
        self.a['events'][3]['objects']=['1h[4:2]']
        self.assertFalse(variants())
        self.a['events'][3]['objects']=['4']
        mem.segments[1]['source_events'][1]['beat']='19/2'
        self.assertFalse(variants())


if __name__ == '__main__':
    unittest.main()
