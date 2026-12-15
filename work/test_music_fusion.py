"""Music-only unit tests. No chart decoding, downloaded weights or training."""
import unittest

import numpy as np

from musical_structure import PLAN_FIELDS
from music_arrangement import MusicPlan
from music_coach import explain
from music_fusion import DualMusic, sixteenth_clock
from music_model_notes import model_note
from test_music_arrangement import BEATS, plan_for, timeline


class MusicFusionTests(unittest.TestCase):
    def test_tempo_changes_and_tail_padding(self):
        cells = [dict(beat='0',start='0',bpm=120),
                 dict(beat='2',start='1',bpm=60,end='5/2',end_beat='7/2')]
        dual = DualMusic(plan_for(timeline()),[(0.,2.5)],cells)
        self.assertEqual(dual.edges[0][8:], [1.,1.25,1.5,1.75,2.,2.25,2.5,2.5,2.5])
        raw = np.zeros((1,16))
        raw[0,14:] = 1000.
        dual.finish(np.zeros((1,12)),raw)
        np.testing.assert_allclose(dual.rhythm[0,:14], 1/14)
        self.assertEqual(dual.rhythm[0,14:].sum(),0.)
        self.assertEqual(dual.at(2.5),0.)
        with self.assertRaises(ValueError):
            sixteenth_clock([(0.,2.6)],cells)

    def test_fused_goals_preserve_anchors_and_density(self):
        plan = plan_for(timeline(),BEATS)
        anchors = [g.cue.seconds for g in plan.fixed[0]]
        dual = DualMusic(plan,[(1.,2.92)])
        self.assertEqual(np.flatnonzero(dual.rhythm_bias).tolist(),[0,3,6,8])
        for field in ('event_rate','same_time_share'):
            self.assertEqual(dual.plan_bias[0,0,PLAN_FIELDS.index(field)],0.)
        self.assertGreater(dual.plan_bias[0,0,PLAN_FIELDS.index('break_share')],0.)
        dual.finish(dual.plan_bias[0],dual.rhythm_bias[0])
        plan.bind_model(dual,42)
        self.assertEqual(anchors,[g.cue.seconds for g in plan.fixed[0]])
        data = plan.labels('fit','a'*64)
        self.assertEqual(data['dual_stream']['updates'],42)
        self.assertAlmostEqual(sum(data['dual_stream']['bars'][0]['rhythm']),1.,places=6)
        self.assertIn('双流模型',model_note(data,1.,2.))

    def test_audio_peak_and_grid_share_a_bin_despite_jitter(self):
        old = plan_for(timeline(((12,.90),)))
        plan = MusicPlan(old.timeline,old.segments,old.sections,13.5,
                         guidance=[dict(start=0.,end=.2,intent='accent')])
        dual = DualMusic(plan,[(0.,2.)])
        dual.finish(dual.plan_bias[0],dual.rhythm_bias[0])
        self.assertGreater(dual.at(.12,acoustic=True),0.)
        self.assertEqual(dual.at(.12,acoustic=True),dual.at(.125-1.e-14))
        self.assertLess(dual.at(.12),0.)
        plan.bind_model(dual,1)
        self.assertIn('一致',model_note(plan.labels('audio','a'*64),0.,2.))

    def test_invalid_prediction_fails_before_planning(self):
        dual = DualMusic(plan_for(timeline()),[(0.,2.)])
        for value in (np.array([[np.nan]*16]), np.zeros((2,16))):
            with self.assertRaises(ValueError):
                dual.finish(np.zeros((1,12)),value)

    def test_no_peaks_no_bias_and_no_synthetic_onsets(self):
        plan = plan_for(timeline((),energy=0.))
        dual = DualMusic(plan,[(0.,2.)])
        self.assertFalse(dual.plan_bias.any() or dual.rhythm_bias.any())
        dual.finish(dual.plan_bias[0],np.arange(16)[None])
        plan.bind_model(dual,1)
        self.assertFalse(plan.when_evidence().any())

    def test_section_contrast_uses_rate_not_count(self):
        data = dict(seconds=6.,stem_policy='mock',mode='audio',
                    sections=[dict(label='verse',start_seconds=0.,end_seconds=4.),
                              dict(label='chorus',start_seconds=4.,end_seconds=6.)],
                    landmarks=[dict(seconds=t,strength=.8,tags=['ensemble_hit'])
                               for t in (0.,1.,2.,3.,4.,4.5,5.,5.5)])
        self.assertIn('全曲结构',explain(data,0.,6.,'哪里是副歌'))
        self.assertIn('齐奏变密',explain(data,4.,6.,'副歌怎么写'))
        data.pop('stem_policy')
        self.assertNotIn('齐奏变密',explain(data,4.,6.,'副歌怎么写'))


if __name__=='__main__':
    unittest.main()
