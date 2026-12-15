"""Read-only model explanations from synthetic predictions and audio labels."""
from copy import deepcopy
from math import log1p
import unittest

from musical_structure import PLAN_FIELDS
from music_model_notes import model_note


def bar(start=0., rate=1., peak=4, **values):
    plan = dict(event_rate=log1p(rate), **values)
    rhythm = [.04]*16
    rhythm[peak] = .40
    return dict(start=start, end=start+2., plan=[plan.get(k,0.) for k in PLAN_FIELDS],
                meter=[start+i/8. for i in range(17)], rhythm=rhythm)


def report(*bars, peaks=()):
    return dict(dual_stream=dict(updates=123, bars=list(bars)),
                landmarks=[dict(seconds=t,strength=s) for t,s in peaks])


class ModelNoteTests(unittest.TestCase):
    def test_missing_nonoverlap_and_invalid_plan_are_ignored(self):
        for data in ({}, {'dual_stream':None}, report(), report(bar(2.)),
                     report(bar(touch_share=float('nan'))), report({'start':0., 'end':2.})):
            self.assertEqual(model_note(data,0,2),'')

    def test_decode_log_rate_before_time_weighting(self):
        # Half a second of the first bar and 1.5 seconds of the second.
        data = report(bar(rate=1.,break_share=.1),bar(2.,rate=3.,break_share=.3))
        text = model_note(data,1.5,3.5,'重音')
        self.assertIn('每拍约 2.50',text)
        self.assertIn('25.0%',text)
        self.assertEqual(text.count('。'),2)

    def test_questions_use_their_own_plan_fields_and_do_not_mutate(self):
        data = report(bar(hold_share=.1,touch_share=.23,same_time_share=.12,
                          repeat_share=.17,motion=.5))
        original = deepcopy(data)
        for query,words in [('适合 Touch 吗',('Touch','23.0%','10.0%')),
                            ('手顺怎么排',('同刻','12.0%','17.0%','左右手')),
                            ('如何呼应',('复用率','17.0%','2.0 个键距','无法','镜像'))]:
            with self.subTest(query=query):
                text = model_note(data,0,2,query)
                for word in words:
                    self.assertIn(word,text)
        self.assertEqual(data,original)

    def test_audio_and_model_are_on_independent_scales(self):
        data = report(bar(),peaks=[(.512,.91)])
        text = model_note(data,.5,.625)
        self.assertIn('0:00.500–0:00.625',text)
        self.assertIn('40.0%',text)
        self.assertIn('声学强度 0.91',text)
        self.assertIn('一致',text)
        self.assertIn('123',text)

    def test_chart_target_does_not_override_quiet_audio_or_shifted_peak(self):
        data = report(bar(),peaks=[(.51,.32),(.625,.84)])
        data['anchors'] = [dict(seconds=.51,target=.96,strength=.32)]
        self.assertIn('另一格 0:00.625',model_note(data,0,2))
        self.assertIn('没有标出的音频重音',model_note(data,0,.625))
        data['landmarks'] = []
        self.assertIn('缺少独立音频峰值',model_note(data,0,2))

    def test_a_normalized_head_does_not_suggest_onsets_in_silence_or_fit_gaps(self):
        data = report(bar())
        data['rests'] = [[0.,1.]]
        self.assertEqual(model_note(data,0.,.9),'')
        data.update(mode='fit',anchors=[dict(seconds=1.25)])
        self.assertEqual(model_note(data,1.,1.25),'')
        self.assertTrue(model_note(data,1.25,2.))

    def test_padding_and_out_of_range_bins_cannot_win(self):
        b = bar(peak=15)
        b['end'] = 1.
        b['meter'] = [min(i/8.,1.) for i in range(17)]
        b['rhythm'] = [.30,.10,.04,.03,.02,.02,.02,.02]+[.01]*7+[.38]
        text = model_note(report(b),.125,1.)
        self.assertIn('0:00.125–0:00.250',text)
        self.assertIn('10.0%',text)
        self.assertNotIn('38.0%',text)

    def test_explains_original_and_adjusted_mass_without_second_inference(self):
        b = bar()
        # Undo a doubling of the peak mass, .20/(.60+.20) = .25.
        b['rhythm_prior'] = [log1p(1.) if i==4 else 0. for i in range(16)]
        text = model_note(report(b),0.,2.)
        self.assertIn('25.0% 调整到 40.0%',text)

    def test_nonuniform_meter_and_flat_distribution(self):
        b = bar()
        b['meter'][4:6] = [.487,.679]
        self.assertIn('0:00.487–0:00.679',model_note(report(b),0,2))
        b['rhythm'] = [1/16]*16
        self.assertIn('缺少明确高点',model_note(report(b),0,2))
        b['meter'] = [0.]*17
        self.assertIn('缺少有效',model_note(report(b),0,2))


if __name__ == '__main__':
    unittest.main()
