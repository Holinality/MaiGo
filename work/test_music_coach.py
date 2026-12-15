"""CPU-only checks using synthetic music labels; no song or model required."""
from copy import deepcopy
import unittest

from music_coach import explain, question_range, suggest


def cue(t, strength=.85, **kwargs):
    return dict(seconds=t, strength=strength, **kwargs)


class QuestionTests(unittest.TestCase):
    def test_timestamp_ranges_override_selection(self):
        for question in ('1:15–1:16 如何强调', '1：15-1：16', '75至76秒', '第75秒',
                         '1分15秒到16秒', '1分15秒到1分16秒', '75秒～76秒'):
            with self.subTest(question=question):
                self.assertEqual(question_range(question, 1, 2, 90), (75.,76.))
        self.assertEqual(question_range('1:29.50 的手顺', 1, 2, 90), (89.5,90.))

    def test_numbers_in_music_questions_are_not_timestamps(self):
        for question in ('188 BPM 下 16分2连怎么排', '为什么 3+3+2 的最后一个重音较轻',
                         '1-8键要不要 180° 旋转', ''):
            self.assertEqual(question_range(question, 5, 7, 10), (5.,7.))

    def test_invalid_time_is_not_silently_moved(self):
        for question in ('1:60', '1:30', '1:20-1:10', '90秒到94秒'):
            with self.assertRaises(ValueError):
                question_range(question, 1, 2, 90)


class PassageTests(unittest.TestCase):
    def test_grouped_resolution_is_soft_but_structurally_important(self):
        ts = [10.,10.36,10.72,10.96]
        anchors = [cue(t, value, group='3+3+2', section='chorus', target=.95, drum=.90,
                       tags=['ensemble_hit','low_drum','vocal_attack','bass_attack'] if i<3 else ['low_drum'])
                   for i,(t,value) in enumerate(zip(ts,[.92,.88,.86,.55]))]
        report = dict(anchors=anchors, mode='fit', seconds=12,
                      groups=[dict(kind='3+3+2', seconds=[t+.02 for t in ts])])
        before = deepcopy(report)
        text = explain(report, 0, 1, '0:10–0:11 如何强调副歌重音')
        for word in ('副歌','3+3+2','0:10.960','0.55','0.95','最后两格','鼓、贝斯、人声'):
            self.assertIn(word,text)
        self.assertEqual(suggest(report,10,11), ['accent','no_touch'])
        self.assertEqual(report,before)

    def test_adjacent_groups_are_not_joined(self):
        times = [1,1.5,2,2.5,3,3.5]
        report = dict(anchors=[cue(t,.98 if t==2.5 else .85,group='pulse') for t in times],
                      groups=[dict(kind='pulse',seconds=times[:3]),dict(kind='pulse',seconds=times[3:])])
        text = explain(report,0,4,'重音')
        self.assertIn('0:03.500',text)
        self.assertNotIn('0:02.000',text)

    def test_rapid_hits_do_not_get_an_accent_or_a_hold(self):
        report = dict(anchors=[cue(t,.97,rapid=True,target=.58,sustain=.87,tags=['vocal_sustain'])
                               for t in (1.,1.08,1.16)])
        text = explain(report,1,2,'手顺怎么排')
        for word in ('80 毫秒','交替','单双押','没有键位'):
            self.assertIn(word,text)
        self.assertEqual(suggest(report,1,2),['soften'])

    def test_real_space_for_a_sustain_is_required(self):
        report = dict(anchors=[cue(2.1,.31,sustain=.84,tags=['vocal_sustain'])])
        self.assertEqual(suggest(report,2,2.8),['sustain'])
        self.assertIn('短 Hold',explain(report,2,2.8,'Touch 好吗'))
        report['anchors'].append(cue(2.25,.4))
        self.assertEqual(suggest(report,2,2.8),[])
        self.assertNotIn('短 Hold',explain(report,2,2.8,'延音'))

    def test_return_requires_repeated_shape_with_acoustic_support(self):
        report = dict(timing=dict(bpm=120), anchors=[
            cue(t+offset,value) for offset in (0.,2.)
            for t,value in ((0.,.8),(.25,.55),(.75,.65),(1.5,.95))])
        text = explain(report,0,4,'如何呼应')
        self.assertIn('0:02.000',text)
        self.assertLess(text.index('左右镜像'),text.index('180°'))
        self.assertIn('mirror',suggest(report,0,4))
        report['anchors'][5]['seconds'] += .12
        self.assertNotIn('mirror',suggest(report,0,4))
        report['anchors'] = [cue(i*.25) for i in range(16)]
        self.assertNotIn('mirror',suggest(report,0,4))
        self.assertIn('没有找到',explain(report,0,4,'ABAC'))

    def test_saved_softening_is_not_reverted_by_a_broad_suggestion(self):
        peaks = [cue(1.,.98,guidance=['soften']),cue(1.5,.9)]
        for mode,key in (('audio','landmarks'),('fit','anchors')):
            data = {'mode':mode,key:peaks}
            self.assertNotIn('accent',suggest(data,0.,2.))
            self.assertIn('0:01.500',explain(data,0.,2.,'重音'))

    def test_silence_missing_labels_and_chart_gaps(self):
        self.assertEqual(suggest({},0,1),[])
        self.assertIn('证据不足',explain({},0,1))
        self.assertIn('安静',explain(dict(rests=[[0,2]]),0,1))
        report = dict(mode='fit', anchors=[cue(2.)], landmarks=[cue(1.5)])
        self.assertIn('保留空拍',explain(report,1,2,'重音'))
        self.assertEqual(suggest(report,1,2),[])
        report['mode'] = 'audio'
        self.assertIn('音频峰值',explain(report,1,2,'手顺'))
        self.assertNotIn('mirror',suggest(report,1,2))


if __name__ == '__main__':
    unittest.main()
