"""Check the relative ranking of complete, unchanged candidate gestures."""
from copy import deepcopy
import unittest

from gesture_texture import texture_cost


def notes(keys):
    return [dict(objects=token.split('/')) for token in keys.split()]


def cost(keys, *, gap=.16, weights=None, sustain=.0, chorus=False):
    events = notes(keys)
    n = len(events)
    return texture_cost(events, tuple(i*gap for i in range(n)),
                        weights or (.2,)*n, (sustain,)*n, chorus)


class TextureTests(unittest.TestCase):
    def test_progression_mirrors_slides_and_two_hand_arcs_remain_viable(self):
        for phrase in ['7 8 1 2 3 4', '1 8 2 7 3 6 4 5', '1 2 3 4 8 7 6 5',
                       '2 3 4 3 2', '1-5[4:1] 1 2-6[4:1] 2']:
            with self.subTest(phrase=phrase):
                self.assertEqual(cost(phrase),0.)

    def test_static_runs_and_reversals_cost_more_than_developing_motion(self):
        for phrase in ['1 1 1 1 1', '1 2 1 2 1 2', '2 1 2 3 1 2 1',
                       '1/4 4/1 1/4 4/1', '5 6 5 6 5 6']:
            self.assertGreater(cost(phrase),0.,phrase)
        self.assertEqual(cost('1 2 1 2 1 2'),cost('5 6 5 6 5 6'))
        self.assertEqual(cost('1 2 1 2 1 2',gap=.7),0.)
        self.assertGreater(cost('1 2 2 2 2 2 3 4'),0.)
        self.assertGreater(cost('C C C C',sustain=1.),0.)

    def test_accent_timing_matters_and_plain_translation_buys_no_credit(self):
        levels = (1.,.2,.2,.2,.95,.2,.2,.2)
        aligned = '1b 2 3 4 5/8 6 7 8'
        late = '1 2b 3 4 5 6/1 7 8'
        plain = '1 2 3 4 5 6 7 8'
        self.assertLess(cost(aligned,weights=levels),cost(late,weights=levels))
        self.assertEqual(cost(plain,weights=levels),cost('2 3 4 5 6 7 8 1',weights=levels))
        self.assertGreater(cost(plain,weights=levels,chorus=True),cost(plain,weights=levels))
        self.assertEqual(cost(plain,chorus=True),cost(plain))
        self.assertLess(cost('1b-5[8:1]',weights=(1.,)),cost('1-5b[8:1]',weights=(1.,)))
        self.assertLess(cost('1 2 3 4',gap=.08,weights=levels[:4]),
                        cost('1 2 3 4',gap=.16,weights=levels[:4]))

    def test_touch_on_a_weak_sustained_phrase_can_form_a_clean_arc(self):
        arc = 'E7 E8 E1 E2 E3 E4'
        alternating = 'D1 D8 D2 D7 D3 D6 D4 D5'
        scattered = 'E7 E3 E6 E2 E5 E4'
        self.assertEqual(cost(arc,sustain=.9),0.)
        self.assertEqual(cost(alternating,sustain=.9,gap=.08),0.)
        self.assertGreater(cost(arc),cost(arc,sustain=.9))
        self.assertGreater(cost(scattered,sustain=.9),cost(arc,sustain=.9))
        self.assertGreater(cost('A1 B5 D1 E5 A1',sustain=.9),cost(arc,sustain=.9))
        self.assertGreater(cost('E1 E2 E3',weights=(1.,.9,1.),sustain=.9),
                           cost('E1 E2 E3',sustain=.9))

    def test_unnecessary_rapid_touch_handoff_is_more_expensive(self):
        self.assertGreater(cost('1 D5 1',gap=.13,sustain=1.),cost('1 D1 1',gap=.13,sustain=1.))
        self.assertEqual(cost('1 D5 1',gap=.4,sustain=1.),0.)
        self.assertEqual(cost('Ch[4:1]',sustain=1.),0.)
        self.assertLessEqual(cost(' '.join(['A1 E5']*48),weights=(1.,)*96,chorus=True),5.5)

    def test_variant_content_is_rechecked_and_inputs_are_immutable(self):
        events = notes('1 2 1 2 1 2')
        times = tuple(i*.16 for i in range(6))
        w = (.1,)*6
        before = deepcopy(events)
        repeated = texture_cost(events,times,w,w,False)
        self.assertEqual(events,before)
        annotated = [dict(objects=[{'text':x} for x in e['objects']]) for e in events]
        self.assertEqual(texture_cost(annotated,times,w,w,False),repeated)
        for i,e in enumerate(events):
            e['objects'][0] = str(i+1)
        self.assertLess(texture_cost(events,times,w,w,False),repeated)
        self.assertEqual(texture_cost([],(),(),(),True),0.)
        with self.assertRaises(ValueError):
            texture_cost(events,times,w[:-1],w,False)
