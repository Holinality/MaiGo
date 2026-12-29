"""Local peak/response ranking on synthetic, unchanged attack clocks."""
from copy import deepcopy
import unittest

from gesture_texture import accent_contrast, texture_cost
from test_music_arrangement import phrase, plan_for, timeline


def inputs(keys, weights=(.95, .2, .2, .2), times=None, sustains=None):
    events = [dict(objects=token.split('/')) for token in keys.split()]
    return (events, times or tuple(i*.16 for i in range(len(events))),
            weights, sustains or (.0,)*len(events))


class AccentContrastTests(unittest.TestCase):
    def test_loud_neighbour_cannot_hide_behind_unrelated_quiet_attack(self):
        # Same peak, global range, number of EACHes and head powers.
        relieved = inputs('1/8 2 3/6 4')
        crowded = inputs('1/8 2/7 3 4')
        self.assertLess(texture_cost(*relieved, False), texture_cost(*crowded, False))
        for notes in ('1/8 2/7 3/6 4/5', '1b 2b 3b 4b'):
            self.assertGreater(texture_cost(*inputs(notes), True), texture_cost(*relieved, True))
        self.assertGreater(texture_cost(*crowded, True), texture_cost(*crowded, False))

    def test_syncopated_peak_compares_both_neighbours_on_destination_clock(self):
        args = inputs('1 2/7 3 4', (.2, .92, .2, .2), times=(11., 11.16, 11.32, 11.48))
        before = deepcopy(args)
        evidence = accent_contrast(*args)
        self.assertEqual([e['peak_seconds'] for e in evidence], [11.16, 11.16])
        self.assertEqual([e['response_seconds'] for e in evidence], [11., 11.32])
        self.assertTrue(all(e['shortfall'] == 0. for e in evidence))
        self.assertEqual(texture_cost(*args, True), 0.)
        self.assertEqual(args, before)
        args[0][0]['objects'] = [dict(text='1b')]
        revised = accent_contrast(*args)
        self.assertGreater(revised[0]['shortfall'], 0.)
        self.assertEqual(revised[1], evidence[1])
        self.assertGreater(texture_cost(*args, True), 0.)

    def test_no_new_pressure_on_fast_runs_sustain_rests_or_unclear_evidence(self):
        for times in ((0., .08, .24, .40), (0., .16, .24, .40), (0., .6, .76, .92)):
            self.assertEqual(accent_contrast(*inputs('1 2 3 4', times=times)), [])
        for sustain in ((.62, 0., 0., 0.), (0., .9, 0., 0.)):
            self.assertEqual(accent_contrast(*inputs('1 2 3 4', sustains=sustain)), [])
        for weights in ((0.,)*4, (.94,)*4, (.73, .2, .2, .2), (.89, .58, .25, .25)):
            self.assertEqual(accent_contrast(*inputs('1 2 3 4', weights)), [])
        self.assertEqual(texture_cost(*inputs('1 2 3 4', (.2,)*4), True), 0.)
        self.assertEqual(accent_contrast([], (), (), ()), [])

    def test_unaccented_long_cadence_and_plain_tap_can_resolve_a_peak(self):
        def report(last):
            return accent_contrast(*inputs('1/8 '+last, (.95, .18)))[0]
        for ending in ('2', '2h[4:1]', '2-6[4:1]', '2-6b[4:1]'):
            self.assertEqual(report(ending)['shortfall'], 0.)
        for ending in ('2b', '2/7', '2b-6[4:1]'):
            self.assertGreater(report(ending)['shortfall'], 0.)
        plain = accent_contrast(*inputs('1 2', (.95, .18)))[0]
        touch = accent_contrast(*inputs('1 C', (.95, .18)))[0]
        self.assertEqual(plain['shortfall'], touch['shortfall'])

    def test_fit_locked_and_free_plans_do_not_change_the_chart(self):
        beats = ('0', '1/3', '2/3', '1')
        clear = phrase('1/8 2 3/6 4', beats)
        crowded = phrase('1/8 2/7 3 4', beats)
        originals = deepcopy((clear, crowded))
        # These quieter transients still stand clear of the sustained bed.
        sound = timeline(((100, .96), (116, .42), (132, .42), (148, .42)))
        fit = plan_for(sound)
        fit.segments[0]['source_events'] = [dict(start=t) for t in ('1', '1.16', '1.32', '1.48')]
        fit.bind_clocks()
        for plan in (plan_for(sound), plan_for(sound, beats), fit):
            self.assertLess(plan.cost(0, clear), plan.cost(0, crowded))
            self.assertEqual((clear, crowded), originals)


if __name__ == '__main__':
    unittest.main()
