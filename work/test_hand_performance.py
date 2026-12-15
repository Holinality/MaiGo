"""Real-clock movement ranking is opt-in and never rewrites chart events."""
from copy import deepcopy
import unittest

from chart_geometry_v4 import transform_row
from hand_flow import (HandFlow, HAND_FLOW_POLICY, LEGACY_POLICY, PERFORMANCE_POLICY,
                       _route_effort, contacts, route_effort)


def segment(start=0., bpm=120):
    return dict(start_seconds=start, end_seconds=start + 4., bpm=bpm)


def row(identifier, *notes):
    return dict(id=identifier, events=[dict(beat=str(beat), bpm=120, objects=keys.split('/'))
                                      for beat, keys in notes])


def performance(candidate, clock=None):
    return HandFlow(performance=True).report([clock or segment()], [candidate])['performance']


class PerformanceTests(unittest.TestCase):
    def test_carry_preview_finds_forced_jump_without_penalizing_easy_exits(self):
        flow = HandFlow(performance=True)
        first, second = segment(bpm=188), segment(start=8*60/188,bpm=188)
        first['end_seconds'] = second['start_seconds']
        held = row('held', (3,'5'), (4,'6h[4:7]'), (7,'C'))
        short = row('short', (3,'5'), (4,'6h[4:3]'), (7,'C'))
        jump = row('jump', *[(i/2,key) for i,key in enumerate('81231876')])
        rest = row('late', (5,'8'), (6,'1'))
        self.assertGreater(flow.carry_cost(0,first,held,second,[jump]),1.)
        self.assertGreater(flow.phrase_pair_cost(1,[first,second],held,jump),2.)
        self.assertEqual(flow.phrase_pair_cost(1,[first,second],short,jump),0.)
        self.assertEqual(flow.carry_cost(0,first,short,second,[jump]),0.)
        self.assertEqual(flow.carry_cost(0,first,held,second,[rest]),0.)
        self.assertEqual(flow.carry_cost(0,first,held,second,[]),0.)
        self.assertEqual(HandFlow().carry_cost(0,first,held,second,[jump]),0.)

    def test_fit_prefers_clear_exits_to_stacked_reaches_and_occupied_hands(self):
        clock = segment(bpm=188)
        flow = HandFlow(performance=True)
        easy = row('easy',(0,'1/5'),(.5,'2/6'),(1,'3/7'))
        wide = row('wide',(0,'1/5'),(.5,'3/7'),(1,'1/5'))
        busy = row('busy',(0,'1h[4:2]/5h[4:2]'),(.5,'8'),(1,'6'))
        self.assertEqual(flow.fit_peak_penalty(0,clock,easy),0.)
        self.assertGreater(flow.fit_peak_penalty(0,clock,wide),0.)
        self.assertGreater(flow.fit_peak_penalty(0,clock,busy),flow.fit_peak_penalty(0,clock,wide))
        self.assertEqual(HandFlow().fit_peak_penalty(0,clock,busy),0.)

    def test_wifi_occupies_two_hands_and_preserves_one_attack(self):
        wifi = row('wifi', (0, '1w5[4:3]'), (2, '7'))
        slide = row('line', (0, '1-5[4:3]'), (2, '7'))
        original = deepcopy(wifi)
        flow = HandFlow(performance=True)
        timeline, cost = flow.phrase(0, segment(), wifi)
        self.assertEqual([(c.begin, c.release, c.start, c.end) for c in timeline if not c.attack],
                         [(.5, 2., 'A1', 'D5'), (.5, 2., 'A1', 'D6')])
        self.assertEqual(flow.pressure(0, segment(), wifi).attacks, 2)
        self.assertGreater(cost, flow.phrase(0, segment(), slide)[1] + .75)
        report = performance(wifi)
        self.assertEqual(report['by_reason']['occupied_hand'], 1)
        self.assertEqual(report['highest_pressure'][0]['start_seconds'], 1.)
        self.assertEqual(performance(slide)['flagged_instants'], 0)
        self.assertEqual(wifi, original)

    def test_wifi_wraps_and_mirrors_tails(self):
        wifi = row(1, (0, '4w8[4:1]'))
        mirrored = transform_row(wifi, 7, True)
        flow = HandFlow(performance=True)
        original, cost = flow.phrase(0, segment(), wifi)
        reflected, mirrored_cost = flow.phrase(0, segment(), mirrored)
        self.assertEqual({c.end for c in original if not c.attack}, {'D8', 'D1'})
        self.assertEqual({c.end for c in reflected if not c.attack}, {'D1', 'D2'})
        self.assertAlmostEqual(cost, mirrored_cost)

    def test_coincident_launch_tap_shares_motion_but_hold_and_other_buttons_do_not(self):
        for key in ('1', 'A1', '1b'):
            pair = row(1, (0, '1-5[4:2]'), (1, key + '/7'))
            self.assertEqual(performance(pair)['by_reason']['excess_contacts'], 0)
        for key in ('2', '1h[4:1]', 'A1h[4:1]'):
            triple = row(1, (0, '1-5[4:2]'), (1, key + '/7'))
            self.assertEqual(performance(triple)['by_reason']['excess_contacts'], 1)
        # The same authored pair must share one hand even across a phrase seam.
        path = [row(1, (7, '1-5[4:2]')), row(2, (0, '1/7'))]
        flow = HandFlow(performance=True)
        result = flow.report([segment(), segment(4.)], path)
        self.assertEqual(result['performance']['flagged_instants'], 0)
        self.assertLess(result['maximum_join_cost'], .1)

    def test_rapid_restrike_can_alternate_unless_one_hand_is_held(self):
        free = row('free', (0, '7'), ('1/10', '7'))
        forced = row('busy', (0, '1h[4:3]/7'), ('1/10', '7'))
        self.assertEqual(performance(free)['by_reason']['rapid_restrike'], 0)
        self.assertEqual(performance(forced)['by_reason']['rapid_restrike'], 1)
        self.assertEqual(performance(forced, segment(bpm=60))['by_reason']['rapid_restrike'], 0)

    def test_recovery_uses_destination_fit_clock_and_preserves_mirror_cost(self):
        leaps = row('leap', (0, '1h[4:3]/7'), (1, '3'))
        short = dict(segment(), source_events=[dict(start='0', bpm=120), dict(start='1/8', bpm=240)])
        slow = dict(segment(), source_events=[dict(start='0', bpm=120), dict(start='3/8', bpm=240)])
        self.assertEqual(performance(leaps, short)['by_reason']['wide_reach'], 1)
        self.assertEqual(performance(leaps, short)['by_reason']['cross_hold'], 1)
        self.assertEqual(performance(leaps, slow)['by_reason']['wide_reach'], 0)
        flow = HandFlow(performance=True)
        fast_cost = flow.phrase(0, short, leaps)[1]
        self.assertGreater(fast_cost, flow.phrase(1, slow, leaps)[1] + .25)
        self.assertAlmostEqual(fast_cost, flow.phrase(0, short, transform_row(leaps, 7, True))[1])

    def test_overlapping_slide_landings_can_cross_but_pay_a_soft_cost(self):
        crossing = row('cross', (0, '8-4[4:2]/1-5[4:2]'))
        parallel = row('open', (0, '8-5[4:2]/1-4[4:2]'))
        delayed = row('late', (0, '8-4[4:2]/1-5[4:3]'))
        flow = HandFlow(performance=True)
        self.assertGreater(flow.phrase(0, segment(), crossing)[1], flow.phrase(0, segment(), parallel)[1])
        self.assertEqual(performance(crossing)['by_reason']['crossed_slide_ends'], 1)
        self.assertEqual(performance(parallel)['by_reason']['crossed_slide_ends'], 0)
        self.assertEqual(performance(delayed)['by_reason']['crossed_slide_ends'], 0)

    def test_third_hold_is_retained_and_not_masked_by_first_two_taps(self):
        triple = row('triple', (0, '7/2/1h[4:3]'), ('1/2', '8/7'))
        risks = performance(triple)['by_reason']
        self.assertEqual(risks['excess_contacts'], 1)
        self.assertEqual(risks['occupied_hand'], 1)

    def test_future_seam_uses_delayed_launch_and_reuses_history(self):
        slide = row(1, (0, '1-5[6##4:2]'))
        chord = row(2, (5, '3/7'))
        segments = [segment(), segment(4.)]
        flow = HandFlow(performance=True)
        cost = flow.seam(0, segments[0], slide, 1, segments[1], chord)
        self.assertGreater(cost, 1.)
        before = _route_effort.cache_info()
        self.assertEqual(list(flow.path_joins(segments, [slide, chord])), [(1, cost)])
        self.assertEqual(_route_effort.cache_info(), before)
        self.assertEqual(len(flow.joins), 1)
        self.assertEqual(len(flow.profiles), 2)

    def test_replacement_accounts_for_release_after_two_intervening_phrases(self):
        segments = [segment(i * 4.) for i in range(4)]
        late = row('late', (0, '1-5[12##4:2]'))
        clear = row('clear', (0, '1-5[2##4:2]'))
        path = [late, row(2, (0, '2')), row(3, (0, '2')), row(4, (1, '3/7'))]
        flow = HandFlow(performance=True)
        delta = flow.replacement_cost(segments, path, 0, clear)
        self.assertLess(delta, -2.)
        self.assertAlmostEqual(flow.replacement_cost(segments, [clear, *path[1:]], 0, late), -delta)
        self.assertEqual(path[0], late)

    def test_training_default_and_legacy_remain_separate_from_inference(self):
        wifi = row(1, (0, '1w5[4:3]'), (2, '7'))
        clock = segment()
        baseline = contacts(wifi, clock)
        self.assertEqual(len(baseline), 3)
        self.assertAlmostEqual(route_effort(baseline), .023573299433689537)
        for flow, policy in ((HandFlow(), HAND_FLOW_POLICY), (HandFlow(legacy=True), LEGACY_POLICY)):
            self.assertEqual(flow.phrase(0, clock, wifi)[0], baseline)
            report = flow.report([clock], [wifi])
            self.assertEqual(report['policy'], policy)
            self.assertNotIn('performance', report)
        inference = HandFlow(performance=True).report([clock], [wifi])
        self.assertEqual(inference['policy'], PERFORMANCE_POLICY)
        self.assertEqual(contacts(wifi, clock), baseline)
        self.assertEqual(HandFlow(performance=True).report([], [])['performance']['instants'], 0)


if __name__ == '__main__':
    unittest.main()
