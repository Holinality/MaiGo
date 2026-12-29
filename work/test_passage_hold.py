"""Three contacts suffice to expose a Hold crossover at a phrase boundary."""
import unittest

from hand_flow import HandFlow, _performance_report
from passage_search import handoff_cost, held_context


def phrase(*hits):
    return dict(id=str(hits), events=[
        dict(beat=str(beat), bpm=192, objects=[token]) for beat, token in hits])


class PassageHoldTests(unittest.TestCase):
    def setUp(self):
        self.cut = 2.5  # Eight beats at 192 BPM.
        self.segments = [dict(start_seconds=i*self.cut, end_seconds=(i+1)*self.cut, bpm=192)
                         for i in range(2)]
        self.flow = HandFlow(performance=True)

    def context(self, hold, other):
        path = [phrase((2, hold), (3, other))]
        carried, _ = self.flow.frontier(self.segments, path, 1)
        return carried, held_context(self.segments, path, 1, self.flow, carried)

    def incoming(self, pad, beat=0):
        return self.flow.phrase(1, self.segments[1], phrase((beat, pad)))[0]

    def test_prior_tap_reveals_which_arm_is_still_occupied(self):
        for hold, other, risky, clear in (('4h[4:8]', '5', '2', '7'),
                                          ('5h[4:8]', '4', '7', '2')):
            with self.subTest(hold=hold):
                carried, history = self.context(hold, other)
                opening = self.incoming(risky)
                # The normal frontier drops the tap made by the free hand.
                self.assertEqual([c.start for c in carried], [hold[0]])
                self.assertEqual([c.start for c in history], [hold[0], other])
                self.assertEqual(_performance_report(history)['flagged_instants'], 0)
                self.assertEqual(_performance_report(opening)['flagged_instants'], 0)
                joined = _performance_report(history + opening)
                self.assertEqual(joined['by_reason']['cross_hold'], 1)
                self.assertEqual(joined['highest_pressure'][0]['start_seconds'], self.cut)
                self.assertEqual(handoff_cost(carried, opening, self.cut), 0.)
                self.assertGreater(handoff_cost(history, opening, self.cut), 0.)
                self.assertEqual(handoff_cost(history, self.incoming(clear), self.cut), 0.)

    def test_hold_released_before_or_at_the_cut_adds_no_cost(self):
        for token in ('4h[4:5]', '4h[4:6]', '4'):
            with self.subTest(token=token):
                _, history = self.context(token, '5')
                self.assertEqual(handoff_cost(history, self.incoming('2'), self.cut), 0.)

    def test_opening_at_or_after_release_does_not_charge_for_the_previous_hold(self):
        _, history = self.context('4h[4:8]', '5')
        for beat in (2, 3):
            self.assertEqual(handoff_cost(history, self.incoming('2', beat), self.cut), 0.)


if __name__ == '__main__':
    unittest.main()
