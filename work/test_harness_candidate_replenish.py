"""Witness that render failures cannot consume the whole shortlist."""
import unittest

from planning_harness import PlanningExhausted, PlanningHarness


class CandidateReplenishTests(unittest.TestCase):
    def make_harness(self, invalid):
        class Checker:
            def __init__(self):
                self.calls = []

            def check_many(self, requests):
                self.calls.append(requests)
                return [dict(passed=True, dynamic_evaluated=True) for _ in requests]

        checker = Checker()
        rendered = []

        def render(path):
            identity = path[0]['id']
            rendered.append(identity)
            if identity in invalid:
                raise ValueError('Unsupported mapped phrase seam')
            return str(identity)

        harness = PlanningHarness(checker, render, lambda *args: dict(passed=True))
        states = [(index, [dict(id=index, events=[])], None, None) for index in range(4)]
        return harness, checker, rendered, states

    def test_entire_first_render_batch_replenishes_from_remaining(self):
        harness, checker, rendered, states = self.make_harness({0, 1})
        result = harness.prune(states, lambda rows, width: rows[:width], width=2)
        self.assertEqual(result, states[2:])
        self.assertEqual(rendered, [0, 1, 2, 3])
        self.assertEqual(harness.prefix_rejected, 2)
        self.assertEqual(harness.render_rejections, 2)
        self.assertEqual(checker.calls, [[], [('2', 'static', None), ('3', 'static', None)]])

    def test_partial_render_failures_replenish_without_losing_accepted(self):
        harness, checker, rendered, states = self.make_harness({0, 2})
        result = harness.prune(states, lambda rows, width: rows[:width], width=2)
        self.assertEqual(result, [states[1], states[3]])
        self.assertEqual(rendered, [0, 1, 2, 3])
        self.assertEqual(harness.prefix_rejected, 2)
        self.assertEqual(checker.calls, [[('1', 'static', None)], [('3', 'static', None)]])

    def test_all_unrenderable_states_fail_closed_after_finite_batches(self):
        harness, checker, rendered, states = self.make_harness({0, 1, 2, 3})
        with self.assertRaises(PlanningExhausted):
            harness.prune(states, lambda rows, width: rows[:width], width=2)
        self.assertEqual(rendered, [0, 1, 2, 3])
        self.assertEqual(harness.prefix_rejected, 4)
        self.assertEqual(checker.calls, [[], []])


if __name__ == '__main__':
    unittest.main()
