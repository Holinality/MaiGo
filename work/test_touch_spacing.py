from types import SimpleNamespace
import unittest

from mct_v4_core import metrics
from touch_spacing import prepare_spacing


def phrase(name, *heads):
    tokens = list(heads) + ['1'] * (8 - len(heads))
    events = [dict(beat=str(i), bpm=120, objects=head.split('/'))
              for i, head in enumerate(tokens)]
    return dict(id=name, stats=metrics(events, 8), events=events)


class TouchSpacingTests(unittest.TestCase):
    def setUp(self):
        self.segments = [dict(start_seconds=4. * i, end_seconds=4. * (i + 1), bpm=120)
                         for i in range(4)]
        self.keys = [0] * 4
        self.composer = SimpleNamespace(chart_type='dx', band=None)
        self.sparse = phrase('sparse', 'C')
        self.dense = phrase('dense', 'A1', 'A2', 'A3')
        self.targets = [self.sparse['stats']['vector']] * 4

    def prepare(self, *rows, index=1):
        choices = [(0., row) for row in rows]
        return prepare_spacing(index, self.segments, self.keys, self.targets,
                               choices, self.composer)

    def test_only_new_excess_is_charged_and_bounded(self):
        tiny = phrase('tiny', 'B1', 'B2')
        heavy = phrase('heavy', *['B1/B2'] * 8)
        cost = self.prepare(tiny, self.dense, heavy, index=3)
        self.assertEqual(cost([heavy, heavy, self.sparse]), {})
        recent = cost([self.sparse, self.sparse, tiny])
        repeated = cost([heavy, heavy, tiny])
        self.assertGreater(recent['tiny'], 0.)
        self.assertGreater(recent['dense'], recent['tiny'])
        self.assertGreater(repeated['tiny'], recent['tiny'])
        self.assertLessEqual(repeated['heavy'], 1.2)
        self.assertEqual(cost([heavy, None, tiny]), recent)

    def test_real_object_share_and_each_rounding(self):
        each = phrase('each', 'A1/A2', 'B1')
        self.assertEqual(each['stats']['vector'][4], 3 / 9)
        self.targets[1] = each['stats']['vector']
        self.assertIsNone(self.prepare(each))
        self.targets[1] = self.sparse['stats']['vector']
        self.targets[0] = self.dense['stats']['vector']
        self.assertEqual(self.prepare(each)([self.dense]), {})

    def test_single_ornament_and_touch_holds_are_exempt(self):
        chord = phrase('chord', 'A1/A2/A3')
        held = phrase('held', 'Ch[4:1]', 'B1h[4:1]', 'B2')
        self.assertEqual(held['stats']['touches'], 3)
        cost = self.prepare(held, chord, self.sparse, self.dense)
        self.assertEqual(set(cost([self.dense])), {'dense'})
        self.assertEqual(self.prepare(self.dense)([held]), {})

    def test_whole_song_family_floor_allows_catch_up(self):
        self.composer.band = {'q05': self.sparse['stats']['vector']}
        empty = phrase('empty')
        # At 1/8 the prefix owes one Touch. A two-Touch candidate catches
        # up exactly, and a three-Touch candidate still adds one excess.
        cost = self.prepare(phrase('pair', 'A1', 'A2'), self.dense, index=3)
        prefix = [empty, empty, phrase('prior', 'B1', 'B2')]
        self.assertEqual(set(cost(prefix)), {'dense'})
        self.composer.band = {'q05': self.dense['stats']['vector']}
        self.assertIsNone(self.prepare(self.dense))

    def test_rests_depend_on_actual_fit_and_locked_clocks(self):
        self.segments[1]['when_beats'] = tuple(range(2, 10))
        self.assertEqual(self.prepare(self.dense)([self.dense]), {})
        self.segments[1].pop('when_beats')
        self.segments[0]['source_events'] = [dict(start=f'{i}/3') for i in range(8)]
        self.assertEqual(self.prepare(self.dense)([self.dense]), {})
        self.segments[0]['source_events'] = [dict(start=f'{i}/2') for i in range(8)]
        self.assertGreater(self.prepare(self.dense)([self.dense])['dense'], 0.)

    def test_no_section_data_silence_and_legacy_composers_are_neutral(self):
        self.assertIsNone(self.prepare(self.dense, index=0))
        self.keys[0:2] = [None, None]
        self.assertIsNone(self.prepare(self.dense))
        self.keys[1] = 0
        self.keys[0] = 1
        self.assertIsNone(self.prepare(self.dense))
        self.keys[0] = 0
        self.segments[0]['silence'] = True
        self.assertIsNone(self.prepare(self.dense))
        self.segments[0]['silence'] = False
        self.targets[0] = None
        self.assertIsNone(self.prepare(self.dense))
        self.targets[0] = self.sparse['stats']['vector']
        self.assertIsNone(self.prepare({'id': 'legacy'}))
        for composer in (SimpleNamespace(), SimpleNamespace(chart_type='standard')):
            self.composer = composer
            self.assertIsNone(self.prepare(self.dense))

    def test_shared_prefix_is_scanned_only_once(self):
        class Once(list):
            calls = 0

            def __iter__(self):
                self.calls += 1
                return super().__iter__()

        prior = phrase('prior', 'D1', 'D2')
        prior['events'] = Once(prior['events'])
        cost = self.prepare(self.dense)
        self.assertEqual(cost([prior]), cost([prior]))
        self.assertEqual(prior['events'].calls, 1)


if __name__ == '__main__':
    unittest.main()
