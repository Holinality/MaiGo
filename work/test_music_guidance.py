"""Local-only checks for guidance edits and explicit atomic saves."""
from copy import deepcopy
import json
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from music_guidance import edit_guidance, load_guidance, save_guidance


def span(start, end, intent='accent'):
    return dict(start=start, end=end, intent=intent)


class GuidanceTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / 'edits'
        self.digest = 'ab01' * 16

    def load(self, digest=None):
        return load_guidance(self.digest if digest is None else digest, root=self.root)

    def save(self, items):
        return save_guidance(self.digest, items, root=self.root)

    def test_strength_override_splits_and_can_restore_the_original_span(self):
        original = [span(75.2, 76.1), span(75.4, 76.2, 'no_touch')]
        untouched = deepcopy(original)
        changed = edit_guidance(original, 75.5, 75.9, 'soften')
        self.assertEqual(changed, [span(75.2, 75.5), span(75.4, 76.2, 'no_touch'),
                                   span(75.5, 75.9, 'soften'), span(75.9, 76.1)])
        self.assertEqual(edit_guidance(changed, 75.5, 75.9, 'accent'), original)
        changed[1]['start'] = 0.
        self.assertEqual(original, untouched)

    def test_layer_merging_and_clear_preserve_half_open_boundaries(self):
        items = [span(0, 4), span(1, 3, 'sustain'), span(2, 4, 'mirror'), span(4, 5, 'soften')]
        items = edit_guidance(items, 0, 2, 'no_touch')
        items = edit_guidance(items, 2, 4, 'no_touch')
        self.assertIn(span(0, 4, 'no_touch'), items)
        remaining = edit_guidance(items, 1, 3, 'clear')
        self.assertEqual(remaining, [span(0, 1), span(0, 1, 'no_touch'), span(3, 4),
                                     span(3, 4, 'mirror'), span(3, 4, 'no_touch'),
                                     span(4, 5, 'soften')])
        self.assertEqual(edit_guidance(remaining, 0, 5, 'clear'), [])

    def test_repeated_edits_match_an_independent_per_second_reference(self):
        rng = random.Random(188)
        expected = [set() for _ in range(10)]
        items = []
        for _ in range(125):
            left, right = sorted(rng.sample(range(11), 2))
            intent = rng.choice(('accent', 'soften', 'mirror', 'no_touch', 'sustain', 'clear'))
            items = edit_guidance(items, left, right, intent)
            self.assertEqual(edit_guidance(items, left, right, intent), items)
            for cell in expected[left:right]:
                if intent == 'clear':
                    cell.clear()
                else:
                    if intent in ('accent', 'soften'):
                        cell.difference_update(('accent', 'soften'))
                    cell.add(intent)
            actual = [{x['intent'] for x in items if x['start'] <= i < x['end']} for i in range(10)]
            self.assertEqual(actual, expected)

    def test_read_and_edit_do_not_write_and_only_the_selected_track_is_saved(self):
        self.assertEqual(self.load(), [])
        items = edit_guidance([], 75.2, 76.1, 'accent')
        self.assertFalse(self.root.exists())
        self.assertEqual(self.save(items + items), items)
        self.assertEqual(self.load(self.digest.upper()), items)
        self.assertEqual(self.load('3' * 64), [])
        self.assertEqual(len(list(self.root.iterdir())), 1)
        self.save([])
        self.assertEqual(self.load(), [])

    def test_reject_invalid_times_including_bool_and_overflow(self):
        for left, right in ((-1, 2), (4, 4), (3, 1), (0, math.inf), (math.nan, 2),
                            (1, math.nan), (0, 10**400), (True, 5), (0, '3'), (None, 5)):
            with self.subTest(left=left, right=right):
                with self.assertRaises(ValueError):
                    edit_guidance([], left, right, 'clear')
                with self.assertRaises(ValueError):
                    self.save([span(left, right)])
        self.assertFalse(self.root.exists())

    def test_invalid_schema_or_conflicting_file_cannot_silently_overwrite_valid_edits(self):
        original = [span(1, 3)]
        self.save(original)
        for bad in ({}, [None], [{}], [span(1, 2, 'clear')], [span(1, 2, [])],
                    [dict(span(1, 2), extra=3)], [span(1, 2), span(1.9, 3, 'soften')]):
            with self.assertRaises(ValueError):
                self.save(bad)
            self.assertEqual(self.load(), original)
        path = self.root / (self.digest + '.json')
        text = json.dumps([span(1, 2, 'invalid')])
        path.write_text(text, encoding='utf-8')
        with self.assertRaises(ValueError):
            self.load()
        self.assertEqual(path.read_text(encoding='utf-8'), text)

    def test_only_hex_digests_are_accepted(self):
        for digest in ('', False, Path('elsewhere.json'), '../' + 'a'*61, 'f'*63,
                       'G'*64, self.digest+'\n', self.digest+'.json', 'C:\\file.json'):
            with self.assertRaises(ValueError):
                self.load(digest)
            with self.assertRaises(ValueError):
                save_guidance(digest, [], root=self.root)
        self.assertFalse(self.root.exists())

    def test_failed_atomic_replace_keeps_previous_file_and_cleans_up(self):
        self.save([span(1, 2)])
        with patch('music_guidance.os.replace', side_effect=OSError('disk busy')):
            with self.assertRaises(OSError):
                self.save([])
        self.assertEqual(self.load(), [span(1, 2)])
        self.assertEqual(len(list(self.root.iterdir())), 1)


if __name__ == '__main__':
    unittest.main()
