import unittest
from fractions import Fraction

import torch

from chart_geometry_v4 import augment_item
from chart_schema_v3 import ALPHABET, parse_chart, training_windows
from mct_harness.static_masks import StaticMaskKernel
from musical_model import constraint_loss
from training_fixed_clock import _kernel, annotate


class FixedClockTrainingTests(unittest.TestCase):
    def test_standalone_worker_requires_installed_checker(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import training_fixed_clock as clock
        with TemporaryDirectory() as tmp, patch.object(clock, '__file__', str(Path(tmp)/'training_fixed_clock.py')), \
                patch.object(clock, 'NativeStateKernel') as ctor:
            with self.assertRaisesRegex(FileNotFoundError,'fetch_checker'):
                clock._kernel.__wrapped__()
            engine = Path(tmp)/'checker'
            engine.mkdir()
            (engine/'UPSTREAM.json').write_text('{}')
            (engine/'judge.py').touch()
            clock._kernel.__wrapped__()
            ctor.assert_called_once_with(engine, difficulty=5)

    def test_slide_from_earlier_window_supervises_fixed_attack(self):
        body = '(120){16}1-5[4:1]' + ',' * 9 + '3,E'
        cells = parse_chart('&inote_5=' + body, 5)
        rows = list(training_windows(cells, seconds=Fraction(1, 2)))
        for row in rows:
            row['forbidden_tokens'] = []
        added, skipped = annotate(cells, rows)
        self.assertEqual(skipped, 0)
        self.assertGreater(added, 0)
        row = rows[-1]
        self.assertGreater(Fraction(row['start']), 0)
        actual = {ALPHABET[token - 3] for _, token in row['forbidden_tokens']}
        kernel = _kernel()
        masks = StaticMaskKernel()
        from mct_harness.static_masks import compile_static
        packets = [compile_static(kernel.parser.parse_simai_chart(body.replace('3,E', f'{key},E')), kernel.core)
                   for key in '12345678']
        expected = {key for key, verdict in zip('12345678', masks.evaluate(packets))
                    if set(verdict['static_types']) & {'TapOnSlide', 'SlideHeadTap'}}
        self.assertEqual(actual, expected)
        self.assertNotIn('3', actual)
        for pos, token in row['forbidden_tokens']:
            self.assertEqual(ALPHABET[row['tokens'][pos] - 3], '3')
            self.assertNotEqual(row['tokens'][pos], token)

        augmented = augment_item(dict(row, prior_phrase=[], reference_phrase=[]), 2, True)
        self.assertEqual(len(augmented['forbidden_tokens']), added)
        self.assertTrue(all(augmented['tokens'][p] != t for p, t in augmented['forbidden_tokens']))
        logits = torch.zeros(1, len(row['tokens']), len(ALPHABET) + 3, requires_grad=True)
        forbidden = torch.zeros_like(logits, dtype=torch.bool)
        for pos, token in row['forbidden_tokens']:
            forbidden[0, pos, token] = True
        constraint_loss(logits, forbidden).backward()
        self.assertTrue((logits.grad[forbidden] > 0).all())
