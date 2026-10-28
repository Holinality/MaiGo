import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from quality_gate import publish_candidate

CONFIG=Path(__file__).with_name('muri-checker.json')

class V3QualityGateTests(unittest.TestCase):
    def test_illegal_syntax_never_launches_detector_or_publishes(self):
        for note in ('1^1[4:1]','1$','2w5[4:1]'):
            with tempfile.TemporaryDirectory() as directory,patch('quality_gate.subprocess.run') as run:
                output=Path(directory)/'maidata.txt'
                result=publish_candidate('&inote_5=(120){4}'+note+',E',output,5,CONFIG)
                self.assertFalse(result['passed']);self.assertFalse(output.exists());run.assert_not_called()

    def test_normalization_and_per_difficulty_offset(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'maidata.txt'
            result=publish_candidate('&wholebpm=180\n&first=8\n&first_5=0.25\n&inote_5={4}1h,,,,2,,,,E',output,5,CONFIG)
            self.assertTrue(result['passed'],result)
            self.assertIn('1h[384:1]',output.read_text(encoding='utf-8'))
            report=json.loads(output.with_suffix('.validation.json').read_text(encoding='utf-8'))
            self.assertEqual(report['first_seconds'],.25)
            self.assertEqual(len(report['sha256']),64)

    def test_multihand_overlap_is_blocked(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)/'maidata.txt'
            result=publish_candidate('&inote_5=(120){4}1h[1:1]/3h[1:1]/5h[1:1],,,,E',output,5,CONFIG)
            self.assertFalse(result['passed']);self.assertEqual(result['playability'],'rejected')
            self.assertFalse(output.exists())
            self.assertGreater(result['dynamic_count'],0)

if __name__=='__main__':unittest.main()
