"""Batch auditing retains a bounded engine search path and real verdicts."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from audit_maimuridx import audit


class AuditImportPathTests(unittest.TestCase):
    def test_repeated_real_audits_insert_engine_once(self):
        config = Path(os.environ.get('MCT_CHECKER_CONFIG', Path(__file__).with_name('muri-checker.json')))
        if not config.is_file():
            self.skipTest('Independent checker configuration is unavailable')
        engine = Path(json.loads(config.read_text(encoding='utf-8'))['engine'])
        if not (engine/'judge.py').is_file():
            self.skipTest('Independent checker is unavailable')
        engine_path = str(engine.resolve())
        original = sys.path[:]
        self.addCleanup(lambda: sys.path.__setitem__(slice(None), original))
        sys.path[:] = [entry for entry in sys.path if entry != engine_path]
        initial = sys.path[:]
        with TemporaryDirectory() as directory:
            chart = Path(directory)/'maidata.txt'
            chart.write_text('&inote_5=(120){4}1,3,5,7,E\n', encoding='utf-8')
            for index in range(5):
                result = audit(chart, engine, 5, initialize_tables=index == 0)
                self.assertTrue(result['passed'])
                self.assertEqual((result['static_count'], result['dynamic_count']), (0, 0))
                self.assertEqual(sys.path, [engine_path, *initial])


if __name__ == '__main__':
    unittest.main()
