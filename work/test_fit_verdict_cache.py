from pathlib import Path
import json,tempfile,unittest
from fit_verdict_cache import FitVerdictCache

class FitCacheTest(unittest.TestCase):
    def test_content_and_policy_are_both_bound(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);engine=root/'engine';engine.mkdir();rule=engine/'judge.py';rule.write_text('version=1')
            cfg=root/'checker.json';cfg.write_text(json.dumps(dict(engine=str(engine),python='python')))
            db=root/'cache.sqlite'
            c=FitVerdictCache(cfg,db)
            self.assertIsNone(c.get('1,'));c.put('1,',True);c.put('2,',False);c.flush()
            self.assertTrue(c.get('1,'));self.assertFalse(c.get('2,'));self.assertIsNone(c.get('1b,'));c.close()
            rule.write_text('version=2')
            c=FitVerdictCache(cfg,db);self.assertIsNone(c.get('1,'));c.close()

if __name__=='__main__':unittest.main()
