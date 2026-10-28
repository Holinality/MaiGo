import unittest
from mct_v4_view import view


class ViewTests(unittest.TestCase):
    def test_epoch_and_batch_progress_are_distinct(self):
        result=view(dict(stage='train',state='running',epoch=3,epochs=15,batch=5,batches=10,elapsed_seconds=150),{})
        self.assertAlmostEqual(result['batch'],.5)
        self.assertAlmostEqual(result['total'],2.5/15)

    def test_unknown_speed_not_invented(self):
        metrics={r['label']:r['value'] for r in view({}, {})['metrics']}
        self.assertEqual(metrics['训练速度'],'—')
        self.assertEqual(metrics['预计剩余'],'—')

    def test_paused_has_no_running_eta(self):
        result=view(dict(stage='train',state='paused',epoch=1,epochs=2,batch=1,batches=2,elapsed_seconds=60),{})
        self.assertEqual(next(r['value'] for r in result['metrics'] if r['label']=='预计剩余'),'—')
