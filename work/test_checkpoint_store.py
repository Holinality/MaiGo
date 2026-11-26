import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
import checkpoint_store as store


class CheckpointTests(unittest.TestCase):
    def test_resume_sampler_matches_original_order_without_loading_skipped(self):
        from torch.utils.data import DataLoader,RandomSampler,BatchSampler
        from resume_sampler import SkipBatches
        data=list(range(23))
        full=list(DataLoader(data,batch_size=3,shuffle=True,generator=torch.Generator().manual_seed(42)))
        generator=torch.Generator().manual_seed(42)
        loader=DataLoader(data,batch_sampler=SkipBatches(BatchSampler(RandomSampler(data,generator=generator),3,False),4),generator=generator)
        remaining=list(loader)
        self.assertEqual([x.tolist() for x in remaining],[x.tolist() for x in full[4:]])

    def value(self, step):
        return dict(updates=step,next_epoch=1,next_batch=step,model={'w':torch.ones(2)},schema='test')

    def test_retry_and_retention_preserve_legacy(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);legacy=folder/'latest.pt';legacy.write_bytes(b'old')
            real=store.os.replace;calls=[]
            def busy_once(source,target):
                if str(source).endswith('.partial') and not calls:
                    calls.append(1);raise PermissionError('injected Windows reader lock')
                return real(source,target)
            with patch.object(store.os,'replace',side_effect=busy_once):
                store.save(self.value(1),folder)
            for step in range(2,6):store.save(self.value(step),folder)
            self.assertEqual(len(store.records(folder)),3)
            self.assertEqual(legacy.read_bytes(),b'old')
            self.assertEqual(torch.load(store.latest(folder),weights_only=False)['updates'],5)

    def test_failed_write_keeps_previous(self):
        with tempfile.TemporaryDirectory() as d:
            saved=store.save(self.value(1),d)
            with patch('torch.save',side_effect=OSError('disk full')):
                with self.assertRaises(OSError):store.save(self.value(2),d)
            self.assertEqual(store.latest(d),saved)
            self.assertEqual(len(store.records(d)),1)

    def test_permanent_lock_keeps_previous(self):
        with tempfile.TemporaryDirectory() as d:
            saved=store.save(self.value(1),d)
            with patch.object(store.os,'replace',side_effect=PermissionError('locked')),patch.object(store.time,'sleep'):
                with self.assertRaises(PermissionError):store.save(self.value(2),d)
            self.assertEqual(store.latest(d),saved)

    def test_best_snapshot_survives_retention(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            saved=store.save(self.value(1),folder)
            store.mark_best(folder,saved,.42,1)
            for step in range(2,8):
                store.save(self.value(step),folder)
            records=store.records(folder)
            self.assertEqual(len(records),4)
            self.assertIn(saved,{Path(item['path']) for item in records})
            best=store.best(folder)
            self.assertEqual(Path(best['checkpoint']),saved)
            self.assertEqual(best['selection_score'],.42)
            self.assertTrue(next(item for item in records if Path(item['path'])==saved)['is_best'])


if __name__=='__main__':unittest.main()
