import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
import checkpoint_store as store


class CheckpointTests(unittest.TestCase):
    def test_decoder_ranking_requires_matching_validated_checkpoint_and_positive_evidence(self):
        from context_objective_version import HAND_REACH_OBJECTIVE
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'epoch.pt'
            path.write_bytes(b'fixture')
            ck=dict(updates=12,objective_version=HAND_REACH_OBJECTIVE,pending_validation=dict(epoch=4))
            base=dict(file=path.name,complete=True,size=7,updates=12,validated_epoch=4,
                      objective_version=HAND_REACH_OBJECTIVE)
            def measured(wins=33,loss=.81,**overrides):
                state=dict(hand_reach=dict(wins=wins,pairs=60,windows=6,loss=loss))
                path.with_suffix('.json').write_text(json.dumps(dict(base,validation_state=state,**overrides)))
                return store.hand_reach_validation(path,ck)
            self.assertEqual(store.hand_reach_validation(path,ck),{})
            self.assertTrue(measured()['enabled'])
            self.assertFalse(measured(wins=30)['enabled'])
            self.assertFalse(measured(loss=.9)['enabled'])
            self.assertEqual(measured(validated_epoch=3),{})
            self.assertEqual(measured(loss=float('nan')),{})

    def test_legacy_resume_cannot_see_future_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            path=folder/'old.pt'
            rows=[dict(epoch=e,best_epoch=1 if e<4 else 4,best_validation_loss=.7 if e<4 else .2,
                       bad_validation_epochs=e-1 if e<4 else 0) for e in range(1,5)]
            (folder/'history.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows), encoding='utf-8')
            (folder/'best.json').write_text(json.dumps(dict(selection_score=.2,best_epoch=4)),encoding='utf-8')
            info=store.validation_for_resume(dict(next_epoch=3,next_batch=2),path)[-1]
            self.assertEqual((info['best_epoch'],info['best_validation_loss'],info['bad_validation_epochs']),(1,.7,1))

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


if __name__=='__main__':unittest.main()
