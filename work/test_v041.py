import unittest
from types import SimpleNamespace
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import numpy as np
import torch
from strict_policy_v041 import apply_policy
from difficulty_v041 import strain,within
from context_training_loss import section_contrast_loss,semantic_role_contrast_loss


class V041Tests(unittest.TestCase):
    def test_v4_save_does_not_turn_empty_cache_into_project_root(self):
        import mct_v4_dashboard as dashboard
        import v3_dashboard
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'charts';source.mkdir()
            old=dict(source=str(source),cache='')
            with patch.object(dashboard,'SETTINGS',root/'v4.json'),\
                 patch.object(dashboard,'process',return_value=None),\
                 patch.object(v3_dashboard,'status',return_value={'config':old}):
                self.assertTrue(dashboard.action('save',{'source':str(source),'cache':'','max_tokens':1152,'window_seconds':7})['ok'])
                saved=json.loads((root/'v4.json').read_text(encoding='utf-8'))
                self.assertEqual(saved['cache'],'')
                self.assertEqual((saved['max_tokens'],saved['window_seconds']),(1152,7))
                with self.assertRaisesRegex(ValueError,'官谱目录'):
                    dashboard.action('save',{'source':'','cache':''})
                for key,value in (('max_tokens',4097),('window_seconds',1),('window_seconds',7.5),('max_tokens',None)):
                    with self.subTest(key=key,value=value), self.assertRaisesRegex(ValueError,key):
                        dashboard.action('save',{key:value})

    def test_dashboard_distinguishes_legacy_and_semantic_cache(self):
        import mct_v4_dashboard as dashboard
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);cache=root/'cache';cache.mkdir();source=root/'charts';source.mkdir()
            (cache/'schema.json').write_text(json.dumps(dict(complete=True,source=str(source))),encoding='utf-8')
            self.assertFalse(dashboard.semantic_cache_state(cache,source)['semantic_cache_ready'])
            (cache/'index.jsonl').touch()
            (cache/'schema.json').write_text(json.dumps(dict(complete=True,source=str(source),
                semantic_structure=dashboard.SEMANTIC_ANALYZER,max_tokens=1408,window_seconds=9)),encoding='utf-8')
            state=dashboard.semantic_cache_state(cache,source)
            self.assertTrue(state['semantic_cache_ready'])
            self.assertEqual(state['cache_slice_settings'],{'max_tokens':1408,'window_seconds':9})

    def test_one_click_transformer_allocates_new_cache_and_new_operation(self):
        import mct_v4_dashboard as dashboard
        import v3_dashboard
        from context_objective_version import OBJECTIVE_VERSION
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);base=root/'output';base.mkdir();source=root/'charts';source.mkdir()
            audit=base/'catalog-test'/'audit.json';audit.parent.mkdir();audit.write_text('{}',encoding='utf-8')
            old=dict(source=str(source),cache='',batch_size=4,gradient_accumulation=8,
                     num_workers=2,compile=False,max_tokens=2048,window_seconds=12)
            fake=SimpleNamespace(pid=99)
            process=SimpleNamespace(create_time=lambda:123.0)
            with patch.object(dashboard,'ROOT',root),patch.object(dashboard,'BASE',base),\
                 patch.object(dashboard,'RECORD',base/'active.json'),patch.object(dashboard,'SETTINGS',root/'v4.json'),\
                 patch.object(v3_dashboard,'SETTINGS',root/'v3.json'),patch.object(v3_dashboard,'status',return_value={'config':old}),\
                 patch.object(dashboard.subprocess,'Popen',return_value=fake),patch.object(dashboard.psutil,'Process',return_value=process),\
                 patch.object(dashboard,'audit_training_source',return_value={'charts':[{'chart':str(source/'maidata.txt'),'status':'weak'}]}):
                result=dashboard.action('transformer-both',dict(source=str(source),cache='',max_tokens=1152,window_seconds=7))
            job=json.loads((Path(result['folder'])/'config.json').read_text(encoding='utf-8'))
            self.assertEqual(job['operation'],'transformer-both')
            self.assertEqual(job['architecture'],dashboard.TRANSFORMER_SCHEMA)
            self.assertEqual(job['objective_version'],OBJECTIVE_VERSION)
            self.assertEqual((job['max_tokens'],job['window_seconds']),(1152,7))
            self.assertNotIn('audit_samples',job)
            self.assertTrue(job['cache'].endswith('-mct060-mert'))
            self.assertIn('cache-syntax-v3',job['cache'])
            # V3 must not accidentally consume 0.4.3's 112-wide bar cache.
            v3_saved=json.loads((root/'v3.json').read_text(encoding='utf-8'))
            self.assertEqual(v3_saved['cache'],'')
            self.assertEqual((v3_saved['max_tokens'],v3_saved['window_seconds']),(2048,12))

    def test_worker_chains_semantic_cache_validation_before_training(self):
        import mct_v4_dashboard as dashboard
        import mct_v4_worker
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);job=root/'job';job.mkdir();source=root/'charts';source.mkdir();cache=root/'cache'
            audit=job/'source-audit.json';audit.write_text(json.dumps({'charts':[{'chart':str(source/'maidata.txt')}]}),encoding='utf-8')
            config=dict(operation='transformer-both',bank='',source=str(source),cache=str(cache),catalog_audit=str(audit),
                        architecture=dashboard.TRANSFORMER_SCHEMA,max_tokens=1152,window_seconds=7,hours=0)
            (job/'config.json').write_text(json.dumps(config),encoding='utf-8')
            calls=[]
            def build(source_arg,cache_arg,**kwargs):
                self.assertEqual((kwargs['max_tokens'],kwargs['window_seconds']),(1152,7))
                from test_mert_cache_audit import make_cache
                calls.append('cache');make_cache(cache_arg,source_arg)
            def train(config_arg,cache_arg,folder_arg,report_arg,*,cache_audit):
                self.assertEqual(cache_audit['windows'],2)
                self.assertTrue((cache_arg/'index.jsonl').is_file());calls.append('train')
            with patch.object(dashboard,'RECORD',root/'active.json'),patch('sys.argv',['worker','--job',str(job)]),\
                 patch.object(dashboard,'SETTINGS',root/'v4.json'),\
                 patch('train_syntax_v3.build_cache',side_effect=build),patch('v3_worker.train',side_effect=train),\
                 patch('checkpoint_store.latest',return_value=None):
                mct_v4_worker.main()
            self.assertEqual(calls,['cache','train'])
            self.assertEqual(json.loads((job/'result.json').read_text(encoding='utf-8'))['state'],'complete')

    def test_cache_reuse_records_existing_slice_recipe_without_changing_next_rebuild(self):
        import mct_v4_dashboard as dashboard
        import v3_dashboard
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            base=root/'output'
            audit=base/'catalog-test'/'audit.json'
            audit.parent.mkdir(parents=True)
            audit.write_text('{}',encoding='utf-8')
            source=root/'charts'
            source.mkdir()
            cache=root/'valid-cache'
            cache.mkdir()
            old=dict(source=str(source),cache='',max_tokens=2048,window_seconds=12)
            cached=dict(semantic_cache_ready=True,cache_slice_settings={'max_tokens':1536,'window_seconds':10})
            with patch.object(dashboard,'ROOT',root),patch.object(dashboard,'BASE',base),\
                 patch.object(dashboard,'RECORD',base/'active.json'),patch.object(dashboard,'SETTINGS',root/'v4.json'),\
                 patch.object(v3_dashboard,'SETTINGS',root/'v3.json'),patch.object(v3_dashboard,'status',return_value={'config':old}),\
                 patch.object(dashboard.subprocess,'Popen',return_value=SimpleNamespace(pid=99)),\
                 patch.object(dashboard.psutil,'Process',return_value=SimpleNamespace(create_time=lambda:123.0)),\
                 patch.object(dashboard,'audit_training_source',return_value={'charts':[]}),\
                 patch.object(dashboard,'semantic_cache_state',return_value=cached):
                result=dashboard.action('transformer',dict(cache=str(cache),max_tokens=1152,window_seconds=7))
            job=json.loads((Path(result['folder'])/'config.json').read_text(encoding='utf-8'))
            saved=json.loads((root/'v4.json').read_text(encoding='utf-8'))
            self.assertEqual((job['max_tokens'],job['window_seconds']),(1536,10))
            self.assertEqual((saved['max_tokens'],saved['window_seconds']),(1152,7))

    def test_upgrade_job_rejects_mert_architecture_without_reslicing(self):
        import mct_v4_dashboard as dashboard
        import v3_dashboard
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);base=root/'output';base.mkdir();source=root/'charts';source.mkdir()
            cache=root/'old-cache';cache.mkdir()
            (cache/'schema.json').write_text(json.dumps(dict(complete=True,source=str(source),
                semantic_structure=dashboard.SEMANTIC_ANALYZER,bar_audio_schema='bar-mean80-v1')),encoding='utf-8')
            (cache/'index.jsonl').touch()
            audit=base/'catalog-test'/'audit.json';audit.parent.mkdir();audit.write_text('{}',encoding='utf-8')
            old=dict(source=str(source),cache=str(cache),batch_size=4,gradient_accumulation=8,
                     num_workers=2,compile=False,max_tokens=2048,window_seconds=12)
            with patch.object(dashboard,'ROOT',root),patch.object(dashboard,'BASE',base),\
                 patch.object(dashboard,'RECORD',base/'active.json'),patch.object(dashboard,'SETTINGS',root/'v4.json'),\
                 patch.object(v3_dashboard,'SETTINGS',root/'v3.json'),patch.object(v3_dashboard,'status',return_value={'config':old}),\
                 patch.object(dashboard.subprocess,'Popen',return_value=SimpleNamespace(pid=99)),\
                 patch.object(dashboard.psutil,'Process',return_value=SimpleNamespace(create_time=lambda:123.0)),\
                 patch.object(dashboard,'audit_training_source',return_value={'charts':[{'chart':str(source/'maidata.txt'),'status':'weak'}]}):
                with self.assertRaisesRegex(ValueError,'MERT'):
                    dashboard.action('transformer-upgrade',dict(source=str(source),cache=str(cache)))
            self.assertEqual(list(base.iterdir()),[audit.parent])

    def test_strict_adapter_is_idempotent(self):
        core=SimpleNamespace(JUDGE_TPF=3,JUDGE_TPS=180,TAP_AVAILABLE=27,
                             obj={'collide_threshold':12,'overlay_threshold':2})
        judge=SimpleNamespace()
        for _ in range(3):
            report=apply_policy(core,judge)
            self.assertEqual(report['collision_ms'],400)
            self.assertAlmostEqual(report['overlay_ms'],66.6666667)
            self.assertEqual(judge.COLLIDE_EXTRA_DELTA,45)

    def test_tempo_and_fit_compression_cannot_hide_in_level(self):
        row=dict(events=[dict(beat=str(i),objects=[str(i+1)]) for i in range(4)])
        limits=strain(row['events'],60)
        self.assertTrue(within(row,60,limits))
        self.assertFalse(within(row,240,limits))
        self.assertFalse(within(row,60,limits,[0,.1,.2,.3]))

    def test_section_lift_not_flat_or_reversed(self):
        t=torch.zeros(1,32,12);t[:,16:,[0,1,2,9,11]]=1
        v=torch.ones(1,32,dtype=torch.bool)
        flat=t.mean(1,keepdim=True).expand_as(t).clone().requires_grad_()
        loss=section_contrast_loss(flat,t,v);loss.backward()
        self.assertGreater(float(loss),0)
        self.assertGreater(float(flat.grad[:,:16].sum()),0)
        self.assertLess(float(flat.grad[:,16:].sum()),0)
        self.assertEqual(float(section_contrast_loss(t,t,v)),0)
        self.assertGreater(float(section_contrast_loss(t.flip(1),t,v)),float(loss))

    def test_empty_and_padding(self):
        p=torch.randn(1,32,12,requires_grad=True);v=torch.zeros(1,32,dtype=torch.bool)
        loss=section_contrast_loss(p,torch.zeros_like(p),v);loss.backward()
        self.assertEqual(float(loss),0)
        self.assertTrue(torch.isfinite(p.grad).all())

    def test_semantic_contrast_learns_official_delta(self):
        target=torch.zeros(1,8,12);target[:,4:,[0,1,2,9,11]]=1
        roles=torch.tensor([[9,9,9,9,10,10,10,10]])
        valid=torch.ones(1,8,dtype=torch.bool)
        flat=torch.zeros_like(target,requires_grad=True)
        loss=semantic_role_contrast_loss(flat,target,roles,valid);loss.backward()
        self.assertGreater(float(loss),0)
        self.assertGreater(float(flat.grad[:,:4].sum()),0)
        self.assertLess(float(flat.grad[:,4:].sum()),0)
