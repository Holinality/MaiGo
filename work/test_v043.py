import unittest
import tempfile
from pathlib import Path
import numpy as np
import torch
import json
from unittest.mock import patch

from musical_structure import pool_bar_audio,MULTISCALE_AUDIO_WIDTH
from generate_syntax_v3 import audio_bar_features
from generate_mct_v4 import fit_future_cost,tempo_compatible_candidates,TransformerProfile
from mct_v4_core import audio_grid_supported,audio_row_grid_supported,audio_chart_grid_supported,last_active_audio_seconds,render_chart
from context_transformer_v4 import ContextChartTransformer043
from dataset_v2 import SR,HOP
from section_labels_v043 import load
from train_syntax_v3 import ModelConfig
from chart_schema_v3 import SCHEMA,ALPHABET
from structure_analyzer_v041 import ANALYZER
from upgrade_multiscale_cache import upgrade


class V043Tests(unittest.TestCase):
    def test_ordered_quarters_are_not_flat_mean(self):
        audio=np.zeros((80,80),np.float32)
        audio[:20,76]=4
        first=pool_bar_audio(audio,0,80,True)
        second=pool_bar_audio(audio[::-1].copy(),0,80,True)
        self.assertEqual(first.shape,(MULTISCALE_AUDIO_WIDTH,))
        np.testing.assert_allclose(first[:80],second[:80])
        self.assertFalse(np.allclose(first[80:],second[80:]))
        self.assertEqual(audio_bar_features(audio,120,0,True).shape[1],112)

    def test_new_model_has_distinct_bar_frontend(self):
        model=ContextChartTransformer043(ModelConfig(d_model=32,nhead=4,encoder_layers=1,
                                                     decoder_layers=1,dim_ff=64))
        self.assertEqual(model.bar_project.in_features,112)
        self.assertEqual(model.audio_frontend[0].in_channels,80)
        self.assertIn('0.4.3',model.architecture)
        inputs=dict(audio=torch.randn(1,48,80),audio_lengths=torch.tensor([48]),
            global_audio=torch.randn(1,32,80),metadata=torch.zeros(1,5),
            previous={'token':torch.tensor([[1,3,4]])},bar_audio=torch.randn(1,4,112),
            bar_lengths=torch.tensor([4]),chart_type=torch.tensor([1]),
            prior_phrase=torch.zeros(1,0,dtype=torch.long),reference_phrase=torch.zeros(1,0,dtype=torch.long),
            section_roles=torch.tensor([[9,9,10,10]]))
        output=model(**inputs)
        self.assertEqual(output['plan'].shape,(1,4,12))
        (output['plan'].square().mean()+output['token'].square().mean()).backward()
        self.assertIsNotNone(model.bar_project.weight.grad)

    def test_fit_looks_forward_to_compatible_phrase(self):
        def row(name,key,value):
            return dict(id=name,events=[dict(objects=[str(key)])],y=np.array([value]*16,dtype=float))
        target=np.zeros(16);scale=np.ones(16)
        aligned=row('aligned',1,0);bad=row('bad',5,2);future=row('future',1,0)
        choices=[(0.,future)]
        self.assertLess(fit_future_cost(aligned,target,choices,target,scale),
                        fit_future_cost(bad,target,choices,target,scale))

    def test_song_plan_preserves_learned_section_arc(self):
        profile=object.__new__(TransformerProfile)
        profile.plan=np.zeros((2,12),np.float32)
        profile.plan[:,0]=[.2,1.0];profile.plan[:,1]=[.2,1.0]
        profile.song_mean=profile.plan.mean(0)
        profile.offset=0.;profile.bpm=120.;profile.bar_intervals=None
        base=np.zeros(16,np.float32)
        self.assertGreater(profile.blend(base,2,4,120)[0],profile.blend(base,0,2,120)[0])
        profile.plan=profile.plan[::-1].copy();profile.song_mean=profile.plan.mean(0)
        self.assertLess(profile.blend(base,2,4,120)[0],profile.blend(base,0,2,120)[0])

    def test_tempo_pool_falls_back_only_when_sparse(self):
        rows=[dict(bpm=b,stats=dict(slides=0)) for b in (120,122,124,180)]
        self.assertEqual(tempo_compatible_candidates(rows,list(range(4)),120,minimum=3),[0,1,2])
        self.assertEqual(tempo_compatible_candidates(rows,list(range(4)),120,minimum=4),[0,1,2,3])

    def test_audio_grid_rejects_32_48_96(self):
        from fractions import Fraction
        for denominator in (1,2,3,4,6):
            self.assertTrue(audio_grid_supported(Fraction(1,denominator)))
        for denominator in (8,12,24):
            self.assertFalse(audio_grid_supported(Fraction(1,denominator)))
        self.assertTrue(audio_row_grid_supported(dict(events=[dict(beat='0'),dict(beat='1/4'),dict(beat='1/2')])))
        self.assertFalse(audio_row_grid_supported(dict(events=[dict(beat='0'),dict(beat='1/4'),dict(beat='1/3')])))
        self.assertFalse(audio_chart_grid_supported([dict(beat='0'),dict(beat='1/8')],2))
        self.assertTrue(audio_chart_grid_supported([dict(beat='0'),dict(beat='1/4')],2))
        self.assertTrue(audio_chart_grid_supported([dict(beat='0'),dict(beat='1/4'),dict(beat='5/12')],1))
        events=[dict(beat=beat,bpm=120,objects=['1']) for beat in ('0','1/4','5/12')]
        rendered=render_chart(events,120,0,5,12,end_beat=1,preferred_tail_grid=True)
        self.assertNotIn('{48}',rendered)

    def test_audio_tail_not_forced_into_silence(self):
        audio=np.zeros((1000,80),np.float32)
        audio[:500,76]=.8;audio[:500,77]=2
        audio[500:,77]=.01
        self.assertLess(last_active_audio_seconds(audio,120),len(audio)*HOP/SR-2)

    def test_manual_section_labels_json_and_lab(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            (root/'sections.lab').write_text('0\t10\t主歌\n10\t20\t副歌\n',encoding='utf-8')
            self.assertEqual([s['label'] for s in load(root/'sections.lab',20)],['verse','chorus'])
            (root/'sections.json').write_text('[{"start_seconds":0,"end_seconds":10,"label":"verse"},'
                                            '{"start_seconds":9,"end_seconds":20,"label":"chorus"}]',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'重叠'):load(root/'sections.json',20)

    def test_legacy_cache_upgrade_keeps_source_and_reuses_audio(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);source=root/'old';target=root/'new';source.mkdir()
            chart=root/'maidata.txt';chart.write_text('&title=test\n',encoding='utf-8')
            structure=root/'structure.json';structure.write_text(json.dumps(dict(analyzer=ANALYZER,segments=[])),encoding='utf-8')
            old_schema=dict(schema=SCHEMA,alphabet=ALPHABET,complete=True,
                            semantic_structure=ANALYZER,bar_audio_schema='bar-mean80-v1',source=str(root))
            (source/'schema.json').write_text(json.dumps(old_schema),encoding='utf-8')
            row=dict(plan_file='p.plan.npz',audio_file='a.audio.npy',audio_sha256='a',
                     chart=str(chart),difficulty=4,structure_file=str(structure))
            (source/'index.jsonl').write_text(json.dumps(row)+'\n',encoding='utf-8')
            np.save(source/'a.audio.npy',np.ones((8,80),np.float32))
            np.save(source/'a.global.npy',np.ones((8,80),np.float32))
            with patch('upgrade_multiscale_cache.parse_chart',return_value=[{'beat':'0','end_beat':'4'}]),\
                 patch('upgrade_multiscale_cache.summarize',return_value={'bar_audio':np.zeros((1,112),np.float32)}):
                result=upgrade(source,target)
            self.assertEqual(result['plans'],1)
            self.assertEqual(json.loads((source/'schema.json').read_text(encoding='utf-8')),old_schema)
            self.assertTrue(json.loads((target/'schema.json').read_text(encoding='utf-8'))['complete'])
            with np.load(target/'p.plan.npz') as data:self.assertEqual(data['bar_audio'].shape,(1,112))
            with self.assertRaisesRegex(ValueError,'完全分离'):upgrade(source,source)
            bad=root/'missing-source';bad.mkdir()
            (bad/'schema.json').write_text(json.dumps(old_schema),encoding='utf-8')
            (bad/'index.jsonl').write_text(json.dumps(row)+'\n',encoding='utf-8')
            with self.assertRaisesRegex(FileNotFoundError,'音频特征'):upgrade(bad,root/'must-not-be-created')
            self.assertFalse((root/'must-not-be-created').exists())


if __name__=='__main__':unittest.main()
