import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from chart_schema_v3 import encode, parse_chart
from reference_context_v4 import choose_reference, compatible, REFERENCE_POLICY
from local_audio_plan_v4 import chart_bar_intervals, local_plan_windows


def candidate(song, text='1,', kind='unknown', status='weak', bpm=120., split='train'):
    return dict(chart=song,start='0',audio_sha256=song,tokens=encode(text),
                chart_type=kind,difficulty=5,level=12.,bpm=bpm,split=split,
                catalog=dict(status=status,chart_type=kind,constant=12.))


class ReferenceTests(unittest.TestCase):
    def test_finished_standard_windows_and_actual_touch_zones(self):
        from reference_context_v4 import has_touch_notes, TEMPO_POLICY
        target=dict(chart_type='standard',difficulty=5,level=12.,audio_sha256='target',start='0',bpm=120.)
        standard=candidate('ordinary','(120){4}1-5b[8:1],2/3,E')
        self.assertTrue(compatible(standard,target))
        self.assertTrue(has_touch_notes(standard['tokens'],TEMPO_POLICY))
        for note in ('A1','B2','C','Ch[4:1]','D4','E1','E8h[4:1]'):
            self.assertFalse(compatible(candidate('touch',f'(120){{4}}1/{note},E'),target),note)

    def test_cached_community_phrases_keep_configuration_and_avoid_cut_actions(self):
        from community_phrases_v4 import phrases_from_references
        text='(120){4}'+','.join(['1-5[4:1]','2','3','4']*6)+',E'
        row=dict(candidate('source'),text=text,tokens=encode(text),label_status='weak')
        rows,_=phrases_from_references([row,row])
        self.assertTrue(rows)
        self.assertTrue(all(r['stats']['slides']>0 and r['label_status']=='weak' for r in rows))
        self.assertEqual(len(rows),len({(r['song'],r['motif']) for r in rows}))
        blocked='(120){4}1h[1:6],'+','.join(['2']*23)+',E'
        rejected,reason=phrases_from_references([dict(row,text=blocked,tokens=encode(blocked))])
        self.assertFalse(rejected)
        self.assertGreater(reason.get('incoming_action',0),0)

    def test_community_reference_without_false_type_or_holdout_leakage(self):
        target=dict(chart_type='standard',difficulty=5,level=12.,audio_sha256='target',start='0',bpm=120.)
        self.assertTrue(compatible(candidate('ordinary'),target))
        self.assertFalse(compatible(candidate('touch','A1,'),target))
        self.assertFalse(compatible(candidate('same-type',kind='dx',status='verified'),target))
        self.assertFalse(compatible(candidate('target'),target))
        self.assertFalse(compatible(candidate('held-out',split='validation'),target))
        row=candidate('ordinary')
        self.assertEqual(choose_reference([row],target)['chart_type'],'unknown')

    def test_tempo_and_song_identity_affect_deterministic_selection(self):
        pool=[candidate(str(i),bpm=120 if i<12 else 230) for i in range(20)]
        target=dict(chart_type='dx',difficulty=5,level=12.,audio_sha256='song',start='12',bpm=120.)
        chosen=choose_reference(pool,target)
        self.assertLess(chosen['bpm'],150)
        self.assertEqual(chosen,choose_reference(pool,target))
        variants={choose_reference(pool,dict(target,audio_sha256=str(i)))['chart'] for i in range(20)}
        self.assertGreater(len(variants),5)

    def test_new_checkpoint_uses_weak_pool_and_excludes_source_audio(self):
        from generate_context_v4 import references
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);audit=root/'audit.json'
            songs=[root/name for name in ('source','copy','other','heldout')]
            rows=[candidate(str(song)) for song in songs]
            track=root/'copy-of-track.mp3'
            track.write_bytes(b'same audio in a different directory')
            rows[0]['audio_sha256']=hashlib.sha256(track.read_bytes()).hexdigest()
            rows[1]['audio_sha256']=rows[0]['audio_sha256'];rows[3]['split']='test'
            for row in rows:row['label_status']='weak'
            audit.write_text(json.dumps(dict(charts=[dict(row['catalog'],chart=row['chart'],difficulty=5) for row in rows])),encoding='utf-8')
            (root/'index.jsonl').write_text('\n'.join(json.dumps(row) for row in rows),encoding='utf-8')
            ck=dict(cache=str(root),catalog_audit=str(audit),catalog_sha256=hashlib.sha256(audit.read_bytes()).hexdigest(),reference_policy=REFERENCE_POLICY)
            selected=references(ck,'dx',5,12.,songs[0])
            self.assertEqual([r['chart'] for r in selected],[str(songs[2])])
            self.assertEqual(selected[0]['label_status'],'weak')
            self.assertEqual(references(ck,'dx',5,12.,audio_path=track),selected)
            # Source appears only under a different slot and split, after the
            # train duplicate. The duplicate must still be excluded by audio.
            rows[0].update(difficulty=4,split='test')
            (root/'index.jsonl').write_text('\n'.join(json.dumps(r) for r in reversed(rows)),encoding='utf-8')
            self.assertEqual(references(ck,'dx',5,12.,songs[0]),selected)

    def test_resolver_is_local_to_one_scan(self):
        from reference_context_v4 import chart_key_resolver
        resolve = chart_key_resolver()
        self.assertEqual(resolve('note'), resolve('note'))
        self.assertEqual(resolve.cache_info().misses, 1)
        self.assertEqual(resolve.cache_info().hits, 1)
        self.assertEqual(chart_key_resolver().cache_info().currsize, 0)


class AudioPlanTests(unittest.TestCase):
    def test_gui_execution_controls_override_legacy_defaults(self):
        from mct_v4_dashboard import transformer_controls,transformer_execution_settings
        old=dict(batch_size=4,gradient_accumulation=8,num_workers=2,compile=False)
        explicit=transformer_controls(dict(batch_size=2,gradient_accumulation=3,num_workers=0),old)
        self.assertEqual(transformer_execution_settings(explicit),dict(batch_size=2,gradient_accumulation=3,num_workers=0,compile=False))
        self.assertEqual(transformer_controls(dict(batch_size=1024),old),old)

    def test_variable_tempo_bar_times_preserve_all_bars(self):
        cells=parse_chart('&first=0\n&inote_5=(120){4}1,2,3,4,(240)5,6,7,8,E\n',5)
        times=chart_bar_intervals(cells)
        self.assertEqual(times,[(0.,2.),(2.,3.)])

    def test_every_bar_owned_once_including_negative_offset_and_tail(self):
        intervals=[(-1.,1.),(1.,8.),(8.,17.),(17.,28.),(28.,35.)]
        windows=local_plan_windows(intervals,30.)
        self.assertEqual(sorted(i for _,_,indices in windows for i in indices),list(range(5)))
        self.assertTrue(all(0<=a<b<=30 for a,b,_ in windows))

    def test_hybrid_reads_later_audio_and_updates_progress_metadata(self):
        from generate_mct_v4 import TransformerProfile
        from dataset_v2 import SR,HOP
        class FakeModel:
            def set_section_roles(self,roles):pass
            def set_phrase_context(self,window,rendered):self.window=window
            def encode_context(self,**inputs):
                plan=torch.zeros(1,inputs['bar_audio'].shape[1],12)
                plan[:,:,0]=inputs['audio'].mean()
                return None,None,plan,None
        profile=object.__new__(TransformerProfile)
        profile.model=FakeModel();profile.device=torch.device('cpu');profile.level=12.;profile.difficulty=5
        profile.provenance={};profile.bar_intervals=None
        audio=np.zeros((round(32*SR/HOP),80),np.float32);audio[len(audio)//2:]=1.
        with patch('builtins.print'):
            profile.prepare(audio,120.,0.,[])
        self.assertGreater(profile.plan[-1,0],profile.plan[0,0]+.5)
        self.assertEqual(len(profile.provenance['local_plan_windows']),3)

    def test_finetune_default_prefers_completed_adaptation_over_update_count(self):
        from mct_v4_dashboard import select_finetune_checkpoint
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);items=[]
            for name,updates,state,parent,saved in [('pretrain',20000,'complete',None,1),('adapt',500,'complete','base.pt',2),('scratch',1000,'stopped',None,3)]:
                folder=root/name;folder.mkdir()
                (folder/'config.json').write_text(json.dumps(dict(source=tmp,init_checkpoint=parent)),encoding='utf-8')
                (folder/'result.json').write_text(json.dumps(dict(state=state)),encoding='utf-8')
                items.append(dict(path=str(folder/'model.pt'),updates=updates,saved_at=saved))
            self.assertEqual(select_finetune_checkpoint(items,source=tmp),items[1])
            self.assertEqual(select_finetune_checkpoint(items,items[0]['path'],tmp),items[0])


if __name__=='__main__':unittest.main()
