"""Regression tests for exact timing, composition integrity and real audit."""
from fractions import Fraction as F
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
from chart_schema_v2 import note_timing
from chart_schema_v3 import parse_chart, parse_object
from mct_v4_core import adapt_object, metrics, object_tail, occupied_end, render_chart
from generate_mct_v4 import (fit_path_occupation, fit_segments, fit_source_tail_limit,
                             mapped_tail_fits, profile_floor_deficits, prune_beam,
                             render_fit, quality, select_diverse_candidates, sequence_plan,
                             configuration_transition_cost, phrase_rhythm_profile,
                             phrase_rhythm_cost, phrase_repeat_cost, retrieval_diversity,
                             style_sources_for_path)


class CoreTests(unittest.TestCase):
    def test_different_song_accents_change_phrase_ranking(self):
        from dataset_v2 import SR,HOP
        def song(accents):
            audio=np.zeros((round(8*SR/HOP)+8,80),dtype=np.float32)
            for second in accents:
                audio[round(second*SR/HOP),76]=2.
            return audio
        odd=dict(events=[dict(beat=str(t)) for t in (1,3,5,7)])
        even=dict(events=[dict(beat=str(t)) for t in (0,2,4,6)])
        first=phrase_rhythm_profile(song((1,3,5,7)),0,8)
        second=phrase_rhythm_profile(song((0,2,4,6)),0,8)
        self.assertLess(phrase_rhythm_cost(first,odd),phrase_rhythm_cost(first,even))
        self.assertLess(phrase_rhythm_cost(second,even),phrase_rhythm_cost(second,odd))

    def test_exact_donor_reuse_is_penalized_without_forbidding_it(self):
        donor=dict(id=1);alternative=dict(id=2)
        self.assertEqual(phrase_repeat_cost([donor,alternative],alternative),2.)
        self.assertEqual(phrase_repeat_cost([donor,donor],donor),8.)
        self.assertEqual(phrase_repeat_cost([donor,donor],alternative),0.)
        mirrored=dict(id='d8:1:7:1',source_id=1)
        self.assertEqual(phrase_repeat_cost([donor,mirrored],donor),8.)

    def test_candidate_pressure_distinguishes_chord_spacing_and_rolls_handedness(self):
        from chart_geometry_v4 import transform_row
        from hand_flow import HandFlow

        def row(identifier, times, objects):
            return dict(id=identifier, events=[dict(beat=str(t), bpm=120, objects=objects) for t in times])

        flow=HandFlow()
        segment=dict(start_seconds=0, bpm=120)
        clustered=flow.pressure(0,segment,row('clustered',(0,.25,.5),['2','4']))
        spaced=flow.pressure(0,segment,row('spaced',(0,1,2),['2','4']))
        self.assertEqual(clustered.attacks,spaced.attacks)
        self.assertEqual(len(clustered.chords),len(spaced.chords))
        self.assertGreater(clustered.local_cost(.35),spaced.local_cost(.35))
        right_row=row('right',(0,1,2,3,4,5),['2'])
        left=flow.pressure(1,dict(segment,start_seconds=4),transform_row(right_row,7,True))
        right=flow.pressure(1,dict(segment,start_seconds=4),right_row)
        self.assertEqual(left.left,right.right)
        self.assertEqual(left.continuation_cost(()),right.continuation_cost(()))
        self.assertLess(left.continuation_cost((right,)),right.continuation_cost((right,)))

    def test_transformer_plan_weights_partial_bars_by_elapsed_overlap(self):
        from types import SimpleNamespace
        from generate_mct_v4 import TransformerProfile
        from plan_context_policy import AUDIO_PLAN_CONTEXT

        profile=object.__new__(TransformerProfile)
        profile.model=SimpleNamespace(plan_context_policy=AUDIO_PLAN_CONTEXT)
        profile.plan=np.array([[.2]*12,[.6]*12])
        profile.song_mean=profile.plan.mean(0)
        profile.offset=0.
        profile.bpm=120.
        profile.bar_intervals=None
        # The phrase sees 1.5 seconds of the first bar and .5 of the second.
        self.assertAlmostEqual(profile.blend(np.zeros(16),.5,2.5,120.)[0],.3)
        profile.bar_intervals=[(0.,1.),(1.,3.)]
        self.assertAlmostEqual(profile.blend(np.zeros(16),.5,2.5,120.)[0],.5)

    def test_audio_search_distinguishes_equal_density_configurations_at_locked_beats(self):
        from types import SimpleNamespace
        from phrase_configuration import phrase_motifs

        def row(identifier, keys):
            return dict(id=identifier, motif=identifier, song=identifier, y=np.zeros(16),
                        events=[dict(beat=str(i), bpm=120, objects=[key]) for i,key in enumerate(keys)])

        sweep=row('sweep','12343456')
        rotated=row('rotated','34565678')
        alternating=row('alternating','14142626')
        self.assertEqual(phrase_motifs(sweep),phrase_motifs(rotated))
        self.assertNotEqual(phrase_motifs(sweep),phrase_motifs(alternating))
        candidates={0:[(0.,sweep)], 4:[(0.,rotated),(.2,alternating)]}
        composer=SimpleNamespace(band=None,chart_type='dx',ys=np.ones(16),external_when=True,
            transition_risk=lambda previous,current:0.,
            shortlist=lambda audio,start,end,bpm,**kw:(candidates[start],np.zeros(16)))
        segments=[dict(start_seconds=start,end_seconds=start+4,bpm=120,
                       begin_beat=start*2,when_beats=tuple(F(i) for i in range(8)))
                  for start in (0,4)]
        selected,_=sequence_plan(composer,np.zeros((10,80)),segments,{},1)
        self.assertEqual([r['id'] for r in selected],['sweep','alternating'])
        for selected_row,segment in zip(selected,segments):
            self.assertEqual(tuple(F(e['beat']) for e in selected_row['events']),segment['when_beats'])

    def test_music_reference_supports_echo_but_does_not_reward_tiling(self):
        from phrase_configuration import configuration_reuse_cost, phrase_motifs

        def motif(keys):
            events=[dict(beat=str(i),objects=[key]) for i,key in enumerate(keys)]
            return phrase_motifs(dict(events=events))

        sweep=motif('1234')
        alternating=motif('1414')
        sparse=motif('123')
        recent=[sweep[0]]
        self.assertGreater(configuration_reuse_cost(sweep,recent,None),0.)
        self.assertLess(configuration_reuse_cost(sweep,recent,sweep),
                        configuration_reuse_cost(alternating,recent,sweep))
        self.assertGreater(configuration_reuse_cost(sweep,recent*2,sweep),
                           configuration_reuse_cost(alternating,recent*2,sweep))
        self.assertEqual(configuration_reuse_cost(sparse,recent,sweep),0.)

    def test_audio_cli_uses_adjacent_sections_with_explicit_override(self):
        from unittest.mock import patch
        from generate_mct_v4 import main

        class ReadyToCompose(Exception):
            pass

        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            sections=[dict(start_seconds=0,end_seconds=1,label='verse')]
            (root/'mct_sections.json').write_text(json.dumps(sections),encoding='utf-8')
            other=root/'explicit.json'
            other.write_text(json.dumps([dict(sections[0],label='chorus')]),encoding='utf-8')
            for label,override in [('verse',[]),('chorus',['--sections',str(other)])]:
                output=root/label/'maidata.txt'
                args=['generate_mct_v4','--checkpoint',str(root/'model.pt'),
                      '--audio',str(root/'track.wav'),'--output',str(output),'--mode','audio',*override]
                with (patch('sys.argv',args),
                      patch('generate_mct_v4.extract_audio',return_value=np.zeros((400,80))),
                      patch('generate_mct_v4.Composer',side_effect=ReadyToCompose)):
                    with self.assertRaises(ReadyToCompose):
                        main()
                used=json.loads((output.parent/'section-labels-used.json').read_text(encoding='utf-8'))
                self.assertEqual(used,[dict(sections[0],label=label)])

    def test_donor_diversity_is_reported(self):
        rows=[dict(id=1,motif='a'),dict(id=2,motif='a'),None,dict(id=1,motif='a')]
        self.assertEqual(retrieval_diversity(rows),dict(phrases=3,unique_donors=2,
            unique_motifs=1,max_donor_reuse=2,adjacent_same_motif=2))

    def test_charter_style_sources_keep_designer_and_tempo_evidence(self):
        sources=style_sources_for_path(
            [dict(bpm=120),dict(bpm=180)],
            [dict(designer='A',source_chart='a.txt',bpm=118,motif='m1'),
             dict(designer='B',source_chart='b.txt',bpm=176,motif='m2')])
        self.assertEqual([item['designer'] for item in sources],['A','B'])
        self.assertEqual([item['target_bpm'] for item in sources],[120,180])
        self.assertEqual([item['source_bpm'] for item in sources],[118,176])

    def test_sequence_change_follows_target_arc_not_only_local_match(self):
        before=dict(y=np.zeros(16));flat=dict(y=np.zeros(16));rising=dict(y=np.zeros(16))
        rising['y'][0]=1.;rising['y'][2]=.2
        first=np.zeros(16);second=first.copy();second[0]=1.;second[2]=.2
        units=np.ones(16)
        self.assertLess(configuration_transition_cost(before,rising,first,second,units),
                        configuration_transition_cost(before,flat,first,second,units))
        falling=first.copy();falling[0]=-1.;falling[2]=-.2
        down=dict(y=falling)
        self.assertLess(configuration_transition_cost(before,down,first,falling,units),
                        configuration_transition_cost(before,rising,first,falling,units))

    def test_partial_final_phrase_uses_complete_occupation(self):
        early=[dict(beat='2',bpm=120,objects=['1h[4:1]'])]
        late=[dict(beat='3',bpm=120,objects=['1-5[4:1]'])]
        self.assertLessEqual(occupied_end(early),F(4))
        self.assertGreater(occupied_end(late),F(4))

    def test_fit_sparse_phrase_does_not_need_the_whole_song_slide_share(self):
        from types import SimpleNamespace
        from generate_mct_v4 import Composer

        row=dict(id=1,level=13.8,bpm=150,song='fixture',motif='a',
                 stats=dict(objects=1,slides=0),events=[dict(beat='0',bpm=150,objects=['1'])])
        band=[0.]*16
        band[2]=.1
        composer=SimpleNamespace(
            rows=[row], y=np.zeros((1,16)), ys=np.ones(16), risks=np.zeros(1),
            risk_weight=0, level=13.8, chart_type='dx', transformer=None,
            band=dict(q05=band), strain_limits=np.array([8,20]),
            target=lambda *args: np.zeros(16))

        choices,_=Composer.shortlist(composer,None,0,3.2,150,count=1,source_beats=[0])
        self.assertIs(choices[0][1],row)

    def test_fit_tail_limit_uses_mapped_source_grid(self):
        row=dict(events=[dict(beat='0',bpm=120,objects=['1h[4:3]'])])
        self.assertFalse(mapped_tail_fits(row,[6],8))
        self.assertTrue(mapped_tail_fits(row,[4],8))

    def test_short_audio_tail_does_not_require_every_whole_song_family(self):
        from types import SimpleNamespace
        from generate_mct_v4 import Composer

        row = dict(id=1, level=13.8, bpm=150, song='fixture', motif='a',
                   stats=dict(objects=1, slides=0),
                   events=[dict(beat='0', bpm=150, objects=['1'])])
        lower = [0.] * 16
        lower[2] = .1
        composer = SimpleNamespace(
            rows=[row], y=np.zeros((1,16)), ys=np.ones(16), risks=np.zeros(1),
            risk_weight=0, level=13.8, chart_type='dx', transformer=None,
            band=dict(q05=lower), strain_limits=np.array([8,20]),
            target=lambda *args: np.zeros(16))
        choices, _ = Composer.shortlist(composer, np.zeros((100,80)), 0, .25, 150,
                                        audio_end=True, note_end_seconds=.25)
        self.assertTrue(choices)

    def test_fit_path_occupation_includes_final_hold_and_chart_end_limit(self):
        segment=dict(begin_beat=384,
                     source_events=[dict(beat='390')],
                     cells=[dict(beat='384',end_beat='392')])
        safe=dict(events=[dict(beat='0',bpm=120,objects=['1h[4:2]'])])
        late=dict(events=[dict(beat='0',bpm=120,objects=['1h[4:3]'])])
        self.assertEqual(fit_source_tail_limit([segment],0),8.)
        self.assertEqual(fit_path_occupation([safe],[segment]),F(392))
        self.assertEqual(fit_path_occupation([late],[segment]),F(393))

    def test_sequence_plan_passes_absolute_fit_tail_limit(self):
        from types import SimpleNamespace
        seen={}
        row=dict(id=1,motif='a',song='fixture',
                 events=[dict(beat='0',bpm=120,objects=['1'])],
                 stats=dict(objects=1,attacks=1,slides=0,holds=0,touches=0,each=0))
        def shortlist(audio,start,end,bpm,**kwargs):
            seen.update(kwargs)
            return [(0.,row)],np.zeros(16)
        composer=SimpleNamespace(band=None,chart_type='dx',shortlist=shortlist)
        segment=dict(start_seconds=0,end_seconds=4,bpm=120,begin_beat=384,
                     source_events=[dict(beat='390')],
                     cells=[dict(beat='384',end_beat='392')])
        path,_=sequence_plan(composer,np.zeros((10,80)),[segment],{},1)
        self.assertEqual(seen['tail_limit_beats'],8.)
        self.assertEqual(path,[row])

    def test_beam_keeps_minority_family_evidence(self):
        from types import SimpleNamespace
        def row(identifier,slides):
            return dict(id=identifier,stats=dict(objects=10,attacks=10,slides=slides,
                holds=0,touches=0,each=0),events=[])
        plain=(0.,[row(1,0)],None,None)
        slide=(100.,[row(2,2)],None,None)
        band=dict(q05=[0,0,.1,0,0,0,0,0,0])
        result=prune_beam([plain,slide],SimpleNamespace(band=band,chart_type='standard'),width=2)
        self.assertEqual({state[1][0]['id'] for state in result},{1,2})

    def test_shortlist_keeps_complete_minority_candidates(self):
        rows=[]
        for identifier in range(8):
            rows.append((float(identifier),dict(id=identifier,stats=dict(slides=identifier==7),events=[])))
        result=select_diverse_candidates(rows,[('slides',2)],4)
        self.assertEqual(len(result),4)
        self.assertIn(7,{row['id'] for _,row in result})

    def test_shortlist_reaches_gestures_outside_donor_dominated_nearest_prefix(self):
        from chart_geometry_v4 import transform_text
        from generate_mct_v4 import Composer
        from mct_v4_core import fingerprint
        from when_what_where import geometry_key

        def phrase(identifier,song,objects,rotation=0):
            events=[dict(beat=str(beat),bpm=120,objects=[transform_text(note,rotation)])
                    for beat,note in enumerate(objects)]
            stats=metrics(events,8)
            return dict(id=identifier,song=song,motif=fingerprint([(e['beat'],e['objects']) for e in events]),
                        bpm=120,level=12.,beats=8,events=events,stats=stats,y=np.asarray(stats['vector']))

        duplicates=[phrase(i,'repeated-source','1234',i%8) for i in range(140)]
        alternatives=[phrase(140+i,f'other-source-{i}',notes) for i,notes in enumerate(
            ('1357','1113','1843','1372','1717','1463'))]
        composer=object.__new__(Composer)
        composer.ys=np.ones(16);composer.risk_weight=0.
        composer.level=12.;composer.band=None;composer.transformer=None
        composer.strain_limits=np.full(2,np.inf)
        composer.planning_mode='locked-when';composer.planning_seed=99
        composer.target=lambda *args: duplicates[0]['y']
        clock=('0','1/2','2','7/2')
        # Enough duplicates to crowd the 256-row preselection for locked WHEN.
        composer.rows=duplicates+[dict(row,id=500+i) for i,row in enumerate(duplicates)]+alternatives
        composer.y=np.stack([row['y'] for row in composer.rows]);composer.risks=np.zeros(len(composer.rows))
        choices,_=composer.shortlist(np.zeros((400,80)),0,4,120,locked_beats=clock)
        self.assertTrue(all(tuple(e['beat'] for e in row['events'])==clock for _,row in choices))
        original_rows=[row for _,row in choices if 'source_id' not in row]
        self.assertEqual(len({row['song'] for row in original_rows}),7)
        self.assertEqual(len({geometry_key(row['events']) for row in original_rows}),7)
        banned=next(row['id'] for _,row in choices if row.get('source_id') is not None)
        remaining,_=composer.shortlist(np.zeros((400,80)),0,4,120,locked_beats=clock,banned={banned})
        self.assertNotIn(banned,{row['id'] for _,row in remaining})

    def test_bank_adds_novel_four_beat_offset_windows_for_retrieval(self):
        from contextlib import closing
        import sqlite3
        from chart_catalog import AUDIT_SCHEMA, chart_fingerprint
        from mct_v4_bank import build, hash_file

        head='&first=0\n&wholebpm=120\n&lv_5=12\n&des_5=fixture\n&inote_5=(120){4}'
        notes='1,2,3h[4:3],4,2,5,6,7,8,4,1,4,7,1,8,3,2,7,6,2,6,2,5,8,'
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'source';cache=root/'cache';cache.mkdir()
            (cache/'schema.json').write_text('{"complete":true}',encoding='utf-8')
            verified=[];profiles=[];digests={}
            for split in ('train','validation'):
                directory=source/split;directory.mkdir(parents=True)
                audio=directory/'track.wav';audio.write_bytes(split.encode('ascii'))
                chart=directory/'maidata.txt';text=head+notes+'E\n';chart.write_text(text,encoding='utf-8')
                digest=digests[split]=hash_file(audio)
                np.save(cache/(digest+'.npy'),np.ones((1500,80),np.float32))
                verified.append(dict(chart=str(chart),difficulty=5,status='verified',chart_type='dx',constant=12,
                                     chart_sha256=chart_fingerprint(text,5)))
                profiles.append(dict(audio_sha256=digest,split=split))
            (cache/'official_profiles.json').write_text(json.dumps(profiles),encoding='utf-8')
            audit=root/'audit.json';audit.write_text(json.dumps(dict(schema=AUDIT_SCHEMA,charts=verified)),encoding='utf-8')
            bank=root/'bank'
            report=build(source,cache,bank,catalog_audit=audit)
            with closing(sqlite3.connect(bank/'phrases.sqlite')) as conn:
                aligned=conn.execute('SELECT split,start,motif FROM phrases WHERE beats=8 ORDER BY split,start').fetchall()
                added=conn.execute('SELECT song,start,motif,events,source_chart FROM offset_phrases').fetchall()
            self.assertEqual([(split,start) for split,start,_ in aligned],
                             [(split,start) for split in ('train','validation') for start in (0.,4.,8.)])
            self.assertEqual(report['counts']['offset_occupied_entry'],1)
            self.assertEqual(report['counts']['offset_phrases'],1)
            [(donor,start,motif,events,source_chart)]=added
            self.assertEqual((donor,start),(digests['train'],6.))
            self.assertNotIn(motif,{row[2] for row in aligned})
            self.assertEqual([e['objects'][0] for e in json.loads(events)],notes.split(',')[12:20])
            self.assertEqual(Path(source_chart).resolve(),(source/'train'/'maidata.txt').resolve())

    def test_old_untyped_bank_preserves_whole_phrase_only_fallback(self):
        from contextlib import closing
        from types import SimpleNamespace
        import sqlite3
        from high_phrase_bank import HighPhraseBank

        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with closing(sqlite3.connect(root/'phrases.sqlite')) as db:
                db.execute('CREATE TABLE phrases(id INTEGER PRIMARY KEY, events TEXT)')
                db.commit()
            composer=SimpleNamespace(level=12.,difficulty=5,chart_type='dx',bank=root)
            self.assertEqual(HighPhraseBank(composer).alternatives(composer,None,0,120,[0,1,2]),[])

    def test_ordinary_fit_recombines_verified_blocks_for_nine_exact_attacks(self):
        from contextlib import closing
        import sqlite3
        from types import SimpleNamespace
        from generate_mct_v4 import high_choices

        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with closing(sqlite3.connect(root/'phrases.sqlite')) as conn:
                conn.execute('''CREATE TABLE phrases(id INTEGER PRIMARY KEY,song TEXT,chart_type TEXT,
                    split TEXT,difficulty INTEGER,level REAL,bpm REAL,beats REAL,entry_clear INTEGER,
                    start REAL,events TEXT,source_chart TEXT)''')
                # No whole phrase has the nine required attack groups. The two
                # simultaneous objects in the middle group travel together.
                block=[dict(beat=str(i),bpm=120,objects=objects)
                       for i,objects in enumerate((['1'],['3','A4'],['7']))]
                for song,kind,split,difficulty,level in (
                    ('eligible','dx','train',5,12.),('holdout','dx','validation',5,12.),
                    ('other-slot','dx','train',4,12.),('other-format','standard','train',5,12.),
                    ('other-level','dx','train',5,13.),
                ):
                    conn.execute('INSERT INTO phrases VALUES(NULL,?,?,?,?,?,?,?,?,?,?,?)',
                                 (song,kind,split,difficulty,level,120,8,1,0,json.dumps(block),song+'/maidata.txt'))
                conn.commit()
            composer=SimpleNamespace(bank=root,level=12.1,chart_type='dx',difficulty=5,
                                     planning_seed=42,strain_limits=np.array([12.,100.]),ys=np.ones(16))
            beats=tuple(F(i,3) for i in range(9));target=np.zeros(16)
            candidates=high_choices(composer,target,0.,120,beats,tail_limit=8)
            self.assertTrue(candidates)
            for _,row in candidates:
                self.assertEqual(tuple(F(event['beat']) for event in row['events']),beats)
                donors=row['donor_blocks']
                self.assertEqual(sum(source['count'] for source in donors),9)
                self.assertEqual({source['song'] for source in donors},{'eligible'})
                self.assertEqual([len(event['objects']) for event in row['events']],[1,2,1]*3)
            self.assertFalse(high_choices(composer,target,0.,120,beats,tail_limit=2))
            composer.strain_limits=np.zeros(2)
            self.assertFalse(high_choices(composer,target,0.,120,beats,tail_limit=8))

    def test_profile_floor_uses_same_one_object_slack_as_quality(self):
        from types import SimpleNamespace
        row=dict(stats=dict(objects=100,attacks=80,slides=4,holds=0,touches=0,each=0),events=[])
        composer=SimpleNamespace(band=dict(q05=[0,0,.05,0,0,0,0,0,0]),chart_type='standard')
        self.assertEqual(profile_floor_deficits([row],composer),{})
        row['stats']['slides']=3
        self.assertAlmostEqual(profile_floor_deficits([row],composer)['slides'],1.)

    def test_fit_precheck_excludes_failed_donors(self):
        from types import SimpleNamespace
        from generate_mct_v4 import screen_fit_choices
        with tempfile.TemporaryDirectory() as tmp:
            composer=SimpleNamespace(fit_audit_cache={(0,10):False,(0,20):True},fit_audit_root=Path(tmp))
            prepared={0:([(0.,{'id':10}),(1.,{'id':20})],np.zeros(16))};banned={}
            screen_fit_choices(composer,[{}],prepared,banned)
            self.assertEqual([row['id'] for _,row in prepared[0][0]],[20])
            self.assertEqual(banned,{0:{10}})

    def test_fit_audit_worker_count_is_bounded_and_overridable(self):
        from unittest.mock import patch
        from generate_mct_v4 import fit_audit_worker_count
        with patch.dict(os.environ,{'MCT_FIT_AUDIT_WORKERS':'3'}), \
             patch('generate_mct_v4.os.cpu_count',return_value=64):
            self.assertEqual(fit_audit_worker_count(4096),3)
        with patch.dict(os.environ,{'MCT_FIT_AUDIT_WORKERS':'1'}), \
             patch('generate_mct_v4.os.cpu_count',return_value=64):
            self.assertEqual(fit_audit_worker_count(2),1)
        with patch.dict(os.environ,{},clear=False), \
             patch('generate_mct_v4.os.cpu_count',return_value=64):
            os.environ.pop('MCT_FIT_AUDIT_WORKERS',None)
            self.assertGreaterEqual(fit_audit_worker_count(2048),1)
            self.assertLessEqual(fit_audit_worker_count(2048),4)

    def test_quality_retry_preserves_clean_segments(self):
        from generate_mct_v4 import reject_replacements
        path=[{'id':10},{'id':20},{'id':30}];locked={0:path[0],2:path[2]};banned={}
        reject_replacements(path,locked,banned)
        self.assertEqual(banned,{1:{20}})
        self.assertEqual(set(locked),{0,2})

    def test_bank_selection_matches_source_not_merely_latest(self):
        from unittest.mock import patch
        import mct_v4_dashboard as d
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name,source in [('older','wanted'),('newer','different')]:
                bank=root/name/'bank';bank.mkdir(parents=True)
                (bank/'phrases.sqlite').touch()
                (bank/'manifest.json').write_text(json.dumps(dict(schema=d.SCHEMA,bank_schema=2,complete=True,limited_build=False,source=str(root/source),cache=str(root/'cache'))),encoding='utf-8')
            with patch.object(d,'BASE',root):
                bank,_=d.artifacts(source=root/'wanted',cache=root/'cache')
                self.assertEqual(Path(bank),root/'older'/'bank')

    def test_generation_catalog_lists_only_existing_current_models(self):
        import mct_v4_dashboard as dashboard
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            self.assertEqual(dashboard.generation_engines(root/'missing.pt',[]),[])
            planner=root/'planner.pt';planner.write_bytes(b'planner')
            current=root/'current.pt';current.write_bytes(b'current')
            legacy=root/'legacy.pt';legacy.write_bytes(b'legacy')
            items=[
                {'path':str(current),'schema':dashboard.TRANSFORMER_SCHEMA},
                {'path':str(legacy),'schema':dashboard.LEGACY_TRANSFORMER_SCHEMA},
                {'path':str(root/'missing-checkpoint.pt'),'schema':dashboard.TRANSFORMER_SCHEMA},
            ]
            engines=dashboard.generation_engines(planner,items)
            self.assertEqual(dashboard.generation_engines(root/'missing.pt',items),[])
        self.assertEqual([item['kind'] for item in engines],['v5','v5-transformer'])

    def test_validation_progress_advances_with_validation_batches(self):
        from mct_v4_view import view
        progress=dict(stage='validation',epoch=1,epochs=1,batch=0,batches=2,
                      training_batches=8,validation_batches=2)
        self.assertEqual(view(progress,{})['total'],.8)
        progress['batch']=1
        self.assertEqual(view(progress,{})['total'],.9)

    def test_free_dashboard_port_does_not_depend_on_connect_retry_time(self):
        import socket
        from unittest.mock import patch
        from dashboard_endpoint import probe
        with socket.socket() as port_picker:
            port_picker.bind(('127.0.0.1',0))
            port=port_picker.getsockname()[1]
        with patch('socket.create_connection',side_effect=TimeoutError):
            self.assertIsNone(probe(port))

    def test_overview_falls_back_to_real_planner_metadata_not_phantom_transformer(self):
        from v4_overview import overview
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)/'output-mct-v4';job=base/'20260101-rules';job.mkdir(parents=True)
            checkpoint=job/'planner.pt';checkpoint.write_bytes(b'planner')
            (job/'ready.json').write_text(json.dumps({
                'trained':True,'parameters':142705,'checkpoint':str(checkpoint)}),encoding='utf-8')
            model=overview(base)['model']
        self.assertEqual(model['name'],'V5 配置规划器 · 基线')
        self.assertEqual(model['parameters'],142705)
        self.assertIn('仅列出实际存在',model['generation_note'])

    def test_external_checkpoint_is_ignored_when_local_is_newer(self):
        import mct_v4_dashboard as dashboard
        local=[{'path':'local.pt','saved_at':20.}]
        self.assertEqual(
            dashboard.add_newer_external_checkpoint(local,{'path':'external.pt','saved_at':10.}),
            local)
        newer={'path':'external.pt','saved_at':30.}
        self.assertEqual(
            dashboard.add_newer_external_checkpoint(local,newer),
            [*local,newer])

    def test_cuda_failure_precedes_risk_label_work(self):
        from unittest.mock import patch
        import mct_v4_train as training
        from mct_v4_core import SCHEMA
        with tempfile.TemporaryDirectory() as tmp:
            bank=Path(tmp)
            (bank/'manifest.json').write_text(json.dumps(dict(schema=SCHEMA,bank_schema=2,complete=True)),encoding='utf-8')
            with patch.object(training.torch.cuda,'is_available',return_value=False),patch.object(training,'prepare_risks') as risks:
                with self.assertRaisesRegex(RuntimeError,'CUDA'):training.train(bank,bank)
                risks.assert_not_called()

    def test_risk_gate_rejects_majority_shortcut(self):
        from mct_v4_risks import validation_gate
        self.assertFalse(validation_gate({})['accepted'])
        metrics={'risk_validation_by_kind':{'all':dict(samples=160,positives=120,false_negatives=21,false_positives=15)}}
        result=validation_gate(metrics)
        self.assertFalse(result['accepted'])
        self.assertAlmostEqual(result['balanced_accuracy'],.725)

    def test_worker_identity_accepts_relative_path_not_command_text(self):
        from unittest.mock import Mock, patch
        import mct_v4_dashboard as dashboard
        process=Mock()
        process.create_time.return_value=123.0
        process.cwd.return_value=str(dashboard.ROOT)
        process.cmdline.return_value=['python.exe','-X','utf8','work/mct_v4_worker.py','--job','job']
        with patch.object(dashboard,'read',return_value={'pid':42,'created':123.0}), patch.object(dashboard.psutil,'Process',return_value=process):
            self.assertIs(dashboard.process(),process)
            process.cmdline.return_value=['python.exe','-c','print("work/mct_v4_worker.py")']
            self.assertIsNone(dashboard.process())

    def test_risk_probes_preserve_donors_and_order(self):
        from collections import Counter
        from mct_v4_risks import variants, KINDS
        source=[dict(beat='0',bpm=120,objects=['2-6[4:1]']),dict(beat='3',bpm=120,objects=['Cf'])]
        results=list(variants(source,120))
        self.assertEqual(tuple(k for k,_ in results),KINDS)
        for kind,events in results:
            self.assertEqual([F(e['beat']) for e in events],sorted(F(e['beat']) for e in events))
            objects=Counter(t for e in events for t in e['objects'])
            self.assertGreaterEqual(objects['2-6[4:1]'],1)
            self.assertGreaterEqual(objects['Cf'],1)
            parse_chart(render_chart(events,120,0,5,12,end_beat=8),5)
        self.assertEqual(source[0]['objects'],['2-6[4:1]'])

    def test_tempo_detection_without_120_prior(self):
        from mct_v4_timing import detect_timing
        from mct_v4_core import SR,HOP
        audio=np.zeros((round(30*SR/HOP),80),np.float32)
        for when in np.arange(.08,30,60/188):
            i=round(when*SR/HOP);audio[max(0,i-1):i+2,76]=np.log1p(3)
        result=detect_timing(audio)
        self.assertAlmostEqual(result['bpm'],188,delta=.1)

    def test_wait_and_duration_survive_tempo_change(self):
        text=adapt_object('1-5[0.25##0.75]',120,180)
        wait,duration=note_timing(text,180)
        self.assertAlmostEqual(float(wait),.5,places=8)
        self.assertEqual(duration,F(3,2))
        self.assertEqual(parse_object(text,180)['kind'],'slide')

    def test_chain_has_only_one_wait(self):
        obj=parse_object('1-5[4:1]-1[4:1]',120)
        self.assertEqual(object_tail(obj,120),3)

    def test_branches_preserved(self):
        obj=parse_object(adapt_object('1-5[4:1]*-7[8:3]',120,180),180)
        self.assertEqual(len(obj['branches']),2)
        self.assertEqual(obj['kind'],'slide')
        self.assertEqual(adapt_object('Cf',120,180),'Cf')

    def test_rational_event_time(self):
        events=[dict(beat='0',bpm=120,objects=['1']),dict(beat='3/2',bpm=120,objects=['5']),dict(beat='7/3',bpm=120,objects=['2'])]
        cells=parse_chart(render_chart(events,180,.25,5,12),5)
        starts=[F(c['start']) for c in cells if c['objects']]
        self.assertEqual(starts,[F(1,4),F(3,4),F(1,4)+F(7,9)])

    def test_unusual_fraction_not_discarded(self):
        beat=F(28262188,28262331)
        cells=parse_chart(render_chart([dict(beat=str(beat),bpm=180,objects=['1-5[4:1]'])],180,0,5,12),5)
        head=next(c for c in cells if c['objects'])
        self.assertAlmostEqual(float(F(head['start'])),float(beat/3),places=9)

    def test_monotonic_ring_metric(self):
        ring=[dict(beat=str(F(i,4)),bpm=120,objects=[str(i%8+1)]) for i in range(32)]
        self.assertEqual(metrics(ring,8)['longest_ring'],32)
        ring[10]['objects']=['1','5']
        self.assertLess(metrics(ring,8)['longest_ring'],32)

    def test_fit_keeps_variable_bpm_and_every_attack(self):
        source='&first=0.25\n&lv_5=12\n&inote_5=(180){4}1,2,,(90)3,4,E\n'
        segments=fit_segments(source,5,np.zeros((1000,80),np.float32))
        path=[dict(events=[dict(bpm=120,objects=['5']) for c in seg['source_events']]) for seg in segments]
        result=render_fit(source,5,segments,path,12,None)
        before=parse_chart(source,5);after=parse_chart(result,5)
        self.assertEqual([c['start'] for c in before if c['objects']],[c['start'] for c in after if c['objects']])
        self.assertEqual([c['bpm'] for c in before],[c['bpm'] for c in after])

    def test_deleting_stars_does_not_improve_quality(self):
        donor=dict(events=[dict(beat='0',bpm=120,objects=['1-5[4:1]'])])
        text=render_chart([dict(beat='0',bpm=120,objects=['1'])],120,0,5,12)
        result=quality(text,5,{},12,[donor],[])
        self.assertFalse(result['passed'])
        self.assertEqual(result['issues'][0]['type'],'ObjectConservation')

    def test_actual_checker_accepts_export_time_controls(self):
        cfg=json.loads(Path(__file__).with_name('muri-checker.json').read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory(prefix='mct040-check-') as temp:
            root=Path(temp);file=root/'maidata.txt';report=root/'report.json'
            file.write_text(render_chart([dict(beat='0',bpm=120,objects=['1']),dict(beat='3/2',bpm=120,objects=['5'])],180,0,5,12),encoding='utf-8')
            result=subprocess.run([cfg['python'],'-X','utf8',str(Path(__file__).with_name('audit_maimuridx.py')),'--file',str(file),'--engine',cfg['engine'],'--difficulty','5','--output',str(report)],capture_output=True,timeout=60)
            self.assertEqual(result.returncode,0,result.stderr.decode('utf-8',errors='replace'))
            data=json.loads(report.read_text(encoding='utf-8'))
            self.assertEqual(data['parse_errors'],[])
            self.assertTrue(data['passed'])

    def test_fit_audit_batch_prefilters_static_without_changing_verdict(self):
        cfg=json.loads(Path(__file__).with_name('muri-checker.json').read_text(encoding='utf-8'))
        with tempfile.TemporaryDirectory(prefix='mct-fit-batch-') as temp:
            root=Path(temp)
            invalid=root/'invalid.txt'
            invalid.write_text('&first=0\n&inote_5=(120){4}1h[4:4]/1,1,1,1,E\n',encoding='utf-8')
            valid=root/'valid.txt'
            valid.write_text('&inote_5=(120){4}1,,,2,,,E\n',encoding='utf-8')
            jobs=root/'jobs.json'
            jobs.write_text(json.dumps([
                {'file':str(invalid),'difficulty':5},
                {'file':str(valid),'difficulty':5},
            ]),encoding='utf-8')
            output=root/'labels.jsonl'
            result=subprocess.run([
                cfg['python'],'-X','utf8',str(Path(__file__).with_name('mct_v4_audit_batch.py')),
                '--jobs',str(jobs),'--engine',cfg['engine'],'--output',str(output),
            ],capture_output=True,text=True,encoding='utf-8',timeout=60)
            self.assertEqual(result.returncode,0,result.stderr)
            labels=[json.loads(line) for line in output.read_text(encoding='utf-8').splitlines()]
            reports=[json.loads(line) for line in result.stdout.splitlines() if line.startswith('{')]
        self.assertFalse(labels[0]['passed'])
        self.assertGreater(labels[0]['static_count'],0)
        self.assertTrue(labels[1]['passed'],labels[1])
        summary=next(item for item in reports if item['stage']=='muri_prefilter')
        self.assertEqual(summary['static_rejected'],1)
        self.assertEqual(summary['full_checks'],1)


if __name__=='__main__':unittest.main(verbosity=2)
