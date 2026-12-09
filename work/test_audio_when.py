import unittest
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from audio_when import freeze, import_studio_when, map_phrase, restore_slide_budget, select_positions
from chart_schema_v3 import parse_chart
from mct_v4_core import render_chart


class AudioWhenTests(unittest.TestCase):
    def test_continuous_passage_keeps_an_attack_on_every_beat(self):
        beats = select_positions(np.ones(1000),1.,.4,8.,12)
        self.assertEqual({int(b) for b in beats},set(range(8)))
        self.assertEqual(len(beats),12)

    def test_recovery_budget_and_replacements_keep_frozen_times(self):
        segments = [dict(begin_beat=i*8,start_seconds=i*3.2,end_seconds=(i+1)*3.2)
                    for i in range(2)]
        plan = freeze(np.ones((1000,80)),segments,{'phrases':[
            dict(role='body',attacks=12),dict(role='body',attacks=12)
        ]},[5,12],0,150,[[3.2,6.4]])
        self.assertEqual([len(s['when_beats']) for s in segments],[12,5])
        self.assertEqual(plan['phrases'][1]['role'],'marked_recovery')
        shapes = [dict(events=[dict(beat=str(i),bpm=150,objects=[token]) for i in range(5)])
                  for token in ('1','2h[8:1]')]
        for donor in shapes:
            mapped = map_phrase(donor,segments[1]['when_beats'])
            mapped = [dict(event,beat=str(8+Fraction(event['beat']))) for event in mapped['events']]
            cells = parse_chart(render_chart(mapped,150,0,5,13.8),5)
            self.assertEqual([c['start'] for c in cells if c['objects']], plan['event_times'][12:])
        with self.assertRaises(ValueError):
            map_phrase(shapes[0],segments[0]['when_beats'])

    def test_import_studio_keeps_off_grid_anchors_and_silence(self):
        with TemporaryDirectory() as tmp:
            audio=Path(tmp)/'track.mp3'
            audio.write_bytes(b'audio')
            path=Path(tmp)/'when.json'
            ticks=[0,31]
            times=list(map(str,[Fraction(tick,240) for tick in ticks]))
            path.write_text(json.dumps(dict(schema='mct-studio-when/1',
                audio_sha256=hashlib.sha256(b'audio').hexdigest(),
                slot=5,level=13.8,offset='0',bpm=150,ticks_per_beat=96,anchor_ticks=ticks,
                event_times=times)),encoding='utf8')
            segments=[dict(begin_beat=i*8,start_seconds=i*3.2,end_seconds=(i+1)*3.2)
                      for i in range(2)]
            result=import_studio_when(path,audio,segments,0,150,5,13.8,6.4)
            self.assertEqual(result['event_times'],times)
            self.assertEqual(segments[0]['when_beats'],('0','31/96'))
            self.assertTrue(segments[1]['silence'])
            with self.assertRaises(ValueError):
                import_studio_when(path,audio,segments,0.1,150,5,13.8,6.4)

    def test_slide_budget_refinement_uses_only_checked_anchor_preserving_rows(self):
        from generate_mct_v4 import slide_heads
        grid=('0','2','4')
        rows=[dict(events=[dict(beat=b,bpm=150,objects=[t]) for b,t in zip(grid,tokens)])
              for tokens in (('1','2','3'),('1-5[8:1]','1-5[8:1]','3'),('1-5[8:1]','2','3'))]
        def check_many(requests):
            for text,_,_ in requests:
                times=[cell['start'] for cell in parse_chart(text,5) if cell['objects']]
                self.assertEqual(times,['0','4/5','8/5'])
            return [dict(passed=False),dict(passed=True)]
        chosen=restore_slide_budget([(0.,[rows[0]],None,None)],{0:[(0.,rows[1]),(1.,rows[2])]},
            [dict(begin_beat=0,bpm=150)],SimpleNamespace(difficulty=5,level=13.8),1,slide_heads,
            SimpleNamespace(check_many=check_many),Fraction(0))
        self.assertIs(chosen[1][0],rows[2])

    def test_slide_repair_prefers_hand_flow_only_among_checked_same_gain_rows(self):
        from unittest.mock import Mock
        from generate_mct_v4 import slide_heads
        tokens=(('1','2','3'),('1-5[8:1]','1-5[8:1]','3'),
                ('1-5[8:1]','2','3'),('5-1[8:1]','2','3'))
        rows=[dict(id=index,events=[dict(beat=beat,bpm=150,objects=[token])
                   for beat,token in zip(('0','2','4'),notes)]) for index,notes in enumerate(tokens)]
        checker=Mock();checker.check_many.return_value=[dict(passed=False),dict(passed=True),dict(passed=True)]
        hand_flow=Mock();hand_flow.replacement_cost.side_effect=lambda segments,path,index,row: -row['id']
        composer=SimpleNamespace(difficulty=5,level=13.8,hand_flow=hand_flow)
        chosen=restore_slide_budget([(0.,[rows[0]],None,None)],
                                    {0:[(float(i),row) for i,row in enumerate(rows[1:])]},
                                    [dict(begin_beat=0,bpm=150)],composer,1,slide_heads,checker,Fraction(0))
        self.assertIs(chosen[1][0],rows[3])
        self.assertEqual([call.args[-1]['id'] for call in hand_flow.replacement_cost.call_args_list],[2,3])
