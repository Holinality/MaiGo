"""Musical returns on a fixed beat clock should change sides before rotating."""
import copy
from fractions import Fraction
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from chart_geometry_v4 import transform_text
from hand_flow import HandFlow
from phrase_dialogue import HALF_TURN, LEFT_RIGHT
from phrase_memory import PhraseMemory, _links
from tempo_playability import TempoGuard


def row(tag, tokens):
    return dict(id=tag, beats=8, y=np.zeros(16), events=[
        dict(beat=str(i),bpm=120,objects=note.split('/')) for i,note in enumerate(tokens)])


def example():
    segments=[]
    for i in range(2):
        origin = 8*i+Fraction(1,16)
        cells = [dict(beat=str(origin+j), end_beat=str(origin+j+1), start=str((origin+j)/2),
                      end=str((origin+j+1)/2), bpm=120, objects=['ignored']) for j in range(8)]
        segments.append(dict(start_seconds=float(origin/2),end_seconds=float(origin/2)+4,
                             begin_beat=i*8,bpm=120,source_events=cells,cells=cells))
    mem=PhraseMemory(np.zeros((300,78)),segments,[],np.zeros(300),32)
    mem.links[1]=(0,.75,1.)
    composer=SimpleNamespace(tempo_guard=TempoGuard(segments,13.5),
                             hand_flow=HandFlow(performance=True),ys=np.ones(16),
                             strain_limits=np.array([20.,40.]))
    return mem,composer


def options(mem,composer,source,tail,banned=()):
    return mem.fit_returns(1,[(0,[source],{},{})],[(1,tail)],composer,np.zeros(16),set(banned))


class MirrorRecallTests(unittest.TestCase):
    def test_adjacent_response_beats_a_distant_match_only_with_opening_evidence(self):
        pulse=np.array([1.,0.])
        p=np.array([.9,np.sqrt(.19)])
        q=np.array([.4,np.sqrt(.84)])
        profiles=[('chorus',4.,p,pulse),('chorus',4.,q,pulse),('chorus',4.,pulse,pulse)]
        beat=tuple(range(8))
        self.assertEqual(_links(profiles,[beat]*3)[2][0],1)
        shifted=(0,1.5,*range(2,8))
        self.assertEqual(_links(profiles,[beat,shifted,beat])[2][0],0)

    def test_aligned_recall_prefers_mirror_then_half_turn_over_same_side(self):
        mem,_=example()
        source=row('first','12342567')
        def variant(pose):
            return row(str(pose),[transform_text(t,*pose) for t in '1234']+list('2583'))
        mirror,turn,same=map(variant,[LEFT_RIGHT,HALF_TURN,(0,False)])
        self.assertLess(mem.cost(1,[source],mirror),mem.cost(1,[source],turn))
        self.assertLess(mem.cost(1,[source],turn),mem.cost(1,[source],same))
        self.assertEqual(mem.report([source,mirror])['phrases'][0]['opening_pose'],'left_right')
        self.assertEqual(mem.clocks[0],tuple(range(8)))
        tiled=row('twice','12342345')
        self.assertGreater(mem.tiling_cost(0,[],tiled),-.25)
        mirrored=row('reflected','12348765')
        half=row('rotated','12345678')
        self.assertLess(mem.tiling_cost(0,[],mirrored),mem.tiling_cost(0,[],half))
        self.assertLess(mem.tiling_cost(0,[],half),mem.tiling_cost(0,[],tiled))
        accent=row('accent',['1','2','3','4','1b','2','3','4'])
        self.assertEqual(mem.tiling_cost(0,[],accent),0.)

    def test_preserve_clock_and_cadence_on_mirrored_return(self):
        mem,composer=example()
        source=row('hook',['3x<5[8:1]','2','1x>3[8:1]','5','4/6','2/4','3/5','4b/6b'])
        tail=row('answer','34657234')
        snapshot=copy.deepcopy(source['events'])
        emitted=options(mem,composer,source,tail)
        proposals={v['bar_return']['placement']:(cost,v) for cost,v in emitted
                   if v['bar_return']['beats']==4}
        cost,mirror=proposals['left_right']
        self.assertLess(cost,proposals['rotation_180'][0])
        self.assertEqual([e['objects'] for e in mirror['events'][:4]],
                         [[transform_text(e['objects'][0],*LEFT_RIGHT)] for e in snapshot[:4]])
        self.assertEqual(mirror['events'][4:],tail['events'][4:])
        self.assertEqual([e['beat'] for e in mirror['events']],list('01234567'))
        self.assertEqual(source['events'],snapshot)
        self.assertTrue(any(v['bar_return']['beats']==8 and v['bar_return']['placement']=='left_right'
                            for _,v in emitted))
        self.assertFalse(any(v['id']==mirror['id'] for _,v in options(mem,composer,source,tail,[mirror['id']])))

    def test_mirror_drops_out_when_unsafe_or_off_clock(self):
        mem,composer=example()
        source=row('hook','12345678')
        tail=row('answer','43218756')
        def effort(i,segment,candidate):
            return 3. if candidate.get('bar_return',{}).get('placement')=='left_right' else .1
        with patch.object(composer.hand_flow,'selection_cost',side_effect=effort):
            poses=[v['bar_return']['placement'] for _,v in options(mem,composer,source,tail)]
        self.assertNotIn('left_right',poses)
        self.assertIn('rotation_180',poses)
        mem.segments[1]['source_events'][1]['beat']='19/2'
        self.assertFalse(options(mem,composer,source,tail))

    def test_never_split_a_crossing_hold_and_never_force_repeated_touches(self):
        mem,composer=example()
        source=row('hook',['1','2','3','4h[4:2]','5','6','7','8'])
        tail=row('answer','23456534')
        cuts=[v['bar_return']['beats'] for _,v in options(mem,composer,source,tail)]
        self.assertNotIn(4,cuts)
        self.assertIn(6,cuts)
        dense=row('touch',['B1','B2','B3','4','5','6','7','8'])
        self.assertFalse(options(mem,composer,dense,tail))


if __name__=='__main__':
    unittest.main()
