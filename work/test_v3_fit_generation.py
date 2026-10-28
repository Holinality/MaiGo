import unittest
from fractions import Fraction as F
import numpy as np
import torch
from chart_schema_v3 import ALPHABET,VOCAB_SIZE,parse_chart
from generate_syntax_v3 import (apply_fit_metadata,audio_skeleton,choose_audio_events,
                                conflict_starts,fit_candidate,patch_conflicts,sample_cell)

class ScriptedModel:
    """Deterministic decoder fixture; never presented as trained-model quality."""
    def encode_context(self,**kwargs):
        return torch.zeros(1,1,4),torch.zeros(1,1,dtype=torch.bool),None,None
    def decode_events(self,memory,padding,previous):
        ids=previous['token'];logits=torch.full((1,ids.shape[1],VOCAB_SIZE),-1000.)
        char=',' if int(ids[0,-1])==ALPHABET.index('1')+3 else '1'
        logits[0,-1,ALPHABET.index(char)+3]=1000
        return {'token':logits}

class FitGenerationTests(unittest.TestCase):
    def test_fit_metadata_overrides_level_and_all_effective_first_fields(self):
        source='&first=0.1\n&first_5=0.2\n&lv_5=11\n&inote_5=(120){4}1,E\n'
        result=apply_fit_metadata(source,5,12.7,-0.35)
        self.assertIn('&lv_5=12.7',result)
        self.assertIn('&first=-0.35',result)
        self.assertIn('&first_5=-0.35',result)
        self.assertEqual(parse_chart(result,5)[0]['start'],'-7/20')

    def test_fit_metadata_inserts_missing_first(self):
        source='&lv_5=12\n&inote_5=(120){4}1,E\n'
        result=apply_fit_metadata(source,5,12,1.25)
        self.assertIn('&first=1.25\n&inote_5=',result)

    def test_fit_changes_notes_but_keeps_all_attack_times(self):
        source='&first=0\n&first_5=0.25\n&inote_5=(120){4}2,,3,,(240)4,,,5,E\n'
        output=fit_candidate(ScriptedModel(),np.ones((600,80),np.float32),source,5,12,torch.device('cpu'),42)
        before=parse_chart(source,5);after=parse_chart(output,5)
        self.assertEqual([c['start'] for c in before if c['objects']],[c['start'] for c in after if c['objects']])
        self.assertEqual([c['end'] for c in before],[c['end'] for c in after])
        self.assertTrue(all(c['objects'][0]['text']=='1' for c in after if c['objects']))

    def test_audio_planner_builds_parseable_onset_aligned_skeleton(self):
        audio=np.zeros((900,80),np.float32)
        audio[:,77]=.1
        audio[[80,160,240,320,400,480,560,640,720,800],76]=np.log1p(4)
        plan=np.zeros((8,12),np.float32)
        rhythm=np.zeros((8,16),np.float32)
        steps,_=choose_audio_events(audio,120,.25,12,5,plan,rhythm)
        # Zero plan logits intentionally request the learned density floor;
        # level must not be reintroduced as a handwritten density prior.
        self.assertGreater(len(steps),4)
        source=audio_skeleton('fixture',120,.25,12,5,len(audio)*512/22050,set(steps))
        cells=parse_chart(source,5)
        attacks=[c for c in cells if c['objects']]
        self.assertEqual(len(attacks),len(steps))
        expected=.25+min(steps)*(60/120/4)
        self.assertAlmostEqual(float(F(attacks[0]['start'])),expected,places=6)

    def test_checker_time_targets_only_conflicting_neighbourhood(self):
        source='&first=0\n&inote_5=(120){4}1-5[4:1],,2,,3h[4:1],,4,,5,E\n'
        targets=conflict_starts(source,5,[{'time':1.0,'type':'TapOnSlide'}])
        self.assertTrue(targets)
        patched=patch_conflicts(source,5,targets)
        before=parse_chart(source,5);after=parse_chart(patched,5)
        self.assertEqual([c['start'] for c in before if c['objects']],[c['start'] for c in after if c['objects']])
        self.assertEqual(len(before),len(after))
        self.assertEqual(before[-1]['text'],after[-1]['text'])
        self.assertLess(sum(o['kind'] in ('slide','hold') for c in after for o in c['objects']),2)

if __name__=='__main__':unittest.main()
