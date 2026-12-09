"""Geometry priorities follow recorded attacks, including actual slice joins."""
from fractions import Fraction
import unittest

import numpy as np
import torch
from chart_geometry_v4 import augment_item, transform_text
from chart_schema_v3 import ALPHABET, VOCAB_SIZE, encode
from context_objective_version import (ARTICULATION_OBJECTIVE_VERSION, OBJECTIVE_VERSION,
                                       SAMPLE_QUALITY_OBJECTIVE)
from context_training_loss import context_loss, hand_flow_losses, hand_reach_loss
from training_hand_flow import annotate_reach_pairs, annotate_windows, window_geometry


class ReachPairTests(unittest.TestCase):
    def setUp(self):
        self.records=[dict(chart='song',difficulty=5,start='0',end='1/4',text='(120){16}1h[4:2],2,E'),
                      dict(chart='song',difficulty=5,start='1/4',end='3/8',text='(120){16}3,E')]
        annotate_reach_pairs(self.records)

    def test_only_visible_short_reaches_are_labelled_across_contiguous_windows(self):
        pairs=self.records[1]['hand_reach_pairs']
        self.assertEqual({pair.alternative for pair in pairs},{5,6,7})
        self.assertTrue(all((pair.authored,pair.free_keys,pair.held_key)==(3,(2,),1) for pair in pairs))
        self.assertTrue(all(pair.prior_tokens>0 and pair.extra_sectors>=2 for pair in pairs))
        gap=dict(self.records[1],start='7/8',end='1')
        annotate_reach_pairs([self.records[0],gap])
        self.assertEqual(gap['hand_reach_pairs'],[])
        complex_record=dict(chart='song',difficulty=5,start='0',end='1/2',
                            text='(120){16}1h[4:2],2-6[4:1],2,3,E')
        annotate_reach_pairs([complex_record])
        self.assertEqual(complex_record['hand_reach_pairs'],[])
        occupied_chord=dict(chart='song',difficulty=5,start='0',end='3/8',
                            text='(120){16}8h[8:1],1/2,3,E')
        annotate_reach_pairs([occupied_chord])
        self.assertEqual(occupied_chord['hand_reach_pairs'],[])

    def test_geometry_transform_preserves_the_same_pair_evidence_in_all_d8_views(self):
        row=self.records[1]
        item=dict(tokens=encode(row['text']),prior_phrase=encode(self.records[0]['text']),
                  reference_phrase=[],forbidden_tokens=[],hand_reach_pairs=row['hand_reach_pairs'])
        for rotation in range(8):
            for mirror in (False,True):
                with self.subTest(rotation=rotation,mirror=mirror):
                    transformed=[dict(record,text=transform_text(record['text'],rotation,mirror))
                                 for record in self.records]
                    annotate_reach_pairs(transformed)
                    augmented=augment_item(item,rotation,mirror)
                    self.assertEqual(set(augmented['hand_reach_pairs']),set(transformed[1]['hand_reach_pairs']))

    def test_collation_masks_causal_prefixes_and_keeps_ranking_gradients_local(self):
        from context_dataset_v4 import collate
        text='(120){16}1/3,2,6,E'
        row=dict(chart='chord',difficulty=5,start='0',end='3/8',text=text)
        annotate_reach_pairs([row])
        pairs=row['hand_reach_pairs']
        self.assertTrue(pairs)
        target=encode(text)
        position=pairs[0].position
        item=dict(tokens=target,forbidden_tokens=[],audio=np.ones((8,80),np.float32),
                  global_audio=np.ones((8,80),np.float32),metadata=[.5]*5,chart_type=1,
                  prior_phrase=[],reference_phrase=[],section_roles=[],hand_reach_pairs=pairs)
        batch=collate([item,dict(item,target_prefix=position+1),dict(item,tokens=[3,2],hand_reach_pairs=[])])
        self.assertFalse(batch['hand_reach_pairs'][1:,...,2].any())
        logits=torch.zeros(3,len(target),VOCAB_SIZE,requires_grad=True)
        rank=hand_reach_loss(logits,batch['target'],batch['hand_reach_pairs'])
        rank.backward()
        self.assertGreater(rank.item(),0.)
        self.assertLess(logits.grad[0,position,target[position]].item(),0.)
        self.assertGreater(logits.grad[0,position,ALPHABET.index(str(pairs[0].alternative))+3].item(),0.)
        self.assertEqual(torch.count_nonzero(logits.grad[1:]).item(),0)

    def test_gap_and_first_retained_slice_respect_active_source_slides(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as directory:
            chart=Path(directory)/'maidata.txt'
            chart.write_text('&first=0\n&inote_5=(120){4}1-5[1.1##2],,{16}5/7,6,E\n',encoding='utf-8')
            earlier=dict(chart=str(chart),difficulty=5,start='0',end='1/2',text='(120){4}1-5[1.1##2],E')
            retained=dict(chart=str(chart),difficulty=5,start='1',end='5/4',text='(120){16}5/7,6,E')
            annotate_reach_pairs([retained])
            self.assertTrue(retained['hand_reach_pairs'])
            for records in ([retained],[earlier,retained]):
                annotate_reach_pairs(records,check_source_gaps=True)
                self.assertEqual(retained['hand_reach_pairs'],[])

    def test_adjacent_doubles_do_not_reliably_locate_both_hands(self):
        row=dict(chart='adjacent',difficulty=5,start='0',end='1/4',text='(120){16}1/2,1,E')
        annotate_reach_pairs([row])
        self.assertEqual(row['hand_reach_pairs'],[])

    def test_prior_dropout_removes_cross_window_pairs_in_dataset(self):
        from unittest.mock import patch
        from context_dataset_v4 import ContextDataset
        from train_syntax_v3 import SyntaxDataset

        row=dict(self.records[1],audio_sha256='fixture',prior_tokens=encode(self.records[0]['text']),
                 chart_type='dx',catalog={},hand_flow_positions=[],hand_flow_boundary=[])
        dataset=object.__new__(ContextDataset)
        dataset.records=[row];dataset.split='train';dataset.epoch=1
        dataset.geometry_policy='unaugmented-v1';dataset.causal_prefix_policy='off'
        base=dict(tokens=encode(row['text']),forbidden_tokens=[])
        with patch.object(SyntaxDataset,'__getitem__',return_value=base),patch.object(
                dataset,'reference',return_value=None),patch('training_schedule.context_input_dropout',return_value=(False,False)):
            self.assertTrue(dataset[0]['hand_reach_pairs'])
        with patch.object(SyntaxDataset,'__getitem__',return_value=base),patch.object(
                dataset,'reference',return_value=None),patch('training_schedule.context_input_dropout',return_value=(False,True)):
            self.assertEqual(dataset[0]['hand_reach_pairs'],[])

    def test_new_objective_adds_weighted_rank_and_old_sample_quality_ignores_it(self):
        pair=self.records[1]['hand_reach_pairs'][0]
        gt=encode(self.records[1]['text'])
        alternatives=torch.tensor([[[pair.position,ALPHABET.index(str(pair.alternative))+3,pair.extra_sectors]]])
        logits=torch.zeros(1,len(gt),VOCAB_SIZE)
        plan=torch.zeros(1,1,12)
        inputs=dict(predictions=dict(token=logits,plan=plan,rhythm=torch.zeros(1,1,16)),
                    target=torch.tensor([gt]),plan_target=plan,rhythm_target=torch.zeros(1,1,16),
                    plan_valid=torch.tensor([[True]]),hand_reach_pairs=alternatives)
        old,parts=context_loss(**inputs,objective_version=SAMPLE_QUALITY_OBJECTIVE)
        new,new_parts=context_loss(**inputs)
        self.assertNotIn('hand_reach',parts)
        self.assertGreater(new_parts['hand_reach'],0.)
        self.assertAlmostEqual((new-old).item(),.12*new_parts['hand_reach'],places=5)
        half,_=context_loss(**inputs,quality_weights=torch.tensor([.5]))
        torch.testing.assert_close(half,.5*new)


class GeometryFlowTests(unittest.TestCase):
    def test_marks_keys_never_control_or_duration_digits(self):
        text = '(180){8}1h[8:3]/3,4V27[4:1],A6,,,D4/7,E'
        positions, boundary, last = window_geometry(text, '0', Fraction(-1, 3))
        self.assertEqual(''.join(text[i] for i in positions), '13427647')
        self.assertEqual(''.join(text[i] for i in boundary), '134276')
        self.assertEqual(last, Fraction(5, 6))

    def test_contiguous_windows_get_prior_contact_but_gaps_and_charts_do_not(self):
        records = [
            dict(chart='one', difficulty=5, start='0', end='1/3', text='(180){8}1/2,E'),
            dict(chart='one', difficulty=5, start='1/3', end='2/3', text='(180){8}3,E'),
            dict(chart='one', difficulty=5, start='1', end='4/3', text='(180){8}4,E'),
            dict(chart='two', difficulty=5, start='1/3', end='2/3', text='(180){8}5,E'),
        ]
        annotate_windows(records[::-1])
        self.assertEqual(records[1]['hand_flow_boundary'], [8])
        self.assertTrue(all(not records[i]['hand_flow_boundary'] for i in (0, 2, 3)))

    def test_timed_joins_are_supervised_and_padding_silence_stays_out(self):
        plan = torch.zeros(1, 4, 12)
        plan[0, :, 0] = torch.tensor([1., 1., 0., 1.])
        plan[0, 1, 8] = .8  # A real change remains positive supervision.
        predicted = torch.zeros_like(plan, requires_grad=True)
        logits = torch.zeros(1, 4, VOCAB_SIZE, requires_grad=True)
        target = torch.tensor([[4, 5, 10, 0]])
        weight = torch.tensor([[0., 2., 1., 0.]])
        flow, geometry = hand_flow_losses(predicted, plan, torch.tensor([[True, True, True, False]]),
                                           logits, target, weight)
        self.assertGreater(flow.item(), 0.)
        (flow + geometry).backward()
        self.assertLess(predicted.grad[0, 1, 8].item(), 0.)
        self.assertTrue(torch.equal(predicted.grad[0, 2:], torch.zeros(2, 12)))
        self.assertEqual(logits.grad[0, 0].abs().sum().item(), 0.)
        self.assertAlmostEqual(logits.grad[0, 1, 5].item() / logits.grad[0, 2, 10].item(), 2.)

    def test_current_loss_penalizes_proven_forbidden_keys_while_050_ignores_new_targets(self):
        token = ALPHABET.index('2') + 3
        predicted = dict(plan=torch.zeros(1, 2, 12), rhythm=torch.zeros(1, 2, 16),
                         token=torch.zeros(1, 1, VOCAB_SIZE))
        forbid = torch.zeros_like(predicted['token'], dtype=torch.bool)
        forbid[0, 0, token] = True
        inputs = dict(predictions=predicted, target=torch.tensor([[ALPHABET.index('1') + 3]]),
                      plan_target=torch.zeros_like(predicted['plan']),
                      rhythm_target=torch.zeros_like(predicted['rhythm']),
                      plan_valid=torch.ones(1, 2, dtype=torch.bool), forbidden_tokens=forbid)
        baseline, older = context_loss(**inputs, objective_version=ARTICULATION_OBJECTIVE_VERSION)
        baseline_with_flow, _ = context_loss(**inputs, objective_version=ARTICULATION_OBJECTIVE_VERSION,
                                             hand_flow_weights=torch.ones(1, 1))
        current, revised = context_loss(**inputs, objective_version=OBJECTIVE_VERSION)
        self.assertEqual(baseline.item(), baseline_with_flow.item())
        self.assertIn('phrase_articulation', older)
        self.assertNotIn('hand_geometry', older)
        self.assertIn('hand_geometry', revised)
        self.assertGreater(current.item(), baseline.item())


if __name__ == '__main__':
    unittest.main()
