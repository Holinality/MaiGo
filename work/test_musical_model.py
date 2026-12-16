import unittest
from pathlib import Path
import numpy as np
import torch
from chart_schema_v3 import parse_chart
from musical_structure import summarize,PLAN_FIELDS
from train_syntax_v3 import ModelConfig
from musical_model import MusicalChartTransformer,musical_loss


class LossMetricTests(unittest.TestCase):
    def test_reports_detached_values_without_rounding_or_missing_literal_zeros(self):
        from musical_model import loss_metric_rows
        self.assertEqual(loss_metric_rows([]),[])
        for device in ['cpu']+(['cuda'] if torch.cuda.is_available() else []):
            x=torch.tensor(.123456789012,dtype=torch.float64,device=device)
            y=torch.tensor(.3125,dtype=torch.float16,device=device)
            rows=[dict(plan=x,rhythm=0.),dict(plan=y,extra=x*2)]
            self.assertEqual(loss_metric_rows(rows),
                             [dict(plan=float(x),rhythm=0.),dict(plan=float(y),extra=float(x*2))])
            self.assertTrue(isinstance(rows[0]['plan'],torch.Tensor))

class MusicalTests(unittest.TestCase):
    def test_bar_timing_and_supervision(self):
        cells=parse_chart('&first_5=0.5\n&inote_5=(120){4}1,2,3,4,(240)5/6,7,8,Cf,E',5)
        data=summarize(cells,np.ones((1000,80),np.float32),22050,256)
        self.assertEqual(data['bar_audio'].shape,(2,80))
        self.assertTrue(np.allclose(data['rhythm_target'].sum(1),1))
        self.assertAlmostEqual(data['plan_target'][0,0],np.log1p(1),places=6)
        self.assertEqual(len(PLAN_FIELDS),12)
        self.assertGreater(data['plan_target'][1,10],0)

    def test_hierarchy_is_connected_and_targets_are_not_inputs(self):
        torch.manual_seed(3);torch.set_num_threads(2)
        model=MusicalChartTransformer(ModelConfig(d_model=32,nhead=4,encoder_layers=1,decoder_layers=1,dim_ff=64,dropout=0)).eval()
        inputs=dict(audio=torch.randn(2,32,80),audio_lengths=torch.tensor([32,28]),
                    global_audio=torch.randn(2,32,80),metadata=torch.randn(2,5),
                    previous={'token':torch.full((2,8),3)},bar_audio=torch.randn(2,10,80),bar_lengths=torch.tensor([10,3]))
        first=model(**inputs)
        # No plan targets are passed to forward. Changing supervision cannot
        # influence predictions until an optimizer updates the model.
        second=model(**inputs)
        self.assertTrue(torch.equal(first['token'],second['token']))
        changed=model(**dict(inputs,bar_audio=torch.zeros_like(inputs['bar_audio'])))
        self.assertGreater(float((first['token']-changed['token']).abs().max()),1e-7)
        valid=torch.arange(10)[None,:]<inputs['bar_lengths'][:,None]
        target=torch.full((2,8),3)
        loss,parts=musical_loss(first,target,torch.zeros(2,10,12),torch.full((2,10,16),1/16),valid)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(model.section_encoder.layers[0].linear1.weight.grad.abs().sum()),0)
        self.assertGreater(float(model.bar_project.weight.grad.abs().sum()),0)
        self.assertEqual(set(parts),{'token','plan','rhythm','joint','constraint'})

if __name__=='__main__':unittest.main()
