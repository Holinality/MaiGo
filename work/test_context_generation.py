import unittest
import torch
from train_syntax_v3 import ModelConfig
from generate_context_v4 import InferenceTransformer


class ContextGenerationTests(unittest.TestCase):
    def test_configuration_fit_preserves_note_roles(self):
        from configuration_fit import configuration_preserving_fit
        from plan_guidance import chart_metrics
        source='&wholebpm=120\n&first=0\n&inote_5=(120){4}1-3[4:1]/A2,4h[4:1],5b,,E\n'
        candidate='&wholebpm=120\n&first=0\n&inote_5=(120){4}2,3,4,,E\n'
        result,choice=configuration_preserving_fit(source,candidate,5)
        self.assertIn(choice['rotation'],range(8))
        self.assertEqual(chart_metrics(source,5)['slide_share'],chart_metrics(result,5)['slide_share'])
        self.assertEqual(chart_metrics(source,5)['hold_share'],chart_metrics(result,5)['hold_share'])
        self.assertEqual(chart_metrics(source,5)['touch_share'],chart_metrics(result,5)['touch_share'])

    def test_phrase_composer_keeps_shortlist_entrypoint(self):
        from generate_mct_v4 import Composer
        self.assertTrue(callable(getattr(Composer,'shortlist',None)))

    def test_quality_gate_rejects_configuration_collapse(self):
        from plan_guidance import compare_to_plan
        cells=[]
        for i in range(100):
            if i<15:cells.append(f'{i%8+1}-{(i+2)%8+1}[4:1]')
            elif i<23:cells.append(f'{i%8+1}h[4:1]')
            elif i<31:cells.append(f'A{i%8+1}')
            else:cells.append(str(i%8+1))
        chart='&first=0\n&inote_5=(120){4}'+','.join(cells)+',E\n'
        expected=dict(slide_share=.15,hold_share=.08,touch_share=.08,break_share=0.)
        self.assertFalse(compare_to_plan(chart,5,expected)[0])
        collapsed='&first=0\n&inote_5=(120){4}'+','.join('1b' for _ in range(100))+',E\n'
        fields={x['field'] for x in compare_to_plan(collapsed,5,expected)[0]}
        self.assertIn('slide_share',fields);self.assertIn('break_share',fields)

    def test_guidance_accepts_fractional_beat_positions(self):
        from plan_guidance import PlanGuidance
        predicted=torch.zeros(2,12);predicted[:,1]=.7;predicted[:,2]=.2
        guide=PlanGuidance(predicted.numpy(),[{'beat':'121/16','objects':[1]}],'dx')
        self.assertEqual(guide.events[1],1)

    def test_dashboard_routes_transformer_plan_into_official_phrase_generator(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch,MagicMock
        from contextlib import ExitStack
        import training_dashboard as d
        import generation_permits
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
            root=Path(tmp);ck=root/'trained.pt';ck.write_bytes(b'fixture');planner=root/'planner.pt';planner.write_bytes(b'fixture');audio=root/'track.mp3';audio.write_bytes(b'fixture')
            checkpoint={'path':str(ck),'schema':d.mct_v4_dashboard.TRANSFORMER_SCHEMA}
            stack.enter_context(patch.object(d.mct_v4_dashboard,'status',return_value={
                'active':False,'checkpoint':str(planner),'generation_checkpoints':[checkpoint],
                'generation_engines':[{'kind':'v5'},{'kind':'v5-transformer'}]}))
            stack.enter_context(patch.object(d.v3_dashboard,'status',return_value={'active':False}))
            stack.enter_context(patch.object(d,'generation_process',return_value=None))
            stack.enter_context(patch.object(d,'process_state',return_value=('stopped',None)))
            stack.enter_context(patch.object(generation_permits,'supports',return_value=True))
            stack.enter_context(patch.object(d,'GEN_PROCESS_PATH',root/'process.json'))
            popen=stack.enter_context(patch.object(d.subprocess,'Popen',return_value=MagicMock(pid=123)))
            stack.enter_context(patch.object(d.psutil,'Process'))
            d.psutil.Process.return_value.create_time.return_value=1.
            data=dict(engine='v5-transformer',checkpoint=str(ck),audio=str(audio),output=str(root/'output'),chart_type='dx')
            data['mode']='audio'
            self.assertTrue(d.start_generation(data)['ok'])
            command=popen.call_args.args[0]
            self.assertTrue(any(str(x).endswith('generate_mct_v4.py') for x in command))
            self.assertEqual(command[command.index('--checkpoint')+1],str(planner))
            self.assertEqual(command[command.index('--transformer-checkpoint')+1],str(ck))
            self.assertEqual(command[command.index('--chart-type')+1],'dx')
            with self.assertRaises(ValueError):d.start_generation(dict(data,checkpoint='latest'))

    def test_context_and_type_are_used(self):
        torch.manual_seed(1)
        model=InferenceTransformer(ModelConfig(d_model=32,nhead=4,encoder_layers=1,decoder_layers=1,dim_ff=64,dropout=0)).eval()
        args=dict(audio=torch.zeros(1,8,80),audio_lengths=torch.tensor([8]),global_audio=torch.zeros(1,8,80),
                  metadata=torch.zeros(1,5),bar_audio=torch.zeros(1,2,80),bar_lengths=torch.tensor([2]))
        with torch.inference_mode():
            model.configure('standard',[]);sd=model.encode_context(**args)[2]
            model.configure('dx',[]);dx=model.encode_context(**args)[2]
            self.assertFalse(torch.equal(sd,dx))
            model.set_phrase_context({'start':'12'},['1,3,'])
            self.assertTrue(model.prior)
            conditioned=model.encode_context(**args)[2]
            self.assertFalse(torch.equal(conditioned,dx))

    def test_invalid_type_rejected(self):
        model=InferenceTransformer(ModelConfig(d_model=32,nhead=4,encoder_layers=1,decoder_layers=1,dim_ff=64))
        with self.assertRaises(ValueError):model.configure('unknown',[])


if __name__=='__main__':unittest.main()
