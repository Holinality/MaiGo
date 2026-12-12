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
            dashboard_process=stack.enter_context(patch.object(d,'subprocess',wraps=d.subprocess))
            popen=dashboard_process.Popen
            popen.return_value=MagicMock(pid=123)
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
            local_model=root/'mert';local_model.mkdir()
            with self.assertRaisesRegex(ValueError,'官方 MERT'):
                d.start_generation(dict(data,mert_model=str(local_model)))
            (local_model/'config.json').write_text('{}',encoding='utf-8')
            (local_model/'preprocessor_config.json').write_text('{}',encoding='utf-8')
            (local_model/'pytorch_model.bin').write_bytes(b'fixture encoder weights')
            from mert_audio import _local_model_sha256
            checkpoint['mert_local_model_sha256']=_local_model_sha256(local_model)
            with self.assertRaisesRegex(ValueError,'使用的本地 MERT'):
                d.start_generation(data)
            self.assertTrue(d.start_generation(dict(data,mert_model=str(local_model)))['ok'])
            local_command=popen.call_args.args[0]
            self.assertEqual(local_command[local_command.index('--mert-model')+1],str(local_model.resolve()))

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

    def test_fractional_offset_and_window_boundary_preserve_sustain_timing(self):
        from learning_profile_v4 import ENHANCED_PROFILE
        model=InferenceTransformer(ModelConfig(d_model=32,nhead=4,encoder_layers=1,
                                                decoder_layers=1,dim_ff=64),ENHANCED_PROFILE)
        model.configure('dx',[])
        model.set_sustain_timing('1/3',120.)
        played=['1h[4:1],']
        model.set_phrase_context({'start':'1/3'},played)
        self.assertEqual(model.sustain_length,0)
        model.set_phrase_context({'start':'2/3'},played)
        self.assertEqual(model.sustain_length,1)
        model.set_phrase_context({'start':'5/6'},played)
        self.assertEqual(model.sustain_length,0)

    def test_mert_song_plan_matches_full_context_across_windows(self):
        from unittest.mock import patch
        from context_transformer_v4 import MERTModelConfig
        from generate_context_v4 import InferenceTransformer060
        from learning_profile_v4 import ENHANCED_PROFILE
        from musical_structure import MULTISCALE_AUDIO_WIDTH
        from plan_context_policy import AUDIO_PLAN_CONTEXT

        torch.manual_seed(7)
        model = InferenceTransformer060(
            MERTModelConfig(d_model=32, nhead=4, encoder_layers=1, decoder_layers=1,
                            dim_ff=64, dropout=0), learning_profile=ENHANCED_PROFILE,
            plan_context_policy=AUDIO_PLAN_CONTEXT).eval()
        model.configure('dx', [])
        model.set_section_roles([3, 10, 10, 4])
        local = torch.randn(300, 1024).numpy()
        song = torch.randn(16, 1024).numpy()
        model.set_mert_features(local, song)
        model.set_mert_bar_features([(0, 1), (1, 2), (2, 3), (3, 4)])
        audio_inputs = dict(global_audio=torch.randn(1, 8, 80),
                            bar_audio=torch.randn(1, 4, MULTISCALE_AUDIO_WIDTH),
                            bar_lengths=torch.tensor([4]))
        windows = [dict(audio_inputs, audio=torch.randn(1, length, 80),
                        audio_lengths=torch.tensor([length]), metadata=torch.randn(1, 5))
                   for length in (16, 24)]
        with torch.inference_mode():
            model.mert_local_plan_gate.fill_(0.4)
            model.mert_plan_bias.weight.normal_(std=0.1)
            model.phrase_plan_embedding.weight.normal_(std=0.1)
            full_song = dict(global_mert=torch.as_tensor(model.mert_global[None]),
                             global_mert_lengths=torch.tensor([len(song)]),
                             **model.mert_bar_inputs(4))
            expected = []
            for start, inputs in enumerate(windows):
                model.set_phrase_context(dict(start=str(start)), ['1,3,'] if start else [])
                local, _ = model.mert_window(start, start + 1)
                expected.append(model.encode_context(
                    **inputs, **full_song, mert_audio=torch.as_tensor(local[None]),
                    mert_lengths=torch.tensor([len(local)]))[2])
            with (patch.object(model.mert_encoder, 'forward', wraps=model.mert_encoder.forward) as local_encoder,
                  patch.object(model.mert_global_encoder, 'forward', wraps=model.mert_global_encoder.forward) as global_encoder,
                  patch.object(model.mert_bar_encoder, 'forward', wraps=model.mert_bar_encoder.forward) as bar_encoder):
                shared = model.prepare_song_plan(4)
                for start, inputs in enumerate(windows):
                    model.set_phrase_context(dict(start=str(start)), ['1,3,'] if start else [])
                    torch.testing.assert_close(model.predict_plan(shared, **inputs), expected[start], rtol=0, atol=0)
                self.assertEqual(local_encoder.call_count, 0)
                self.assertEqual(global_encoder.call_count, 1)
                self.assertEqual(bar_encoder.call_count, 1)

    def test_invalid_type_rejected(self):
        model=InferenceTransformer(ModelConfig(d_model=32,nhead=4,encoder_layers=1,decoder_layers=1,dim_ff=64))
        with self.assertRaises(ValueError):model.configure('unknown',[])


if __name__=='__main__':unittest.main()
