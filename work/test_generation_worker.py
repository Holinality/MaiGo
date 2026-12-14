import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from generation_worker import outcome


class OutcomeTests(unittest.TestCase):
    def test_baseline_generation_auto_pauses_and_uses_cpu(self):
        import training_dashboard as dashboard
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);audio=root/'song.mp3';audio.write_bytes(b'audio')
            checkpoint=root/'planner.pt';checkpoint.write_bytes(b'planner')
            job=root/'training';job.mkdir()
            running=dict(active=True,job_folder=str(job),checkpoint=str(checkpoint),
                         progress=dict(operation='transformer-both',state='running'))
            paused={**running,'progress':dict(operation='transformer-both',state='paused')}
            states=iter((running,running,paused))
            launched={}
            def popen(command,**kwargs):launched['command']=command;return SimpleNamespace(pid=123)
            fake_process=SimpleNamespace(create_time=lambda:456.)
            launch=SimpleNamespace(Popen=popen,STDOUT=dashboard.subprocess.STDOUT,
                                   DEVNULL=dashboard.subprocess.DEVNULL)
            with patch.object(dashboard,'ROOT',root),patch.object(dashboard,'OUTPUT',root/'out'),\
                 patch.object(dashboard,'GEN_PROCESS_PATH',root/'generation.json'),\
                 patch.object(dashboard.mct_v4_dashboard,'status',side_effect=lambda:next(states)),\
                 patch.object(dashboard.mct_v4_dashboard,'action',side_effect=lambda *_:
                     dashboard.mct_v4_dashboard.atomic(job/'control.json',{'action':'pause'})) as action,\
                 patch.object(dashboard.v3_dashboard,'status',return_value={'active':False}),\
                 patch.object(dashboard,'generation_process',return_value=None),\
                 patch.object(dashboard,'process_state',return_value=('stopped',None)),\
                 patch.object(dashboard,'subprocess',launch),\
                 patch.object(dashboard.psutil,'Process',return_value=fake_process):
                result=dashboard.start_generation(dict(engine='v4',audio=str(audio),mode='audio',
                    difficulty=5,level=12,bpm='',offset='',checkpoint='latest',chart_type='standard'))
            self.assertTrue(result['ok']);action.assert_called_once_with('pause',{})
            self.assertIn('--device',launched['command']);self.assertIn('cpu',launched['command'])
            self.assertIn('--resume-control',launched['command'])
            self.assertEqual(launched['command'][launched['command'].index('--chart-type')+1],'standard')
            record=json.loads((root/'generation.json').read_text(encoding='utf-8'))
            self.assertTrue(record['auto_paused_training'])
            self.assertEqual(launched['command'][launched['command'].index('--resume-revision')+1],
                             record['resume_revision'])

    def test_preview_never_claims_user_pause_or_pending_control(self):
        import training_dashboard as dashboard
        with tempfile.TemporaryDirectory() as tmp, patch.object(dashboard.mct_v4_dashboard, 'action') as action:
            path = Path(tmp) / 'control.json'
            for state, request in [('running', 'stop'), ('paused', 'stop'), ('running', 'pause'),
                                   ('paused', 'run'), ('running', 'unknown')]:
                with self.subTest(state=state, request=request):
                    dashboard.mct_v4_dashboard.atomic(path, {'action': request})
                    with self.assertRaises(RuntimeError):
                        dashboard.preview_pause(dict(job_folder=tmp, progress=dict(state=state)))
                    self.assertEqual(dashboard.read_json(path)['action'], request)
            dashboard.mct_v4_dashboard.atomic(path, {'action': 'pause'})
            self.assertEqual(dashboard.preview_pause(dict(job_folder=tmp, progress=dict(state='paused'))),
                             (None, None))
            action.assert_not_called()

    def test_new_user_control_wins_even_when_it_is_another_pause(self):
        from generation_worker import atomic_json, control_request, resume_generation_pause
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'control.json'
            for request in ['pause', 'stop', 'run']:
                with self.subTest(request=request):
                    atomic_json(path, {'action': 'pause'})
                    _, original = control_request(path)
                    atomic_json(path, {'action': request})
                    self.assertFalse(resume_generation_pause(path, original, 'baseline_generation_stopped'))
                    self.assertEqual(json.loads(path.read_text(encoding='utf-8')), {'action': request})

    def test_worker_rejects_stale_pause_even_before_child_launch(self):
        import generation_worker as worker
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            control = root / 'control.json'
            worker.atomic_json(control, {'action':'pause'})
            _, original = worker.control_request(control)
            worker.atomic_json(control, {'action':'pause'})
            argv = ['worker', '--output', str(root/'maidata.txt'), '--resume-control', str(control),
                    '--resume-revision', original, '--', 'fake-command']
            with patch('sys.argv', argv), patch.object(worker.subprocess,'Popen',return_value=SimpleNamespace(wait=lambda:1)):
                with self.assertRaises(SystemExit):
                    worker.main()
            self.assertEqual(worker.control_request(control)[0], 'pause')
            result = json.loads((root/'generation-result.json').read_text(encoding='utf-8'))
            self.assertFalse(result['training_resumed'])

    def test_invalid_generation_input_does_not_pause_training(self):
        import training_dashboard as dashboard
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);audio=root/'song.mp3';audio.write_bytes(b'audio')
            checkpoint=root/'planner.pt';checkpoint.write_bytes(b'planner')
            running=dict(active=True,job_folder=str(root/'training'),checkpoint=str(checkpoint),
                         progress=dict(operation='transformer',state='running'))
            with patch.object(dashboard,'ROOT',root),patch.object(dashboard,'OUTPUT',root/'out'),\
                 patch.object(dashboard.mct_v4_dashboard,'status',return_value=running),\
                 patch.object(dashboard.mct_v4_dashboard,'action') as action,\
                 patch.object(dashboard.v3_dashboard,'status',return_value={'active':False}),\
                 patch.object(dashboard,'generation_process',return_value=None),\
                 patch.object(dashboard,'process_state',return_value=('stopped',None)):
                with self.assertRaises(ValueError):
                    dashboard.start_generation(dict(engine='v4',audio=str(audio),mode='audio',
                        difficulty=5,level=12,bpm='',offset='',checkpoint='latest',seed=-1))
            action.assert_not_called()

    def test_pause_timeout_restores_training_control(self):
        import training_dashboard as dashboard
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);audio=root/'song.mp3';audio.write_bytes(b'audio')
            checkpoint=root/'planner.pt';checkpoint.write_bytes(b'planner')
            job=root/'training';job.mkdir();control=job/'control.json'
            running=dict(active=True,job_folder=str(job),checkpoint=str(checkpoint),
                         progress=dict(operation='transformer',state='running'))
            def pause(action,data):
                self.assertEqual(action,'pause')
                control.write_text(json.dumps({'action':'pause'}),encoding='utf-8')
            with patch.object(dashboard,'ROOT',root),patch.object(dashboard,'OUTPUT',root/'out'),\
                 patch.object(dashboard.mct_v4_dashboard,'status',return_value=running),\
                 patch.object(dashboard.mct_v4_dashboard,'action',side_effect=pause),\
                 patch.object(dashboard.v3_dashboard,'status',return_value={'active':False}),\
                 patch.object(dashboard,'generation_process',return_value=None),\
                 patch.object(dashboard,'process_state',return_value=('stopped',None)),\
                 patch.object(dashboard.time,'monotonic',side_effect=[0,31]):
                with self.assertRaisesRegex(RuntimeError,'30 秒'):
                    dashboard.start_generation(dict(engine='v4',audio=str(audio),mode='audio',
                        difficulty=5,level=12,bpm='',offset='',checkpoint='latest'))
            self.assertEqual(json.loads(control.read_text(encoding='utf-8'))['action'],'run')

    def test_publication_status_reuses_digest_until_files_change(self):
        import training_dashboard as dashboard
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);output=root/'maidata.txt';audio=root/'track.mp3';report=root/'report.json'
            output.write_text('E',encoding='utf-8');audio.write_bytes(b'audio');report.write_text('{}',encoding='utf-8')
            (root/'publication-receipt.json').write_text(json.dumps(dict(audio=str(audio),validation_report=str(report))),encoding='utf-8')
            dashboard.PUBLICATION_CACHE.clear()
            with patch('generation_permits.verify_publication',return_value=True) as verify:
                self.assertTrue(dashboard.publication_ready(output))
                self.assertTrue(dashboard.publication_ready(output))
                self.assertEqual(verify.call_count,1)
                audio.write_bytes(b'changed audio')
                self.assertTrue(dashboard.publication_ready(output))
                self.assertEqual(verify.call_count,2)
            dashboard.PUBLICATION_CACHE.clear()

    def test_generation_worker_resumes_only_its_paused_training(self):
        import generation_worker
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);output=root/'maidata.txt';control=root/'control.json'
            control.write_text(json.dumps({'action':'pause'}),encoding='utf-8')
            child=SimpleNamespace(wait=lambda:1)
            argv=['worker','--output',str(output),'--resume-control',str(control),'--','fake-command']
            with patch('sys.argv',argv),patch.object(generation_worker.subprocess,'Popen',return_value=child):
                with self.assertRaises(SystemExit):generation_worker.main()
            self.assertEqual(json.loads(control.read_text(encoding='utf-8'))['action'],'run')

    def test_dashboard_missing_package_cannot_be_completed(self):
        from unittest.mock import patch
        import training_dashboard as dashboard
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/'maidata.txt'
            record=dict(output=str(output),engine='v4')
            def read(path,default):
                if path==dashboard.GEN_PROCESS_PATH:return record
                if Path(path).name=='composition.json':return dict(passed=True,audio=str(Path(tmp)/'track.mp3'))
                if Path(path).name=='generation-result.json':return dict(state='completed')
                return default
            with patch.object(dashboard,'generation_process',return_value=None),patch.object(dashboard,'read_json',side_effect=read),patch.object(dashboard,'read_tail',return_value=''):
                state=dashboard.generation_info()
                self.assertEqual(state['state'],'failed')
                self.assertFalse(state['output_ready'])

    def test_exit_zero_without_package_is_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(outcome(Path(tmp)/'maidata.txt',0)['state'],'failed')

    def test_rejection_is_not_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'composition.json').write_text(json.dumps(dict(passed=False,reason='constraint')),encoding='utf-8')
            self.assertEqual(outcome(root/'maidata.txt',2)['state'],'rejected')

    def test_report_alone_is_not_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);audio=root/'track.mp3';output=root/'maidata.txt'
            (root/'composition.json').write_text(json.dumps(dict(passed=True,audio=str(audio))),encoding='utf-8')
            output.write_text('E',encoding='utf-8')
            self.assertEqual(outcome(output,0)['state'],'failed')
            audio.write_bytes(b'test')
            self.assertEqual(outcome(output,0)['state'],'completed')
            self.assertEqual(outcome(output,1)['state'],'failed')
