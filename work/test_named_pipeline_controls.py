import copy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock,patch

import train_named_baseline as pipeline


class GenerationManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);cache=self.root/'cache';cache.mkdir()
        cases=[];rows=[]
        for song in range(6):
            folder=self.root/str(song);folder.mkdir()
            audio=folder/'track.mp3';audio.write_bytes(('song '+str(song)).encode())
            chart=folder/'maidata.txt';chart.write_text('&inote_5=1,E',encoding='utf-8')
            digest=hashlib.sha256(audio.read_bytes()).hexdigest()
            rows.append(dict(audio_sha256=digest,chart=str(chart),difficulty=5,split='test'))
            for mode in ('audio','fit'):
                cases.append(dict(id=str(song)+'-'+mode,audio=str(audio),source=str(chart),
                    audio_sha256=digest,mode=mode,difficulty=5,chart_type='standard' if song<3 else 'dx'))
        (cache/'index.jsonl').write_text('\n'.join(map(json.dumps,rows)),encoding='utf-8')
        self.manifest=dict(split='test',cache=str(cache),cases=cases)

    def test_valid_manifest_and_unsafe_or_duplicate_ids(self):
        self.assertEqual(len(pipeline.validate_generation_cases(self.manifest)),12)
        for value in ('../escape','x/y','.','..','/absolute'):
            bad=copy.deepcopy(self.manifest);bad['cases'][0]['id']=value
            with self.assertRaisesRegex(ValueError,'single path'):pipeline.validate_generation_cases(bad)
        bad=copy.deepcopy(self.manifest);bad['cases'][0]['id']=bad['cases'][1]['id']
        with self.assertRaisesRegex(ValueError,'unique'):pipeline.validate_generation_cases(bad)

    def test_fit_cannot_use_another_songs_chart_or_difficulty(self):
        for mutation in ({'source':self.manifest['cases'][2]['source']},{'difficulty':4}):
            bad=copy.deepcopy(self.manifest)
            next(row for row in bad['cases'] if row['mode']=='fit').update(mutation)
            with self.assertRaisesRegex(ValueError,'Fit source'):pipeline.validate_generation_cases(bad)


class EvaluationControlTests(unittest.TestCase):
    def test_pause_resume_and_stop_manage_owned_evaluation_child(self):
        with TemporaryDirectory() as tmp:
            job=Path(tmp);child=Mock(returncode=0,pid=123)
            child.poll.side_effect=[None,None,None,0]
            with (patch.object(pipeline.subprocess,'Popen',return_value=child),
                  patch.object(pipeline,'_control_action',side_effect=['run','run','pause','run','run']),
                  patch.object(pipeline,'_pause_tree',return_value=[(123,1.)]) as pause,
                  patch.object(pipeline,'_resume_tree') as resume,
                  patch.object(pipeline.time,'sleep')):
                pipeline.command(job,['evaluation.py'],job/'eval.log')
                pause.assert_called_once_with(child);resume.assert_called_once_with([(123,1.)])
            self.assertEqual(pipeline.read(job/'progress.json')['state'],'running')

    def test_stop_before_launch_does_not_create_an_evaluation_process(self):
        with TemporaryDirectory() as tmp,patch.object(pipeline,'_control_action',return_value='stop'),patch.object(pipeline.subprocess,'Popen') as spawn:
            with self.assertRaises(InterruptedError):pipeline.command(Path(tmp),['eval.py'],Path(tmp)/'log')
            spawn.assert_not_called()

    def test_stop_during_evaluation_closes_owned_process_tree(self):
        with TemporaryDirectory() as tmp:
            job=Path(tmp);child=Mock(returncode=0,pid=123);child.poll.return_value=None
            with (patch.object(pipeline.subprocess,'Popen',return_value=child),
                  patch.object(pipeline,'_control_action',side_effect=['run','run','stop']),
                  patch.object(pipeline,'_stop_tree') as stop):
                with self.assertRaises(InterruptedError):pipeline.command(job,['eval.py'],job/'log')
                stop.assert_called_once_with(child)


if __name__=='__main__':unittest.main()
