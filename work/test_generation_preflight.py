"""Generation inputs fail before directories, trainer controls or GPU work."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import generation_preflight as preflight


class LocalMertPreflightTests(unittest.TestCase):
    def setUp(self):
        preflight._MODEL_DIGESTS.clear()

    def tearDown(self):
        preflight._MODEL_DIGESTS.clear()

    @staticmethod
    def model(root):
        folder=root/'encoder';folder.mkdir()
        (folder/'config.json').write_text('{}',encoding='utf-8')
        (folder/'preprocessor_config.json').write_text('{}',encoding='utf-8')
        (folder/'pytorch_model.bin').write_bytes(b'local MERT weights')
        return folder

    def test_official_encoder_never_requires_a_local_path(self):
        with patch('mert_audio._local_model_sha256') as digest:
            self.assertIsNone(preflight.generation_mert_model({},''))
            with self.assertRaisesRegex(ValueError,'官方 MERT'):
                preflight.generation_mert_model({},'unneeded')
        digest.assert_not_called()

    def test_local_encoder_path_and_required_files_are_checked(self):
        selected={'mert_local_model_sha256':'a'*64}
        with self.assertRaisesRegex(ValueError,'请选择'):
            preflight.generation_mert_model(selected,'')
        with tempfile.TemporaryDirectory() as tmp:
            folder=self.model(Path(tmp))
            (folder/'preprocessor_config.json').unlink()
            with patch('mert_audio._local_model_sha256') as digest:
                with self.assertRaisesRegex(ValueError,'preprocessor_config.json'):
                    preflight.generation_mert_model(selected,folder)
                digest.assert_not_called()

    def test_valid_encoder_digest_reused_until_a_model_file_changes(self):
        import mert_audio
        with tempfile.TemporaryDirectory() as tmp:
            folder=self.model(Path(tmp))
            selected={'mert_local_model_sha256':mert_audio._local_model_sha256(folder)}
            with patch('mert_audio._local_model_sha256',wraps=mert_audio._local_model_sha256) as digest:
                self.assertEqual(preflight.generation_mert_model(selected,folder),folder.resolve())
                preflight.generation_mert_model(selected,folder)
                self.assertEqual(digest.call_count,1)
                (folder/'pytorch_model.bin').write_bytes(b'new weights with another size')
                with self.assertRaisesRegex(ValueError,'内容摘要与检查点不一致'):
                    preflight.generation_mert_model(selected,folder)
                self.assertEqual(digest.call_count,2)

    def test_sharded_weight_index_requires_every_shard(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=self.model(Path(tmp))
            (folder/'pytorch_model.bin').unlink()
            index=folder/'model.safetensors.index.json'
            index.write_text(json.dumps({'weight_map':{'a':'part-a.safetensors','b':'part-b.safetensors'}}),encoding='utf-8')
            (folder/'part-a.safetensors').write_bytes(b'a')
            with self.assertRaisesRegex(ValueError,'part-b'):
                preflight.generation_mert_model({'mert_local_model_sha256':'a'*64},folder)
            index.write_text(json.dumps({'weight_map':{'a':['invalid']}}),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'索引无效'):
                preflight.generation_mert_model({'mert_local_model_sha256':'a'*64},folder)

    def test_wrong_encoder_rejected_without_output_or_process_side_effects(self):
        import training_dashboard as dashboard
        from core_version import BASELINE_ENGINE, TRANSFORMER_ENGINE
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            folder=self.model(root)
            audio=root/'track.mp3';audio.write_bytes(b'audio')
            planner=root/'planner.pt';planner.write_bytes(b'planner')
            checkpoint=root/'transformer.pt';checkpoint.write_bytes(b'transformer')
            state=dict(active=False,checkpoint=str(planner),
                       generation_engines=[{'kind':BASELINE_ENGINE},{'kind':TRANSFORMER_ENGINE}],
                       generation_checkpoints=[dict(path=str(checkpoint),mert_local_model_sha256='a'*64)])
            process=Mock()
            launch=SimpleNamespace(Popen=process,STDOUT=dashboard.subprocess.STDOUT,
                                   DEVNULL=dashboard.subprocess.DEVNULL)
            with patch.object(dashboard.mct_v4_dashboard,'status',return_value=state),\
                 patch.object(dashboard.v3_dashboard,'status',return_value={'active':False}),\
                 patch.object(dashboard,'generation_process',return_value=None),\
                 patch.object(dashboard,'process_state',return_value=('stopped',None)),\
                 patch.object(dashboard.mct_v4_dashboard,'action') as control,\
                 patch.object(dashboard,'subprocess',launch):
                with self.assertRaisesRegex(ValueError,'内容摘要与检查点不一致'):
                    dashboard.start_generation(dict(engine=TRANSFORMER_ENGINE,mode='audio',
                        audio=str(audio),checkpoint=str(checkpoint),mert_model=str(folder),output=str(root/'output')))
                control.assert_not_called()
                process.assert_not_called()
                self.assertFalse((root/'output').exists())

    def test_matching_encoder_is_forwarded_to_generation_command(self):
        import mert_audio
        import training_dashboard as dashboard
        from core_version import BASELINE_ENGINE, TRANSFORMER_ENGINE
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=self.model(root)
            audio=root/'track.mp3';audio.write_bytes(b'audio')
            planner=root/'planner.pt';planner.write_bytes(b'planner')
            checkpoint=root/'transformer.pt';checkpoint.write_bytes(b'transformer')
            state=dict(active=False,checkpoint=str(planner),
                       generation_engines=[{'kind':BASELINE_ENGINE},{'kind':TRANSFORMER_ENGINE}],
                       generation_checkpoints=[dict(path=str(checkpoint),
                           mert_local_model_sha256=mert_audio._local_model_sha256(folder))])
            process=Mock(return_value=SimpleNamespace(pid=123))
            launch=SimpleNamespace(Popen=process,STDOUT=dashboard.subprocess.STDOUT,
                                   DEVNULL=dashboard.subprocess.DEVNULL)
            with patch.object(dashboard,'ROOT',root),\
                 patch.object(dashboard,'GEN_PROCESS_PATH',root/'generation.json'),\
                 patch.object(dashboard.mct_v4_dashboard,'status',return_value=state),\
                 patch.object(dashboard.v3_dashboard,'status',return_value={'active':False}),\
                 patch.object(dashboard,'generation_process',return_value=None),\
                 patch.object(dashboard,'process_state',return_value=('stopped',None)),\
                 patch.object(dashboard.psutil,'Process',return_value=SimpleNamespace(create_time=lambda:1.)),\
                 patch.object(dashboard,'subprocess',launch):
                result=dashboard.start_generation(dict(engine=TRANSFORMER_ENGINE,mode='audio',
                    audio=str(audio),checkpoint=str(checkpoint),mert_model=str(folder),output=str(root/'output')))
                self.assertTrue(result['ok'])
                command=process.call_args.args[0]
                self.assertEqual(command[command.index('--mert-model')+1],str(folder.resolve()))
                self.assertIn(str(checkpoint),command)


if __name__=='__main__':unittest.main()
