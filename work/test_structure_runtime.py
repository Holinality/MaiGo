"""Import-order regressions, with structure/MERT weights kept out of the test."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from structure_runtime import StructureVendorFinder, prepare_structure_runtime


class StructureRuntimeTests(unittest.TestCase):
    def vendor(self, directory):
        root=Path(directory)
        for name in ('allin1','natten','torchaudio'):
            (root/name).mkdir()
            (root/name/'__init__.py').write_text('',encoding='utf-8')
        return root

    def native_audio(self):
        value=ModuleType('torchaudio')
        value.__file__=str(Path(__file__).with_name('native-torchaudio.py'))
        value.__version__='native-test'
        value.functional=SimpleNamespace(resample=lambda *args:None)
        return value

    def test_finder_never_exposes_audio_shim_or_unrelated_vendor_packages(self):
        finder=StructureVendorFinder(Path('not-used'))
        for name in ('torchaudio','pydevd_plugins','sitecustomize','demucs-4.0.1.dist-info'):
            self.assertIsNone(finder.find_spec(name))

    def test_native_dependency_takes_precedence_over_portable_copy(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'retrying.py').write_text('origin="vendor"',encoding='utf-8')
            finder=StructureVendorFinder(root)
            sentinel=object()
            with patch('structure_runtime.machinery.PathFinder.find_spec',return_value=sentinel) as search:
                self.assertIsNone(finder.find_spec('retrying'))
                search.assert_called_once_with('retrying')

    def test_missing_allowed_dependency_can_use_explicit_fallback(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'retrying.py').write_text('origin="vendor"',encoding='utf-8')
            finder=StructureVendorFinder(root)
            original=importlib.machinery.PathFinder.find_spec
            def search(name,path=None,target=None):
                return None if path is None else original(name,path,target)
            with patch('structure_runtime.machinery.PathFinder.find_spec',side_effect=search):
                found=finder.find_spec('retrying')
            self.assertTrue(Path(found.origin).samefile(root/'retrying.py'))

    def test_runtime_is_idempotent_and_leaves_native_module_and_search_path_intact(self):
        with TemporaryDirectory() as directory:
            root=self.vendor(directory);audio=self.native_audio()
            before=list(sys.path)
            with patch.dict(sys.modules,{'torchaudio':audio}),patch.object(sys,'meta_path',list(sys.meta_path)):
                self.assertIs(prepare_structure_runtime(root),audio)
                first=list(sys.meta_path)
                self.assertIs(prepare_structure_runtime(root),audio)
                self.assertEqual(sys.meta_path,first)
                self.assertEqual(sys.path,before)
                self.assertIs(sys.modules['torchaudio'],audio)

    def test_loaded_legacy_audio_shim_is_diagnosed_without_replacing_references(self):
        with TemporaryDirectory() as directory:
            root=self.vendor(directory);audio=self.native_audio()
            audio.__file__=str(root/'torchaudio/__init__.py')
            with patch.dict(sys.modules,{'torchaudio':audio}):
                with self.assertRaisesRegex(RuntimeError,'旧版 vendor torchaudio'):
                    prepare_structure_runtime(root)
                self.assertIs(sys.modules['torchaudio'],audio)

    def test_broad_legacy_vendor_path_requires_a_restart(self):
        with TemporaryDirectory() as directory:
            root=self.vendor(directory);audio=self.native_audio()
            with patch.dict(sys.modules,{'torchaudio':audio}),patch.object(sys,'path',[str(root),*sys.path]):
                with self.assertRaisesRegex(RuntimeError,'搜索路径'):
                    prepare_structure_runtime(root)
                self.assertEqual(sys.path[0],str(root))

    def test_preloaded_foreign_compatibility_package_is_not_silently_replaced(self):
        with TemporaryDirectory() as directory:
            root=self.vendor(directory);audio=self.native_audio();other=ModuleType('natten')
            other.__file__=str(Path(__file__).with_name('other-natten.py'))
            with patch.dict(sys.modules,{'torchaudio':audio,'natten':other}):
                with self.assertRaisesRegex(RuntimeError,'其他实现'):
                    prepare_structure_runtime(root)
                self.assertIs(sys.modules['natten'],other)

    def test_structure_then_mert_keeps_real_audio_in_fresh_processes(self):
        if importlib.util.find_spec('torch') is None or importlib.util.find_spec('torchaudio') is None:
            self.skipTest('A torch/torchaudio environment is required')
        vendor=Path(os.environ.get('MAIGO_STRUCTURE_TEST_VENDOR',Path(__file__).with_name('vendor-structure')))
        if not (vendor/'allin1/__init__.py').is_file():
            self.skipTest('The structure backend is not copied to this test checkout')
        for order in ('structure-first','audio-first'):
            with self.subTest(order=order):
                env={**os.environ,'CUDA_VISIBLE_DEVICES':'',
                     'PYTHONPATH':os.pathsep.join(str(Path(entry or '.').resolve()) for entry in sys.path)}
                result=subprocess.run([sys.executable,'-X','utf8','-c',CHILD,str(vendor),order],
                                      capture_output=True,text=True,encoding='utf-8',env=env,timeout=90)
                self.assertEqual(result.returncode,0,result.stdout+result.stderr)
                report=json.loads(result.stdout.splitlines()[-1])
                self.assertTrue(report['same_audio_object'])
                self.assertTrue(report['mert_available'])
                self.assertEqual(report['resample_calls'],1)
                self.assertEqual(report['features'][1],1024)
                self.assertTrue(report['path_unchanged'])


CHILD=r'''
import json,sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch

vendor=Path(sys.argv[1]);order=sys.argv[2]
if order=='audio-first':
    import torchaudio
    original=torchaudio
else:original=None
before=list(sys.path)
import structure_analyzer_v041 as structure
structure.VENDOR=vendor
from structure_runtime import prepare_structure_runtime
prepare_structure_runtime(vendor)
# Resolve the actual structure code/dependencies, but never download model weights.
from allin1 import models,postprocessing
from demucs.pretrained import get_model
from demucs.apply import apply_model
class StructureModel(torch.nn.Module):
    cfg=None
    def forward(self,x):return x
with TemporaryDirectory() as directory:
    audio=Path(directory)/'song.wav';audio.write_bytes(b'import order probe')
    segments=[SimpleNamespace(start=0,end=1,label='verse'),SimpleNamespace(start=1,end=2,label='chorus')]
    with patch.object(structure,'_demix_spectrograms',return_value=np.zeros((4,20,81),np.float32)), \
         patch.object(models,'load_pretrained_model',return_value=StructureModel()), \
         patch.object(postprocessing,'postprocess_functional_structure',return_value=segments):
        result=structure.analyze(audio,Path(directory)/'structure','cpu')
        assert len(result['segments'])==2
import torchaudio
assert '.venv' in str(torchaudio.__file__) or not Path(torchaudio.__file__).resolve().is_relative_to(vendor.resolve())
if original is None:original=torchaudio
import mert_audio
available=mert_audio.available()
assert available.get('available'),available
class Layer(torch.nn.Module):
    def forward(self,x):
        frames=max(1,(x.shape[-1]-400)//320+1)
        return (torch.zeros(x.shape[0],frames,1024),)
class Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__();self.encoder=SimpleNamespace(layers=torch.nn.ModuleList([Layer() for _ in range(8)]))
    def forward(self,input_values,**kwargs):return self.encoder.layers[7](input_values)
class Processor:
    def __call__(self,value,**kwargs):return dict(input_values=torch.from_numpy(value)[None,:])
extractor=mert_audio.MERTExtractor('cpu')
with patch.object(extractor,'_encoder',return_value=(Encoder(),Processor())), \
     patch.object(torchaudio.functional,'resample',wraps=torchaudio.functional.resample) as resample:
    features,_=extractor.extract_signal(np.zeros(4410,np.float32),44100)
print(json.dumps(dict(same_audio_object=original is torchaudio,mert_available=available['available'],
                      resample_calls=resample.call_count,features=list(features.shape),path_unchanged=before==sys.path)))
'''


if __name__=='__main__':unittest.main()
