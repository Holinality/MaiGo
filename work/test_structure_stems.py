"""Structure and stem cache integration without real inference or downloads."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from music_labels import STEM_POLICY, cached_stems, stem_envelopes
import structure_analyzer_v041 as structure


class StemCacheTests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache=Path(tmp.name)
        self.audio=self.cache/'input.wav'
        self.audio.write_bytes(b'not decoded by these tests')
        self.digest=structure._sha256(self.audio)
        self.output=self.cache/f'{self.digest}.structure.json'
        self.sidecar=self.cache/f'{self.digest}.{STEM_POLICY}.npy'
        self.spec=np.zeros((4,100,81),np.float32)
        self.spec[1,30:34,:12]=2.
        self.segments=[dict(start_seconds=0.,end_seconds=1.,label='verse')]
        self.value=dict(analyzer=structure.ANALYZER,audio_sha256=self.digest,
                        model=structure.MODEL,segments=self.segments)
        self.model=Mock()
        self.prediction=Mock(return_value=[SimpleNamespace(start=0.,end=1.,label='verse')])
        # Stub the vendor boundary; normal native imports, weights and network
        # are never needed to exercise cache misses or fallback behavior.
        modules={'allin1.models':SimpleNamespace(load_pretrained_model=Mock(return_value=self.model)),
                 'allin1.postprocessing':SimpleNamespace(postprocess_functional_structure=self.prediction)}
        for mocker in (patch.dict(sys.modules,modules),
                       patch.object(structure,'_MODEL_CACHE',{}),
                       patch('structure_runtime.prepare_structure_runtime')):
            mocker.start()
            self.addCleanup(mocker.stop)
        demix=patch.object(structure,'_demix_spectrograms',return_value=self.spec)
        self.demix=demix.start()
        self.addCleanup(demix.stop)

    def analyze(self,capture=True):
        return structure.analyze(self.audio,self.cache,'cpu',capture_stems=capture)

    def test_new_analysis_reuses_the_same_spectra_and_warm_cache_needs_no_model(self):
        self.assertEqual(self.analyze(),self.value)
        self.assertEqual(self.analyze(),self.value)
        self.demix.assert_called_once_with(self.audio.resolve(),'cpu')
        self.model.assert_called_once()
        np.testing.assert_array_equal(cached_stems(self.cache,self.digest),stem_envelopes(self.spec))
        self.assertEqual(json.loads(self.output.read_bytes()),self.value)

    def test_legacy_cache_is_backfilled_once_without_repeating_section_analysis(self):
        self.output.write_text(json.dumps(self.value),encoding='utf8')
        before=self.output.read_bytes()
        self.assertEqual(self.analyze(False),self.value)
        self.assertFalse(self.sidecar.exists())
        self.demix.assert_not_called()
        self.sidecar.write_bytes(b'partial file')
        self.assertEqual(self.analyze(),self.value)
        self.assertEqual(self.analyze(),self.value)
        self.assertEqual(self.output.read_bytes(),before)
        self.model.assert_not_called()
        self.demix.assert_called_once_with(self.audio.resolve(),'cpu',offline=True)

    def test_manual_labels_only_require_the_lightweight_envelopes(self):
        for _ in range(2):
            result=structure.ensure_stems(self.audio,self.cache)
            np.testing.assert_array_equal(result,stem_envelopes(self.spec))
        self.demix.assert_called_once_with(self.audio.resolve(),'cpu',offline=True)
        self.model.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_missing_weights_or_demix_error_warns_without_losing_labels(self):
        self.output.write_text(json.dumps(self.value),encoding='utf8')
        self.demix.side_effect=FileNotFoundError('checkpoint is missing')
        with self.assertWarnsRegex(RuntimeWarning,'混音证据.*checkpoint is missing'):
            self.assertEqual(self.analyze(),self.value)
        self.demix.side_effect=RuntimeError('unavailable')
        with self.assertWarnsRegex(RuntimeWarning,'混音证据.*unavailable'):
            self.assertIsNone(structure.ensure_stems(self.audio,self.cache))
        self.assertFalse(self.sidecar.exists())
        self.model.assert_not_called()

    def test_failed_optional_cache_write_does_not_discard_valid_structure(self):
        with patch('music_labels.cached_stems',side_effect=OSError('cannot write')):
            with self.assertWarnsRegex(RuntimeWarning,'混音证据.*cannot write'):
                self.assertEqual(self.analyze(),self.value)
        self.assertEqual(json.loads(self.output.read_bytes()),self.value)
        self.assertFalse(self.sidecar.exists())

    def test_required_structure_failure_propagates_without_fabricating_labels(self):
        self.demix.side_effect=RuntimeError('required analysis failed')
        with self.assertRaisesRegex(RuntimeError,'required analysis failed'):
            self.analyze()
        self.assertFalse(self.output.exists())
        self.assertFalse(self.sidecar.exists())

    def test_offline_upgrade_rejects_missing_or_corrupt_files_before_deserialization(self):
        with patch.object(structure,'VENDOR',self.cache/'work/vendor-structure'), \
             patch('torch.hub.get_dir',return_value=str(self.cache)), \
             patch.object(torch,'load') as load, patch('torch.hub.download_url_to_file') as fetch:
            with self.assertRaises(FileNotFoundError):
                structure._offline_demucs()
            weights=self.cache/'checkpoints'/structure._HTDEMUCS_FILE
            weights.parent.mkdir()
            weights.write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError,'校验失败'):
                structure._offline_demucs()
            fetch.assert_not_called()
            load.assert_not_called()


if __name__=='__main__':
    unittest.main()
