import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from chart_schema_v3 import ALPHABET, SCHEMA, encode
from mert_audio import MODEL_ID, MODEL_REVISION, MERT_BAR_ALIGNMENT, SCHEMA as MERT_SCHEMA
from mert_cache_audit import verify_training_cache
from musical_structure import MULTISCALE_AUDIO_SCHEMA
from structure_analyzer_v041 import ANALYZER


def make_cache(root, source):
    root.mkdir()
    schema = dict(complete=True, schema=SCHEMA, alphabet=ALPHABET, source=str(source),
                  windows=2, splits={'train':1,'validation':1,'test':0}, max_tokens=1152, window_seconds=7,
                  semantic_structure=ANALYZER, bar_audio_schema=MULTISCALE_AUDIO_SCHEMA,
                  mert_audio_schema=MERT_SCHEMA, mert_model=MODEL_ID, mert_revision=MODEL_REVISION,
                  mert_features=1024, mert_rate=75, mert_bar_alignment=MERT_BAR_ALIGNMENT)
    (root/'schema.json').write_text(json.dumps(schema),encoding='utf-8')
    rows = []
    for split in ('train','validation'):
        rows.append(dict(split=split, audio_sha256=split, audio_file=split+'.npy', audio_frames=86,
                         mert_file=split+'.mert.npy', mert_global_file=split+'.mert-global.npy',
                         plan_file=split+'.plan.npz', chart=str(source/'maidata.txt'), difficulty=5, start='0', end='1',
                         tokens=encode('(120){4}1,E'), forbidden_tokens=[]))
        for suffix,shape in (('.npy',(86,80)),('.global.npy',(32,80)),
                             ('.mert.npy',(75,1024)),('.mert-global.npy',(32,1024))):
            np.save(root/(split+suffix),np.zeros(shape,np.float16))
        np.savez(root/(split+'.plan.npz'),bar_audio=np.zeros((1,112)),plan_target=np.zeros((1,12)),
                 rhythm_target=np.zeros((1,16)),plan_valid=np.ones(1,bool),section_roles=np.zeros(1,int),
                 bar_times=np.asarray([[0.,1.]]),mert_bar_audio=np.zeros((1,1024),np.float16))
    (root/'index.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')


class CacheAuditTests(unittest.TestCase):
    def test_later_rows_are_checked_before_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'cache'
            make_cache(root, Path(tmp))
            self.assertEqual(verify_training_cache(root)['songs'],2)
            path=root/'validation.mert.npy'
            original=path.read_bytes()
            path.write_bytes(original[:144])
            with self.assertRaisesRegex(ValueError,'第 2 行'):
                verify_training_cache(root)
            invalid=np.full((75,1024),np.inf,np.float16)
            np.save(path,invalid)
            with self.assertRaisesRegex(ValueError,'非有限音频'):
                verify_training_cache(root)
            path.write_bytes(original)
            (root/'validation.plan.npz').unlink()
            with self.assertRaisesRegex(ValueError,'validation.plan.npz'):
                verify_training_cache(root)

    def test_split_leakage_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'cache'
            make_cache(root, Path(tmp))
            path=root/'index.jsonl'
            lines=path.read_text(encoding='utf-8').splitlines()
            row=json.loads(lines[1])
            row['audio_sha256']='train'
            path.write_text(lines[0]+'\n'+json.dumps(row),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'多个集合'):
                verify_training_cache(root)
