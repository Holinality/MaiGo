import unittest
import numpy as np
from context_dataset_v4 import ContextDataset, SongInterleaveSampler, collate, mert_collate

def ref(song='other',kind='standard',constant=12.4):
    return dict(audio_sha256=song,chart_type=kind,level=constant,difficulty=5,
                catalog=dict(status='verified',chart_type=kind,constant=constant))

class DatasetTests(unittest.TestCase):
    def test_song_interleave_sees_every_window_once_and_resumes_identically(self):
        records=[dict(audio_sha256=song) for song in ('a','a','a','b','b','c')]
        first=list(SongInterleaveSampler(records,seed=47))
        self.assertEqual(sorted(first),list(range(len(records))))
        self.assertEqual(first,list(SongInterleaveSampler(records,seed=47)))
        self.assertEqual(len(SongInterleaveSampler(records,seed=47)),len(records))
        self.assertEqual({records[i]['audio_sha256'] for i in first[:3]},{'a','b','c'})

    def test_reference_excludes_target_song_and_out_of_band(self):
        data=object.__new__(ContextDataset)
        data.references={('standard',5,124):[ref('target'),ref()],('standard',5,125):[ref(constant=12.5)]}
        target=dict(audio_sha256='target',start='12',chart_type='standard',difficulty=5,level=12.0)
        self.assertEqual(data.reference(target)['audio_sha256'],'other')

    def test_no_eligible_reference_returns_none_not_wrong_type(self):
        data=object.__new__(ContextDataset)
        data.references={('dx',5,120):[ref(kind='dx',constant=12.0)]}
        target=dict(audio_sha256='target',start='12',chart_type='standard',difficulty=5,level=12.0)
        self.assertIsNone(data.reference(target))

    def test_reference_prefers_matching_bpm(self):
        data=object.__new__(ContextDataset)
        data.references={('standard',5,124):[dict(ref(),bpm=240)],
                         ('standard',5,123):[dict(ref('near'),bpm=128)]}
        target=dict(audio_sha256='target',start='12',chart_type='standard',difficulty=5,level=12.0,bpm=120)
        self.assertEqual(data.reference(target)['audio_sha256'],'near')

    def test_unknown_type_never_uses_verified_reference(self):
        data=object.__new__(ContextDataset)
        data.references={('dx',5,120):[ref(kind='dx',constant=12.0)]}
        target=dict(audio_sha256='target',start='12',chart_type='unknown',difficulty=5,level=12.0)
        self.assertIsNone(data.reference(target))

    def test_causal_prefix_masks_only_target_not_previous_context(self):
        item=dict(tokens=[3,4,5,6,2],target_prefix=2,forbidden_tokens=[(0,9)],
                  audio=np.ones((8,80),np.float32),global_audio=np.ones((4,80),np.float32),
                  metadata=np.ones(5,np.float32),chart_type=1,prior_phrase=[],
                  reference_phrase=[],section_roles=np.array([9]))
        batch=collate([item])
        self.assertEqual(batch['target'][0,:3].tolist(),[0,0,5])
        self.assertEqual(batch['previous']['token'][0,:4].tolist(),[1,3,4,5])
        self.assertEqual(batch['previous_padding'][0,:4].tolist(),[False]*4)
        self.assertFalse(bool(batch['forbidden_tokens'][0,0].any()))

    def test_mert_collate_preserves_local_and_song_context(self):
        item=dict(tokens=[3,4,5,2],target_prefix=0,forbidden_tokens=[],
                  audio=np.ones((8,80),np.float32),global_audio=np.ones((4,80),np.float32),
                  metadata=np.ones(5,np.float32),chart_type=1,prior_phrase=[],
                  reference_phrase=[],section_roles=np.array([9]),
                  mert_audio=np.ones((6,1024),np.float16),
                  global_mert=np.ones((3,1024),np.float16),
                  mert_bar_audio=np.ones((2,1024),np.float16))
        batch=mert_collate([item])
        self.assertEqual(tuple(batch['mert_audio'].shape),(1,6,1024))
        self.assertEqual(batch['mert_lengths'].tolist(),[6])
        self.assertEqual(tuple(batch['global_mert'].shape),(1,3,1024))
        self.assertEqual(batch['global_mert_lengths'].tolist(),[3])
        self.assertEqual(tuple(batch['mert_bar'].shape),(1,2,1024))
        self.assertEqual(batch['mert_bar_lengths'].tolist(),[2])

if __name__=='__main__':unittest.main()
