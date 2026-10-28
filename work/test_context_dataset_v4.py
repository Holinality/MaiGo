import unittest
from context_dataset_v4 import ContextDataset, SongInterleaveSampler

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

if __name__=='__main__':unittest.main()
