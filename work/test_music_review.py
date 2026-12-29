"""Cache selection for the listening assistant. All inputs are temporary files."""
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import music_guidance
from music_review import analysis_key, find_report
from section_labels_v043 import SIDECAR


class MusicReviewTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        # find_report canonicalizes its candidates. A Windows TEMP alias
        # such as RUNNER~1 must not change the expected report location.
        self.root = Path(temp.name).resolve(strict=True)
        storage = patch.object(music_guidance, '_ROOT', self.root/'instructions')
        storage.start()
        self.addCleanup(storage.stop)
        self.audio = self.root/'音乐.mp3'
        self.source = self.root/'maidata.txt'
        self.checkpoint = self.root/'snapshot.pt'
        for file in (self.audio, self.source, self.checkpoint):
            file.write_bytes(file.suffix.encode())
        self.fit = dict(mode='fit', audio=self.audio, source=self.source, difficulty=5,
                        level='13.5', bpm='188', offset='0.02')
        self.free = dict(self.fit, mode='audio')
        self.dual = dict(self.fit, use_dual=True, checkpoint=self.checkpoint, chart_type='dx')
        self.path = self.root/'music-labels.json'

    def report(self, values):
        key = analysis_key(values)
        anchors = [dict(seconds=s, strength=.9, tags=[], rapid=True) for s in (1., 1.09)]
        data = dict(policy='audio-events-v1', audio_sha256=key['audio'], mode=key['mode'],
                    analysis_key=key, seconds=2., sections=[], groups=[], landmarks=anchors,
                    anchors=[], guidance=key.get('guidance', []))
        if values['mode']=='fit':
            data['anchors'] = anchors
            data['timing'] = dict(fit_input=dict(source_sha256=key['source'], difficulty=5,
                                                attacks=len(anchors), offset_delta=0))
        if values.get('use_dual'):
            bar = dict(start=0., end=2., meter=[i/8 for i in range(17)],
                       plan=[.1]*12, rhythm=[1/16]*16)
            data['dual_stream'] = dict(policy=key['fusion'], updates=123, bars=[bar])
        return data

    def write(self, data, path=None):
        path = path or self.path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding='utf-8')
        return path

    def test_fit_follows_file_content_and_original_clock(self):
        data = self.report(self.fit)
        self.write(data)
        copy = self.root/'copy.mp3'
        copy.write_bytes(self.audio.read_bytes())
        match = dict(self.fit, audio=str(copy), bpm=120, offset=0, level=13.5)
        self.assertEqual(find_report(match, self.root), (self.path, data))
        for update in (dict(mode='audio'), dict(difficulty=4), dict(level=13.), dict(mert=True)):
            self.assertIsNone(find_report(dict(self.fit, **update), self.root))
        copy.write_bytes(b'other')
        self.assertIsNone(find_report(match, self.root))
        self.source.write_bytes(b'other')
        self.assertIsNone(find_report(self.fit, self.root))

    def test_fit_rejects_stale_origin_even_with_matching_key(self):
        for update in (dict(source_sha256='0'*64), dict(attacks=3), dict(difficulty=4),
                       dict(offset_delta=.02)):
            data = self.report(self.fit)
            data['timing']['fit_input'].update(update)
            self.write(data)
            self.assertIsNone(find_report(self.fit, self.root))

    def test_audio_ignores_fit_source_and_distinguishes_auto_from_zero(self):
        values = dict(self.free, offset='0')
        self.write(self.report(values))
        self.assertIsNone(find_report(self.fit, self.root))
        self.source.unlink()
        self.assertIsNotNone(find_report(dict(values, offset=0., bpm=188.), self.root))
        for update in (dict(offset=''), dict(offset=None), dict(offset=.02), dict(bpm=120)):
            self.assertIsNone(find_report(dict(values, **update), self.root))

    def test_adjacent_sections_and_selected_override_are_content_bound(self):
        self.write(self.report(self.fit))
        sidecar = self.write([], self.root/SIDECAR)
        self.assertIsNone(find_report(self.fit, self.root))
        self.write(self.report(self.fit))
        selected = self.write([], self.root/'selected.json')
        self.write([{'label':'verse'}], sidecar)
        self.assertIsNone(find_report(self.fit, self.root))
        self.assertIsNotNone(find_report(dict(self.fit, sections=selected), self.root))

    def test_dual_snapshot_and_mode_must_match(self):
        data = self.report(self.dual)
        self.write(data)
        self.assertIsNotNone(find_report(self.dual, self.root))
        self.assertIsNone(find_report(self.fit, self.root))
        self.assertIsNone(find_report(dict(self.dual, chart_type='standard'), self.root))
        other = self.root/'other-run'/self.checkpoint.name
        other.parent.mkdir()
        shutil.copy2(self.checkpoint, other)
        self.assertIsNone(find_report(dict(self.dual, checkpoint=other), self.root))
        self.checkpoint.write_bytes(b'replaced')
        self.assertIsNone(find_report(self.dual, self.root))
        bad = self.report(self.dual)
        del bad['dual_stream']
        self.write(bad)
        self.assertIsNone(find_report(self.dual, self.root))
        self.write(self.report(self.fit))
        self.assertIsNone(find_report(self.dual, self.root))

    def test_only_saved_guidance_for_this_recording_changes_dual_result(self):
        data = self.report(self.dual)
        self.write(data)
        digest = data['audio_sha256']
        edits = music_guidance.edit_guidance([], 1., 1.5, 'accent')
        music_guidance.save_guidance('0'*64, edits)
        self.assertIsNotNone(find_report(self.dual, self.root))
        music_guidance.save_guidance(digest, edits)
        self.assertIsNone(find_report(self.dual, self.root))
        self.write(self.report(self.dual))
        self.assertIsNotNone(find_report(self.dual, self.root))
        music_guidance.save_guidance(digest, [])
        self.assertIsNone(find_report(self.dual, self.root))

    def test_plain_and_legacy_reports_do_not_mask_new_guidance(self):
        data = self.report(self.fit)
        del data['analysis_key']['guidance'], data['guidance']
        self.write(data)
        self.assertIsNotNone(find_report(self.fit, self.root))
        edits = music_guidance.edit_guidance([], 1., 1.5, 'soften')
        music_guidance.save_guidance(data['audio_sha256'], edits)
        self.assertIsNone(find_report(self.fit, self.root))
        del data['analysis_key']
        self.write(data)
        self.assertIsNone(find_report(self.fit, self.root))
        self.write(self.report(self.fit))
        self.assertIsNotNone(find_report(self.fit, self.root))

    def test_corrupt_sections_labels_and_predictions_are_skipped(self):
        data = self.report(self.dual)
        model = data['dual_stream']
        bar = model['bars'][0]
        for update in (dict(groups=[dict(kind='pulse', seconds=[])]),
                       dict(sections=[dict(label='intro')]),
                       dict(landmarks=[dict(seconds=.2, strength=.5, tags=[{}])]),
                       dict(landmarks=[dict(seconds=.2, strength=.5, tags=[], target='unknown')]),
                       dict(dual_stream=dict(model, updates=None)),
                       dict(dual_stream=dict(model, bars=[])),
                       dict(dual_stream=dict(model, bars=[dict(bar, plan=[.1]*11)])),
                       dict(dual_stream=dict(model, bars=[dict(bar, rhythm=[.8]*16)]))):
            with self.subTest(field=next(iter(update))):
                self.write(dict(data, **update))
                self.assertIsNone(find_report(self.dual, self.root))

    def test_legacy_fit_requires_matching_rapid_flags(self):
        data = self.report(self.fit)
        del data['analysis_key']
        self.write(data)
        self.assertIsNotNone(find_report(self.fit, self.root))
        self.assertIsNone(find_report(dict(self.fit, level=15.), self.root))
        self.assertIsNone(find_report(self.dual, self.root))
        self.write(dict(data, structure_source='provided_section_annotation'))
        self.assertIsNone(find_report(self.fit, self.root))

    def test_damaged_latest_is_skipped_before_valid_custom_output(self):
        folder = self.root/'custom'
        values = dict(self.fit, output=folder)
        data = self.report(values)
        good = self.write(data, folder/'labels-01'/self.path.name)
        self.write(dict(data, seconds=float('nan')), folder/'labels-02'/self.path.name)
        self.write(dict(data, timing={}), folder/'labels-03'/self.path.name)
        self.path.write_bytes(b'{')
        latest = self.path.with_suffix('.html')
        self.assertEqual(find_report(values, self.root, latest), (good, data))
        good.unlink()
        self.assertIsNone(find_report(values, self.root, latest))


if __name__ == '__main__':
    unittest.main()
