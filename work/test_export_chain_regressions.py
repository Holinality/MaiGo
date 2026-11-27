import json
from pathlib import Path
import tempfile
import unittest
from chart_schema_v3 import ExcludedSyntax,parse_chart,parse_object
from generation_worker import outcome


class ExportChainRegressions(unittest.TestCase):
    def test_mp3_export_preserves_decoded_timeline(self):
        import numpy as np
        import soundfile as sf
        from track_audio import write_track_mp3

        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            source=root/'source.wav'
            track=root/'track.mp3'
            copy=root/'copy.mp3'
            rate=44100
            rng=np.random.default_rng(101)
            audio=rng.normal(0,.05,size=(rate+137,2)).astype(np.float32)
            sf.write(source,audio,rate,subtype='FLOAT')

            write_track_mp3(source,track)
            info=sf.info(track)
            self.assertEqual((info.subtype,info.frames,info.samplerate,info.channels),
                             ('MPEG_LAYER_III',len(audio),rate,2))
            with self.assertRaises(FileExistsError):
                write_track_mp3(source,track)
            write_track_mp3(track,copy)
            self.assertEqual(copy.read_bytes(),track.read_bytes())

    def test_majdata_break_inside_total_duration_chain(self):
        for source,canonical in [
            ('4bqq4bpp4b[8:11]','4bqq4pp4b[8:11]'),
            ('4qq4bpp4[8:11]','4bqq4pp4[8:11]'),
            ('1-4bq7[2:1]*-6[4:1]','1b-4q7[2:1]*-6[4:1]')]:
            with self.subTest(source=source):
                obj=parse_object(source)
                self.assertEqual(obj,parse_object(canonical))
                self.assertEqual(obj['text'],canonical)

    def test_break_slide_stays_before_duration(self):
        obj=parse_object('4bqq4bpp4b[8:11]')
        self.assertTrue(obj['head_break'])
        self.assertTrue(obj['branches'][0]['break_slide'])
        self.assertEqual([s['timing'] for s in obj['branches'][0]['segments']],[None,'8:11'])
        self.assertEqual(parse_object(obj['text']),obj)

    def test_invalid_chain_keeps_cell_context(self):
        with self.assertRaisesRegex(ValueError,"难度 5，第 2 格.*4-5b"):
            parse_chart('&inote_5=(120){4}1,4-5b,E',5)
        with self.assertRaises(ExcludedSyntax):
            parse_chart('&inote_5=(120){4}1@-5[4:1],E',5)

    def test_child_parse_error_reaches_gui_outcome(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'generation.log').write_text('Traceback (most recent call last):\nValueError: 谱面解析失败：第 2 格\n',encoding='utf-8')
            result=outcome(root/'maidata.txt',1)
            self.assertEqual(result['state'],'failed')
            self.assertIn('谱面解析失败',result['error'])
            self.assertIsNone(result['report'])

    def test_planning_rejection_keeps_its_actual_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'composition.json').write_text(json.dumps(dict(passed=False,reason='规划未通过',
                attempts=[dict(error='No compatible complete phrase remains in this beam')])),encoding='utf-8')
            result=outcome(root/'maidata.txt',2)
            self.assertEqual(result['state'],'rejected')
            self.assertIn('No compatible complete phrase',result['error'])

if __name__=='__main__':unittest.main()
