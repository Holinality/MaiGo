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

    def test_mp3_export_checks_partial_tail_frame_by_sequential_decode(self):
        import numpy as np
        import soundfile as sf
        from track_audio import write_track_mp3

        rate=22050;frames=531711
        time=np.arange(frames)/rate
        signal=.018*np.sin(2*np.pi*908*time)
        pulse_time=np.arange(2400)/rate
        for step in range(96):
            slot=step%8;dense=(step//8+42)%3
            if not ((slot==3 and dense==2) or (slot%2==0 and (dense or slot!=6))):
                continue
            start=round((.125+.25*step)*rate)
            amplitude=.32 if 32<=step<64 else .22
            tone=np.sin(2*np.pi*(2154+38*(step%7))*pulse_time)
            signal[start:start+len(tone)]+=amplitude*np.exp(-32*pulse_time)*tone
        pcm=np.clip(signal*32767,-32767,32767).astype(np.int16)
        pcm[-1]=10
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'partial.wav';target=Path(tmp)/'track.mp3'
            sf.write(source,pcm,rate,subtype='PCM_16')
            write_track_mp3(source,target)
            decoded,decoded_rate=sf.read(target)
            self.assertEqual((len(decoded),decoded_rate),(frames,rate))

    def test_mp3_timing_check_rejects_a_real_shift_with_unchanged_length(self):
        import numpy as np
        import soundfile as sf
        from track_audio import _verify_timing

        rate=22050;frames=rate+137
        audio=np.random.default_rng(16).normal(0,.05,(frames,1)).astype(np.float32)
        delayed=np.pad(audio[:-16],((16,0),(0,0)))
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)/'shifted.mp3'
            sf.write(target,delayed,rate,format='MP3',subtype='MPEG_LAYER_III')
            with self.assertRaisesRegex(ValueError,'MP3 转码改变了音频时间轴'):
                _verify_timing(audio,rate,target)

    def test_mp3_verification_keeps_reservoir_across_read_blocks(self):
        from unittest.mock import patch
        import numpy as np
        import soundfile as sf
        from track_audio import write_track_mp3

        # On this pulse train, a seek after every read resets the MPEG bit
        # reservoir and makes a valid encoding appear to lose alignment.
        rate=22050;frames=275074
        time=np.arange(frames)/rate
        signal=.012*np.sin(2*np.pi*338*time)
        pulse_time=np.arange(1800)/rate
        for phrase in range(3):
            for slot in (0,1,2,8,12,16,20,24,28):
                step=phrase*32+slot
                start=round((.125+step*.125)*rate)
                pulse=.36*np.exp(-35*pulse_time)*np.sin(2*np.pi*(280+step%7*44)*pulse_time)
                signal[start:start+len(pulse)]+=pulse
        pcm=np.clip(signal*32767,-32767,32767).astype(np.int16)
        pcm[-1]=2
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'source.wav';target=Path(tmp)/'track.mp3'
            sf.write(source,pcm,rate,subtype='PCM_16')
            original=source.read_bytes()
            with patch('track_audio.sf.write',wraps=sf.write) as encode:
                write_track_mp3(source,target)
                self.assertEqual(encode.call_count,1)
            decoded,decoded_rate=sf.read(target)
            self.assertEqual((len(decoded),decoded_rate),(frames,rate))
            self.assertEqual(source.read_bytes(),original)

    def test_failed_alternate_mp3_encoding_does_not_publish(self):
        from unittest.mock import patch
        import numpy as np
        import soundfile as sf
        from track_audio import write_track_mp3

        rate=22050
        audio=np.random.default_rng(44).normal(0,.05,(rate,1)).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'source.wav';target=Path(tmp)/'track.mp3'
            sf.write(source,audio,rate)
            with patch('track_audio._verify_timing',side_effect=ValueError('strict check failed')) as verify,patch(
                    'track_audio.sf.write',wraps=sf.write) as encode:
                with self.assertRaisesRegex(ValueError,'strict check failed'):
                    write_track_mp3(source,target)
                self.assertEqual(verify.call_count,2)
                self.assertEqual(encode.call_count,2)
                self.assertEqual(encode.call_args.kwargs['bitrate_mode'],'CONSTANT')
            self.assertFalse(target.exists())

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
