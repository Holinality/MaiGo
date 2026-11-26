import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from chart_preview import PreviewRegistry, byte_range, open_miacode, preview_document


class PreviewTests(unittest.TestCase):
    def test_prefers_verified_export_and_local_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chart = root / 'maidata.txt'
            track = root / 'track.mp3'
            cover = root / 'bg.png'
            chart.write_text('&title=Example\n&first=0.125\n&inote_5=(120){4}1h[4:1]/2,3-7[4:1],E\n', encoding='utf-8')
            track.write_bytes(b'mp3')
            cover.write_bytes(b'png')
            report = root / 'validation.json'
            report.write_text(json.dumps({'difficulty': 5}), encoding='utf-8')
            (root/'publication-receipt.json').write_text(
                json.dumps({'audio': str(track), 'validation_report': str(report)}), encoding='utf-8')
            registry = PreviewRegistry()
            with patch('generation_permits.verify_publication', return_value=False):
                with self.assertRaisesRegex(ValueError, '验收'):
                    registry.register(chart)
            with patch('generation_permits.verify_publication', return_value=True):
                path = registry.register(chart)
                doc, media, image = registry.get(path.split('/')[2])
                self.assertEqual((media, image), (track.resolve(), cover.resolve()))
                self.assertEqual(doc['events'][0]['time'], .125)
                self.assertEqual(doc['events'][0]['notes'][0]['duration'], .5)
                self.assertEqual(doc['events'][1]['notes'][0]['routes'][0]['wait'], .5)
                self.assertEqual(doc['events'][1]['notes'][0]['routes'][0]['duration'], .5)
                self.assertEqual(doc['maidata'], chart.read_text(encoding='utf-8'))
                self.assertEqual(doc, {**preview_document(chart, 5), 'background': True})

    def test_audio_seek_ranges(self):
        self.assertEqual(byte_range(None, 100), (0, 99))
        self.assertEqual(byte_range('bytes=0-8', 100), (0, 8))
        self.assertEqual(byte_range('bytes=93-', 100), (93, 99))
        self.assertEqual(byte_range('bytes=-6', 100), (94, 99))
        for bad in ('bytes=100-','bytes=9-8','bytes=-0','bytes=0-9,11-13'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                byte_range(bad, 100)

    def test_miacode_receives_verified_chart_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chart = root / 'maidata.txt'
            exe = root / 'MiaCode.exe'
            chart.write_text('&inote_5=(120){4}1,E\n', encoding='utf-8')
            exe.write_bytes(b'fixture')
            with patch('generation_permits.verify_publication', return_value=True), \
                 patch('external_tools.find_miacode', return_value=exe), \
                 patch('chart_preview.subprocess.Popen') as process:
                open_miacode(chart, root)
            process.assert_called_once_with([str(exe), str(chart.resolve())], cwd=exe.parent)
