from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import external_tools


class ExternalToolTests(unittest.TestCase):
    def test_finds_desktop_miacode_and_reports_builtin_miaview(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            exe = root / 'Desktop' / 'miacode' / 'MiaCode-v1.0.0-win64' / 'MiaCode.exe'
            exe.parent.mkdir(parents=True)
            exe.write_bytes(b'fixture')
            player = root / 'MiaView_Web' / 'player'
            (player / 'sdk').mkdir(parents=True)
            (player / 'renderer').mkdir()
            (player / 'sdk' / 'index.mjs').write_text('export {}', encoding='utf-8')
            (player / 'renderer' / 'miacode-preview.js').write_bytes(b'js')
            (player / 'renderer' / 'miacode-preview.wasm').write_bytes(b'wasm')
            (player / 'renderer' / 'index.html').write_text('<html></html>', encoding='utf-8')
            (player / 'renderer' / 'build-identity.json').write_text(
                '{"version":"fixture-build"}', encoding='utf-8')
            self.assertFalse(external_tools.miaview_ready(player))
            (player / 'renderer' / 'artifact-manifest.json').write_text('{"files":[]}', encoding='utf-8')
            with patch.object(external_tools.Path, 'home', return_value=root), \
                 patch.object(external_tools, 'CONFIG', root / 'external_tools.json'), \
                 patch.object(external_tools, 'MIAVIEW_PLAYER', player):
                self.assertEqual(external_tools.find_miacode(), exe.resolve())
                tools = external_tools.tool_status()
            self.assertTrue(tools['miaview']['available'])
            self.assertEqual(tools['miaview']['kind'], 'bundled')
            self.assertEqual(tools['miaview']['version'], 'fixture-build')
            self.assertTrue(tools['miacode']['available'])
            self.assertEqual(Path(tools['miacode']['path']), exe.resolve())

    def test_saved_miacode_path_is_preferred(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            exe = root / 'custom' / 'MiaCode.exe'
            exe.parent.mkdir()
            exe.write_bytes(b'fixture')
            with patch.object(external_tools, 'CONFIG', root / 'external_tools.json'):
                external_tools.save_miacode(exe)
                self.assertEqual(external_tools.find_miacode(), exe.resolve())

    def test_rejects_non_miacode_executable(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            exe = root / 'other.exe'
            exe.write_bytes(b'fixture')
            with patch.object(external_tools, 'CONFIG', root / 'external_tools.json'):
                with self.assertRaises(ValueError):
                    external_tools.save_miacode(exe)


if __name__ == '__main__':
    unittest.main()
