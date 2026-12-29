"""Both MiaView Pages layouts must install the same verified local bytes."""
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

spec = spec_from_file_location('miaview_bundler', Path(__file__).parent/'tools/fetch_miaview_player.py')
bundler = module_from_spec(spec)
spec.loader.exec_module(bundler)


class PlayerFetchTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.payload = b'\x00asm\x01\x00\x00\x00'
        self.digest = hashlib.sha256(self.payload).hexdigest()
        self.entry = dict(path='miacode-preview.wasm', byteSize=len(self.payload), sha256=self.digest)
        self.url = '../wasm/' + self.digest + '.wasm'

    def fake_fetch(self, source, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(self.payload)
        return len(self.payload), self.digest

    def test_verified_legacy_and_hashed_paths(self):
        local = 'renderer/miacode-preview.wasm'
        for entry, expected in [(self.entry, [local]), (dict(self.entry,url=self.url), [self.url[3:],local])]:
            with patch.object(bundler, 'download', self.fake_fetch):
                rows = bundler.install_renderer_file(entry, self.root)
            self.assertEqual([r['path'] for r in rows], expected)
            for path in expected:
                self.assertEqual((self.root/path).read_bytes(), self.payload)

    def test_invalid_data_preserves_installed_module(self):
        old = self.root/'renderer/miacode-preview.wasm'
        old.parent.mkdir()
        old.write_bytes(b'old')
        with patch.object(bundler, 'download', self.fake_fetch):
            with self.assertRaisesRegex(ValueError,'identity'):
                bundler.install_renderer_file(dict(self.entry, byteSize=9), self.root)
        self.assertEqual(old.read_bytes(), b'old')

    def test_untrusted_paths_never_fetch(self):
        with patch.object(bundler, 'download') as get:
            for bad in [dict(url='https://example.invalid/asset.wasm'), dict(path='../secret'),
                        dict(path='nested/../../secret'), dict(url='../wasm/other.wasm'),
                        dict(path='other.js', url=self.url)]:
                with self.assertRaises(ValueError):
                    bundler.install_renderer_file({**self.entry, **bad}, self.root)
            get.assert_not_called()
