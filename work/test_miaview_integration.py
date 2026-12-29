from pathlib import Path
import hashlib
from http.server import ThreadingHTTPServer
import json
from threading import Thread
import unittest
from urllib.error import URLError
from urllib.request import urlopen

import training_dashboard


class MiaViewIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.player = training_dashboard.MIAVIEW_WEB

    def test_saved_player_matches_fetch_manifest(self):
        metadata = json.loads((self.player / 'MIAVIEW_LOCAL.json').read_text(encoding='utf-8'))
        self.assertEqual(metadata['schema'], 'maigo-miaview-local/1')
        self.assertEqual(metadata['build']['protocolVersion'], 1)
        self.assertGreaterEqual(len(metadata['files']), 40)
        self.assertIn('renderer/artifact-manifest.json', {item['path'] for item in metadata['files']})
        for item in metadata['files']:
            path = self.player / item['path']
            with self.subTest(path=item['path']):
                self.assertTrue(path.is_file())
                payload = path.read_bytes()
                self.assertEqual(len(payload), item['byteSize'])
                self.assertEqual(hashlib.sha256(payload).hexdigest(), item['sha256'])
        wasm = self.player / 'renderer' / 'miacode-preview.wasm'
        # Upstream split preview and analysis into separate WASM modules.
        # Validate the actual modules against the renderer's manifest.
        manifest = json.loads((self.player / 'renderer/artifact-manifest.json').read_text(encoding='utf-8'))
        modules = [r for r in manifest['files'] if r['path'].endswith('.wasm')]
        self.assertIn(wasm.name, [r['path'] for r in modules])
        for item in modules:
            path = self.player / 'renderer' / item['path']
            payload = path.read_bytes()
            self.assertEqual(payload[:8], b'\x00asm\x01\x00\x00\x00')
            self.assertEqual(len(payload), item['byteSize'])
            self.assertEqual(hashlib.sha256(payload).hexdigest(), item['sha256'])
            if item.get('url'):
                relative = 'renderer/' + item['url']
                resolved = training_dashboard.miaview_asset(relative)
                self.assertIsNotNone(resolved)
                self.assertEqual(resolved.read_bytes(), payload)

    def test_local_asset_route_rejects_traversal(self):
        self.assertTrue(training_dashboard.miaview_available())
        self.assertEqual(training_dashboard.miaview_asset('renderer').name, 'index.html')
        self.assertEqual(training_dashboard.miaview_asset('sdk/index.mjs'),
                         (self.player / 'sdk' / 'index.mjs').resolve())
        for unsafe in ('../work/app_version.py', '..%2Fwork%2Fapp_version.py', '..\\work\\app_version.py'):
            with self.subTest(path=unsafe):
                self.assertIsNone(training_dashboard.miaview_asset(unsafe))

    def test_preview_page_uses_local_web_player(self):
        page = Path(__file__).with_name('chart_preview_official.html').read_text(encoding='utf-8')
        self.assertIn("from '/miaview/sdk/index.mjs'", page)
        self.assertIn("rendererUrl:'/miaview/renderer/index.html'", page)
        self.assertIn('maidata:documentData.maidata', page)
        self.assertNotIn('https://team-miacode.github.io', page)

    def test_local_server_serves_wasm_and_es_modules(self):
        server = ThreadingHTTPServer(('127.0.0.1', 0), training_dashboard.Handler)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base = f'http://127.0.0.1:{server.server_port}/miaview/'
        try:
            with urlopen(base + 'sdk/index.mjs', timeout=5) as response:
                self.assertEqual(response.status, 200)
                self.assertIn('text/javascript', response.headers['Content-Type'])
                self.assertIn(b'createPreview', response.read())
            with urlopen(base + 'renderer/build-identity.json', timeout=5) as response:
                self.assertEqual(response.status, 200)
                self.assertEqual(json.load(response)['protocolVersion'], 1)
            with urlopen(f'http://127.0.0.1:{server.server_port}/assets/maigo-wordmark.png', timeout=5) as response:
                self.assertEqual(response.status, 200)
                self.assertEqual(response.headers['Content-Type'], 'image/png')
                self.assertEqual(response.read(8), b'\x89PNG\r\n\x1a\n')
        except (PermissionError, URLError) as error:
            self.skipTest(f'Local loopback is blocked by this sandbox: {error}')


if __name__ == '__main__':
    unittest.main()
