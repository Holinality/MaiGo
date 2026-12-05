from pathlib import Path
import struct
import unittest


class WordmarkAssetsTests(unittest.TestCase):
    def setUp(self):
        self.assets = Path(__file__).with_name("assets")

    def test_release_assets_are_the_transparent_wordmark_and_icon(self):
        self.assertEqual({path.name for path in self.assets.iterdir()},
                         {"maigo-wordmark.png", "maigo-wordmark.ico"})
        logo = (self.assets / "maigo-wordmark.png").read_bytes()
        self.assertEqual(logo[:8], b"\x89PNG\r\n\x1a\n")
        width, height = struct.unpack_from(">II", logo, 16)
        self.assertGreater(width, height)
        self.assertEqual(logo[25], 6)  # RGBA PNG

    def test_windows_icon_contains_required_sizes(self):
        payload = (self.assets / "maigo-wordmark.ico").read_bytes()
        reserved, kind, count = struct.unpack_from("<HHH", payload)
        self.assertEqual((reserved, kind), (0, 1))
        self.assertGreaterEqual(count, 4)
        sizes = {payload[6 + i * 16] or 256 for i in range(count)}
        self.assertTrue({16, 32, 48, 256}.issubset(sizes))
        for index in range(count):
            width, height, colors, reserved_byte, planes, bits, length, offset = struct.unpack_from(
                "<BBBBHHII", payload, 6 + index * 16
            )
            self.assertEqual(width, height)
            self.assertEqual((colors, reserved_byte, planes, bits), (0, 0, 1, 32))
            self.assertLessEqual(offset + length, len(payload))
            self.assertEqual(payload[offset:offset + 8], b"\x89PNG\r\n\x1a\n")

    def test_browser_and_desktop_use_the_same_complete_logo(self):
        html = Path(__file__).with_name("training_dashboard.html").read_text(encoding="utf-8")
        desktop = Path(__file__).with_name("mct_desktop_qt.py").read_text(encoding="utf-8")
        qml = Path(__file__).with_name("qml").joinpath("MctDashboard.qml").read_text(encoding="utf-8")
        self.assertIn('src="/assets/maigo-wordmark.png" alt="MaiGo!!!!!"', html)
        self.assertIn('href="/assets/maigo-wordmark.ico"', html)
        self.assertIn('"../assets/maigo-wordmark.png"', qml)
        self.assertIn('"assets" / "maigo-wordmark.ico"', desktop)


if __name__ == "__main__":
    unittest.main()
