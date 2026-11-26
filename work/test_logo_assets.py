from pathlib import Path
import hashlib
import json
import struct
import unittest


class AnonLogoAssetsTests(unittest.TestCase):
    def setUp(self):
        self.assets = Path(__file__).with_name("assets")

    def test_saved_official_character_art_and_wrapper(self):
        text = (self.assets / "mct-logo.svg").read_text(encoding="utf-8")
        self.assertIn('aria-label="千早爱音 · Mai Go!!!!!"', text)
        self.assertIn('<image href="mct-logo.png"', text)
        self.assertNotIn("http://", text.replace('xmlns="http://www.w3.org/2000/svg"', ""))
        source = (self.assets / "anon-logo-source.webp").read_bytes()
        metadata = json.loads((self.assets / "ANON_LOGO_SOURCE.json").read_text(encoding="utf-8"))
        self.assertEqual(hashlib.sha256(source).hexdigest(), metadata["source_sha256"])
        self.assertEqual(metadata["official_page"], "https://bang-dream-on.bushimo.jp/character/mygo/chihaya-anon/")
        self.assertTrue(metadata["user_supplied"])
        logo = (self.assets / "mct-logo.png").read_bytes()
        self.assertEqual(logo[:8], b"\x89PNG\r\n\x1a\n")
        self.assertEqual(struct.unpack_from(">II", logo, 16), (512, 512))

    def test_windows_icon_contains_required_sizes(self):
        payload = (self.assets / "mct-logo.ico").read_bytes()
        reserved, kind, count = struct.unpack_from("<HHH", payload)
        self.assertEqual((reserved, kind), (0, 1))
        self.assertEqual(count, 7)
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

    def test_browser_and_desktop_consume_character_logo(self):
        html = Path(__file__).with_name("training_dashboard.html").read_text(encoding="utf-8")
        desktop = Path(__file__).with_name("mct_desktop_qt.py").read_text(encoding="utf-8")
        qml = Path(__file__).with_name("qml").joinpath("MctDashboard.qml").read_text(encoding="utf-8")
        self.assertGreaterEqual(html.count("mct-logo.png?v=anon-official-20261125"), 2)
        self.assertIn('alt="千早爱音"', html)
        self.assertIn('"../assets/mct-logo.png"', qml)
        self.assertIn('"assets" / "mct-logo.ico"', desktop)
        self.assertIn("/assets/anon-logo-source.webp?v=hero-20261125", html)
        self.assertNotIn("/assets/anon-stage-motif.svg", html)
        self.assertIn('"../assets/anon-logo-source.webp"', qml)
        self.assertNotIn("../assets/anon-stage-motif.svg", qml)


if __name__ == "__main__":
    unittest.main()
