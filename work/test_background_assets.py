import base64
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from background_assets import copy_background


_PNG = base64.b64decode(
    'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aFZ8AAAAASUVORK5CYII='
)


def _id3_size(size):
    return bytes((size >> shift) & 127 for shift in (21, 14, 7, 0))


def _tag(version, body):
    return b'ID3' + bytes((version, 0, 0)) + _id3_size(len(body)) + body + b'MP3-data'


def _apic(version, image, picture_type):
    description = 'Cover'.encode('utf-16le')
    field = b'\x01image/png\x00' + bytes((picture_type,)) + b'\xff\xfe' + description + b'\x00\x00' + image
    size = _id3_size(len(field)) if version == 4 else len(field).to_bytes(4, 'big')
    return b'APIC' + size + b'\x00\x00' + field


class BackgroundAssetTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.source = Path(directory.name) / 'song'
        self.source.mkdir()
        self.output = Path(directory.name) / 'generated'
        self.output.mkdir()
        self.audio = self.source / 'Track.MP3'

    def test_valid_sidecar_wins_and_case_variants_work(self):
        self.audio.write_bytes(_tag(3, _apic(3, _PNG, 3)))
        art = self.source / 'BG.JPG'
        # Signature wins over an incorrect source suffix.
        art.write_bytes(_PNG + b'explicit sidecar')
        actual = copy_background(self.audio, self.output)
        self.assertEqual(actual, self.output / 'bg.png')
        self.assertEqual(actual.read_bytes(), art.read_bytes())
        self.assertEqual(set(self.output.iterdir()), {actual})

    def test_front_apic_wins_when_sidecar_invalid(self):
        (self.source / 'bg.png').write_text('not art', encoding='ascii')
        for version in (3, 4):
            with self.subTest(version=version):
                tag = _apic(version, _PNG + b'back', 4) + _apic(version, _PNG, 3)
                self.audio.write_bytes(_tag(version, tag))
                path = copy_background(self.audio, self.output)
                self.assertEqual(path.read_bytes(), _PNG)
                self.assertEqual(self.audio.read_bytes(), _tag(version, tag))
                path.unlink()

    def test_legacy_pic_frame(self):
        field = b'\x00PNG\x03\x00' + _PNG
        self.audio.write_bytes(_tag(2, b'PIC' + len(field).to_bytes(3, 'big') + field))
        self.assertEqual(copy_background(self.audio, self.output).read_bytes(), _PNG)

    def test_copy_jpeg_and_keep_existing_background(self):
        self.audio.write_bytes(b'no ID3 tag')
        # JPEG SOI, APP marker and EOI. A signature test does not decode pixels.
        jpeg = b'\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9'
        (self.source / 'bg.jpeg').write_bytes(jpeg)
        exported = copy_background(self.audio, self.output)
        self.assertEqual(exported, self.output / 'bg.jpg')
        self.assertEqual(exported.read_bytes(), jpeg)
        (self.source / 'bg.png').write_bytes(_PNG)
        self.assertIsNone(copy_background(self.audio, self.output))
        self.assertEqual(set(self.output.iterdir()), {exported})
        self.assertEqual(exported.read_bytes(), jpeg)

    def test_invalid_missing_or_truncated_art_is_optional(self):
        (self.source / 'bg.jpg').write_bytes(b'not a valid JPEG')
        for corrupted in (b'', b'ID3\x04\x00\x00\xff\xff\xff\xff', _tag(4, b'APIC\x00\xff\x00\x00\x00\x00')):
            with self.subTest(corrupted=corrupted):
                self.audio.write_bytes(corrupted)
                self.assertIsNone(copy_background(self.audio, self.output))
                self.assertEqual(list(self.output.iterdir()), [])


if __name__ == '__main__':
    unittest.main()
