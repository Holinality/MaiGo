"""Copy a chart background or an MP3 cover without modifying the source."""
import io
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile


_MAX_TAG_BYTES = 32 << 20
_BACKGROUND_NAMES = ('bg.png', 'bg.jpg', 'bg.jpeg')


def _image_extension(header):
    if (len(header) >= 24 and header[:16] == b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR'
            and int.from_bytes(header[16:20], 'big') and int.from_bytes(header[20:24], 'big')):
        return '.png'
    if len(header) >= 4 and header.startswith(b'\xff\xd8\xff'):
        return '.jpg'
    return None


def _synchsafe(value):
    size = 0
    for byte in value:
        if byte & 0x80:
            raise ValueError('Invalid ID3 tag or frame length')
        size = (size << 7) | byte
    return size


def _picture(payload, version):
    if not payload or payload[0] not in (0, 1, 2, 3):
        return None
    encoding = payload[0]
    if version == 2:
        picture_type = 4  # PIC uses a fixed three-byte format.
    else:
        end = payload.find(b'\x00', 1)
        if end < 0 or payload[1:end] == b'-->':
            return None  # Linked art is intentionally not retrieved.
        picture_type = end + 1
    if picture_type + 1 >= len(payload):
        return None
    first = picture_type + 1
    width = 2 if encoding in (1, 2) else 1
    terminator = b'\x00' * width
    end = payload.find(terminator, first)
    while end >= 0 and (end - first) % width:
        end = payload.find(terminator, end + 1)
    image = payload[end + width:] if end >= 0 else b''
    return (payload[picture_type], image) if _image_extension(image) else None


def _embedded_cover(audio):
    # Read only the bounded leading ID3v2 tag, never the MP3 audio stream.
    with audio.open('rb') as stream:
        header = stream.read(10)
        if len(header) != 10 or not header.startswith(b'ID3') or header[3] not in (2, 3, 4):
            return None
        version, flags = header[3], header[5]
        size = _synchsafe(header[6:10])
        if size > _MAX_TAG_BYTES or (version == 2 and flags & 0x40):
            return None
        tag = stream.read(size)
    if len(tag) != size:
        return None
    if version < 4 and flags & 0x80:
        tag = tag.replace(b'\xff\x00', b'\xff')

    position = 0
    if version >= 3 and flags & 0x40:
        if len(tag) < 4:
            return None
        position = 4 + int.from_bytes(tag[:4], 'big') if version == 3 else _synchsafe(tag[:4])
        if position < 4 or position > len(tag):
            return None
    header_size = 6 if version == 2 else 10
    id_width = 3 if version == 2 else 4
    first_image = None
    while position + header_size <= len(tag):
        frame = tag[position:position + header_size]
        frame_id = frame[:id_width]
        if not frame_id.strip(b'\x00'):
            break
        length = frame[id_width:2 * id_width]
        frame_length = _synchsafe(length) if version == 4 else int.from_bytes(length, 'big')
        position += header_size
        end = position + frame_length
        if end > len(tag):
            return None
        body = tag[position:end] if frame_id in (b'PIC', b'APIC') else None
        position = end
        if body is None:
            continue
        if version == 3:
            if frame[9] & 0xc0:  # Compressed or encrypted frames.
                continue
            if frame[9] & 0x20:
                body = body[1:]
        elif version == 4:
            if frame[9] & 0x0c:
                continue
            if flags & 0x80 or frame[9] & 0x02:
                body = body.replace(b'\xff\x00', b'\xff')
            if frame[9] & 0x40:
                body = body[1:]
            if frame[9] & 0x01:
                body = body[4:]
        picture = _picture(body, version)
        if picture:
            picture_type, image = picture
            if picture_type == 3:
                return image
            if first_image is None and picture_type not in (1, 2):
                first_image = image
    return first_image


def _publish(stream, output_dir, extension):
    destination = output_dir / ('bg' + extension)
    pending = None
    try:
        with NamedTemporaryFile(dir=output_dir, prefix='.bg-', delete=False) as file:
            pending = Path(file.name)
            shutil.copyfileobj(stream, file)
        # Commit the completed image without overwriting an existing file.
        if os.name == 'nt':
            pending.rename(destination)
        else:
            os.link(pending, destination)
        return destination
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def copy_background(audio, output_dir):
    """Return the exported image path, or None if no optional art is available."""
    audio, output_dir = Path(audio), Path(output_dir)
    try:
        # Preserve existing output art, including case variants on Windows.
        if any(file.name.casefold() in _BACKGROUND_NAMES for file in output_dir.iterdir()):
            return None
        names = sorted(audio.parent.iterdir(), key=lambda path: path.name)
    except OSError:
        return None
    for name in _BACKGROUND_NAMES:
        for source in names:
            if source.name.casefold() != name:
                continue
            try:
                with source.open('rb') as stream:
                    extension = _image_extension(stream.read(24))
                    if extension:
                        stream.seek(0)
                        return _publish(stream, output_dir, extension)
            except OSError:
                continue
    if audio.suffix.casefold() == '.mp3':
        try:
            image = _embedded_cover(audio)
            if image:
                return _publish(io.BytesIO(image), output_dir, _image_extension(image))
        except (OSError, ValueError):
            pass
    return None
