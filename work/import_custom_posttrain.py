"""Inspect and safely import a community chart ZIP without trusting its labels.

This is a separate data source, not an official-chart audit or a training job.
ZIP folder names may have broken legacy encoding, so identify songs by UUID.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import stat
import zipfile


GUID = re.compile(r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}', re.I)
EXPECTED_SCHEMA = 'maichart-training-manifest-v1'


def song_id(name):
    matches = GUID.findall(name)
    if len(matches) != 1:
        raise ValueError('Missing or ambiguous song UUID: ' + name)
    return matches[0].lower()


def inspect(archive):
    with zipfile.ZipFile(archive) as source:
        members = source.infolist()
        if len(members) > 5000 or sum(item.file_size for item in members) > 4 * 1024**3:
            raise ValueError('Unexpected ZIP size or entry count')
        for item in members:
            path = PurePosixPath(item.filename)
            if path.is_absolute() or '..' in path.parts or '\\' in item.filename:
                raise ValueError('Unsafe ZIP path: ' + item.filename)
            if stat.S_ISLNK(item.external_attr >> 16):
                raise ValueError('ZIP symlinks are not accepted')
        manifest = json.loads(source.read('training_manifest.json'))
        annotations = json.loads(source.read('quality_annotations.json'))
        if manifest.get('schema') != EXPECTED_SCHEMA:
            raise ValueError('Unknown training manifest schema')
        files = {}
        for item in members:
            if item.is_dir() or '/' not in item.filename:
                continue
            name = PurePosixPath(item.filename).name.lower()
            if name not in ('maidata.txt', 'track.mp3', 'bg.jpg'):
                continue
            guid = song_id(item.filename)
            key = guid, name
            if key in files:
                raise ValueError('Duplicate file for UUID: ' + str(key))
            files[key] = item
        songs = manifest.get('songs', [])
        if len(songs) != manifest.get('song_count') or len({song_id(row['song_id']) for row in songs}) != len(songs):
            raise ValueError('Manifest count or song UUIDs disagree')
        from chart_schema_v3 import parse_chart
        parse_failures = []
        usable = 0
        for row in songs:
            guid = song_id(row['song_id'])
            if (guid, 'maidata.txt') not in files or (guid, 'track.mp3') not in files:
                raise ValueError('Missing chart or audio for song: ' + guid)
            try:
                chart = source.read(files[guid, 'maidata.txt']).decode('utf-8-sig')
            except UnicodeError as exc:
                parse_failures.append(dict(song=guid, difficulty=None, reason='UTF-8: ' + str(exc)))
                continue
            for diff in row.get('difficulties', []):
                if not diff.get('event_usable_for_training'):
                    continue
                try:
                    parse_chart(chart, diff['difficulty_index'])
                    usable += 1
                except Exception as exc:
                    parse_failures.append(dict(song=guid, difficulty=diff['difficulty_index'],
                                               reason=str(exc)[:240]))
        labels = Counter(str(row.get('label')) for row in annotations.get('records', []))
        return manifest, annotations, files, dict(
            songs=len(songs), archive_usable_difficulties=manifest.get('usable_difficulty_count'),
            locally_parsed_difficulties=usable, parse_failures=parse_failures,
            annotation_labels=dict(labels), annotation_policy='unverified community claims; no automatic 2.15x weighting',
            extra_audio_files=sum(key[1] == 'track.mp3' for key in files) - len(songs))


def copy_member(source, member, destination, expected_sha=None):
    destination.parent.mkdir(parents=True, exist_ok=True)
    pending = destination.with_name(destination.name + '.importing')
    if pending.exists():
        raise FileExistsError('Previous incomplete import requires inspection: ' + str(pending))
    digest = hashlib.sha256()
    try:
        with source.open(member) as input_stream, pending.open('xb') as output_stream:
            for block in iter(lambda: input_stream.read(1024 * 1024), b''):
                digest.update(block)
                output_stream.write(block)
        actual = digest.hexdigest()
        if expected_sha and actual != expected_sha:
            raise ValueError('Audio hash mismatch: ' + str(destination))
        if destination.exists():
            old = hashlib.sha256(destination.read_bytes()).hexdigest()
            if old != actual:
                raise FileExistsError('Existing imported file differs: ' + str(destination))
            pending.unlink()
        else:
            pending.replace(destination)
        return actual
    except Exception:
        pending.unlink(missing_ok=True)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--extract', action='store_true')
    args = parser.parse_args()
    manifest, annotations, files, report = inspect(args.archive)
    if not args.extract:
        print(json.dumps(report, ensure_ascii=False))
        return
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError('Import requires a new empty output directory')
    args.output.mkdir(parents=True, exist_ok=True)
    annotation_audio = {}
    for row in annotations.get('records', []):
        guid = song_id(row['song_id'])
        if row.get('audio_sha256'):
            previous = annotation_audio.setdefault(guid, row['audio_sha256'])
            if previous != row['audio_sha256']:
                raise ValueError('Conflicting audio hashes: ' + guid)
    extracted = []
    with zipfile.ZipFile(args.archive) as source:
        for row in manifest['songs']:
            guid = song_id(row['song_id'])
            hashes = {}
            for name in ('maidata.txt', 'track.mp3', 'bg.jpg'):
                member = files.get((guid, name))
                if member is not None:
                    hashes[name] = copy_member(source, member, args.output / 'source' / guid / name,
                                               annotation_audio.get(guid) if name == 'track.mp3' else None)
            extracted.append(dict(guid=guid, original_song_id=row['song_id'], files=hashes,
                                  difficulties=row.get('difficulties', [])))
    report.update(source_archive=str(args.archive.resolve()), imported_songs=len(extracted),
                  chart_type_policy='unverified; not eligible for official-only V4 training',
                  songs=extracted)
    (args.output / 'import-report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    (args.output / 'training_manifest.original.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    (args.output / 'quality_annotations.unverified.json').write_text(json.dumps(annotations, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('imported_songs', 'locally_parsed_difficulties',
                                            'archive_usable_difficulties', 'extra_audio_files')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
