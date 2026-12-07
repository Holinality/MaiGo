"""Versioned public chart metadata. Display levels are never exact constants.

Provider IDs stay namespaced. Provider agreement establishes the catalog
metadata. Local verification also requires a trusted chart content match.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import unicodedata
from urllib.request import urlopen

URLS = {
    'lxns': 'https://maimai.lxns.net/api/v0/maimai/song/list?notes=true',
    'diving_fish': 'https://www.diving-fish.com/api/maimaidxprober/music_data',
}
SNAPSHOT_SCHEMA = 'mct-chart-catalog-2'
AUDIT_SCHEMA = 'mct-chart-catalog-audit-2'

def title_key(title):
    return unicodedata.normalize('NFKC', title).strip().casefold()

def local_identity(title, folder):
    """Strip explicit exporter type tags, not arbitrary song-title punctuation."""
    tags = re.findall(r'^\[(SD|DX)\]|\[(SD|DX)\]$', title, re.I)
    hints = {a.upper() or b.upper() for a, b in tags}
    folder_tag = re.match(r'^\[(SD|DX)\]', folder, re.I)
    if folder_tag:
        hints.add(folder_tag[1].upper())
    clean = re.sub(r'^\[(?:SD|DX)\]\s*|\s*\[(?:SD|DX)\]$', '', title, flags=re.I)
    if len(hints) > 1:
        return clean, 'conflict'
    return clean, {'SD': 'standard', 'DX': 'dx'}.get(next(iter(hints), None))


def chart_fingerprint(text, difficulty):
    """Hash the selected chart body and its effective initial timing."""
    from chart_schema_v2 import chart_body, field

    body = re.sub(r'\|\|[^\r\n]*', '', chart_body(text, difficulty))
    body = re.sub(r'\s+', '', body)
    if not body:
        return None
    try:
        start = Fraction(field(text, f'first_{difficulty}') or field(text, 'first') or '0')
        bpm = Fraction(field(text, 'wholebpm') or '120')
    except (ValueError, ZeroDivisionError):
        return None
    return hashlib.sha256(f'{start}\n{bpm}\n{body}'.encode('utf-8')).hexdigest()


def _local_charts(source):
    from chart_schema_v2 import discover_difficulties, field, read_text

    for path in sorted(Path(source).rglob('maidata.txt')):
        text = read_text(path)
        title = field(text, 'title')
        clean_title, kind = local_identity(title, path.parent.name)
        for difficulty in discover_difficulties(text):
            yield path, text, title, clean_title, kind, difficulty


def normalize(provider, payload):
    rows = []
    for song in payload['songs'] if provider == 'lxns' else payload:
        if provider == 'lxns':
            charts = [(kind, d['difficulty'], d['level_value'], d.get('version'), d['level'])
                      for kind in ('standard', 'dx')
                      for d in song['difficulties'].get(kind, [])]
        else:
            kind = {'SD': 'standard', 'DX': 'dx'}.get(song['type'])
            if kind is None:
                continue
            charts = [(kind, i, ds, None, song['level'][i]) for i, ds in enumerate(song['ds'])]
        for kind, index, constant, version, display in charts:
            value = Decimal(str(constant))
            if not value.is_finite() or not 1 <= value <= Decimal('15.9') or index not in range(5):
                continue
            rows.append(dict(provider=provider, provider_id=str(song['id']), title=song['title'],
                             chart_type=kind, difficulty=index + 2, constant=float(value),
                             display_level=display, chart_version=version))
    return rows

class Catalog:
    def __init__(self, snapshot):
        self.snapshot = snapshot
        self.index = defaultdict(list)
        for row in snapshot['charts']:
            self.index[(title_key(row['title']), row['difficulty'])].append(row)

    def resolve(self, title, difficulty, chart_type=None):
        rows = self.index.get((title_key(title), difficulty), [])
        if chart_type is not None:
            rows = [r for r in rows if r['chart_type'] == chart_type]
        if not rows:
            return dict(status='missing')
        kinds = {r['chart_type'] for r in rows}
        if len(kinds) != 1:
            return dict(status='ambiguous_type', candidates=rows)
        identities = defaultdict(set)
        for r in rows:
            identities[r['provider']].add(r['provider_id'])
        if any(len(ids) != 1 for ids in identities.values()):
            return dict(status='ambiguous_song', candidates=rows)
        constants = {Decimal(str(r['constant'])) for r in rows}
        if len(constants) != 1:
            return dict(status='constant_conflict', candidates=rows)
        # Both providers must agree for the strict initial training manifest.
        if set(identities) != set(URLS):
            return dict(status='single_source', candidates=rows)
        return dict(status='verified', chart_type=rows[0]['chart_type'],
                    constant=rows[0]['constant'], sources=rows)

def eligible(reference, *, chart_type, constant):
    """Exact decimal +/-0.4 boundary; unknown metadata is never admissible."""
    return (reference.get('status') == 'verified' and reference.get('chart_type') == chart_type
            and abs(Decimal(str(reference['constant'])) - Decimal(str(constant))) <= Decimal('0.4'))


def official_chart_fingerprints(source, catalog):
    """Index the chart content supplied by an independently trusted source."""
    fingerprints = set()
    for _, text, _, title, kind, difficulty in _local_charts(source):
        if kind == 'conflict':
            continue
        match = catalog.resolve(title, difficulty, kind)
        if match['status'] == 'verified':
            digest = chart_fingerprint(text, difficulty)
            if digest:
                fingerprints.add((title_key(title), difficulty, match['chart_type'], digest))
    return [dict(title=title, difficulty=difficulty, chart_type=kind, sha256=digest)
            for title, difficulty, kind, digest in sorted(fingerprints)]


def audit(source, snapshot):
    from chart_schema_v2 import field

    catalog = Catalog(snapshot)
    official = defaultdict(set)
    if snapshot.get('schema') == SNAPSHOT_SCHEMA:
        for row in snapshot.get('official_charts', []):
            official[(row['title'], row['difficulty'], row['chart_type'])].add(row['sha256'])
    records = []
    for path, text, title, clean_title, kind, difficulty in _local_charts(source):
        result = (dict(status='type_tag_conflict') if kind == 'conflict' else
                  catalog.resolve(clean_title, difficulty, kind))
        if result['status'] == 'verified':
            known = official.get((title_key(clean_title), difficulty, result['chart_type']))
            digest = chart_fingerprint(text, difficulty) if known else None
            if digest is not None and digest in known:
                result['chart_sha256'] = digest
            else:
                result = dict(status='unverified_chart_identity')
        records.append(dict(chart=str(path), difficulty=difficulty, title=title,
                            local_display_level=field(text, f'lv_{difficulty}'), **result))
    return dict(schema=AUDIT_SCHEMA, snapshot_time=snapshot['retrieved_at'],
                counts=dict(Counter(r['status'] for r in records)), charts=records)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--official-source', type=Path, help='Directory of trusted official maidata exports')
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError('Choose a new directory; metadata snapshots are immutable')
    payloads = {}
    for name, url in URLS.items():
        with urlopen(url, timeout=60) as response:
            payloads[name] = json.load(response)
    snapshot = dict(schema=SNAPSHOT_SCHEMA, retrieved_at=datetime.now(timezone.utc).isoformat(),
                    region='CN', sources=URLS, charts=[r for name, data in payloads.items() for r in normalize(name, data)])
    if a.official_source is not None:
        snapshot['official_charts'] = official_chart_fingerprints(a.official_source, Catalog(snapshot))
        if not snapshot['official_charts']:
            raise ValueError('可信官谱目录中没有与两家定数目录一致的谱面')
    report = audit(a.source, snapshot)
    a.output.mkdir(parents=True)
    for name, data in dict(snapshot=snapshot, audit=report, **payloads).items():
        (a.output / (name + '.json')).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(dict(output=str(a.output), counts=report['counts']), ensure_ascii=False), flush=True)

if __name__ == '__main__':
    main()
