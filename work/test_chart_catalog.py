import unittest
import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from chart_catalog import (Catalog, SNAPSHOT_SCHEMA, URLS, audit, eligible, local_identity,
                           main, normalize, official_chart_fingerprints)
from mct_v4_dashboard import audit_training_source

def row(provider, kind='standard', constant=12.4, identity='8'):
    return dict(provider=provider, provider_id=identity, title='Test', difficulty=5,
                chart_type=kind, constant=constant)

class CatalogTests(unittest.TestCase):
    def test_only_the_bundled_example_can_start_without_catalog(self):
        import mct_v4_dashboard as dashboard
        with TemporaryDirectory() as tmp,patch.object(dashboard,'ROOT',Path(tmp)):
            demo=Path(tmp)/'examples'/'training-demo'
            song=demo/'[DX] Example'
            song.mkdir(parents=True)
            (song/'maidata.txt').write_text('&title=Example\n&lv_5=12.1\n&inote_5=(120){4}1,E\n',encoding='utf8')
            report=audit_training_source(demo,None)
            self.assertTrue(report['local_demo_only'])
            self.assertEqual(report['counts'],{'weak':1})
            self.assertEqual(report['charts'][0]['level_source'],'local_display_approximation')
            self.assertEqual(report['charts'][0]['chart_type'],'dx')
            with self.assertRaisesRegex(ValueError,'核对报告'):
                audit_training_source(song,None)
            with self.assertRaisesRegex(ValueError,'snapshot.json'):
                audit_training_source(demo,Path(tmp)/'broken-catalog')

    def test_explicit_local_levels_keep_approximate_provenance(self):
        with TemporaryDirectory() as tmp:
            src=Path(tmp)
            song=src/'[DX] Local'
            song.mkdir()
            (song/'maidata.txt').write_text('&title=Local\n&lv_5=13+\n&inote_5=(120){4}1,E\n',encoding='utf8')
            report=audit_training_source(src,None,local_levels=True)
            self.assertTrue(report['local_levels_only'])
            self.assertNotIn('local_demo_only',report)
            self.assertEqual(report['counts'],{'weak':1})
            chart=report['charts'][0]
            self.assertEqual((chart['constant'],chart['chart_type']),(13.5,'dx'))
            self.assertEqual(chart['level_source'],'local_display_approximation')
            for bad in ('false',1,None):
                with self.assertRaises(ValueError):
                    audit_training_source(src,None,local_levels=bad)
            with self.assertRaises(ValueError):
                audit_training_source(src,src,local_levels=True)
            with self.assertRaisesRegex(ValueError,'核对报告'):
                audit_training_source(src,None)

    def test_selected_source_is_audited_before_training(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp); catalog=root/'catalog'
            official=root/'official'/'[DX] Test';official.mkdir(parents=True)
            (official/'maidata.txt').write_text('&title=Test\n&inote_5=(120){4}1,E\n',encoding='utf-8')
            source=root/'source';song=source/'[DX] Test';song.mkdir(parents=True)
            (song/'maidata.txt').write_text('&title=Test\n&lv_5=12\n&inote_5=(120){4}1, || note\nE\n',encoding='utf-8')
            custom=source/'community';custom.mkdir()
            (custom/'maidata.txt').write_text(
                '&title=Test\n&lv_5=7\n&des_5=Community Author\n&inote_5=(120){4}8,E\n',encoding='utf-8')
            payloads = {
                URLS['lxns']: {'songs': [{'id': 8, 'title': 'Test', 'difficulties': {'dx': [
                    {'difficulty': 3, 'level_value': 12.4, 'level': '12'}]}}]},
                URLS['diving_fish']: [
                    {'id': 10008, 'title': 'Test', 'type': 'DX', 'ds': [3, 6, 9, 12.4],
                     'level': ['3', '6', '9', '12']}],
            }
            argv = ['chart_catalog', '--source', str(source), '--output', str(catalog),
                    '--official-source', str(official.parent)]
            with patch('sys.argv', argv), patch('chart_catalog.urlopen', side_effect=lambda url, timeout: BytesIO(
                    json.dumps(payloads[url]).encode('utf-8'))):
                main()
            snapshot = json.loads((catalog/'snapshot.json').read_text(encoding='utf-8'))
            raw = audit(source, snapshot)
            self.assertEqual(raw['counts'], {'verified': 1, 'unverified_chart_identity': 1})
            report=audit_training_source(source,catalog)
            self.assertEqual(report['counts'], {'verified': 1, 'weak': 1})
            verified, weak = sorted(report['charts'], key=lambda entry: entry['chart_type'])
            self.assertEqual(Path(verified['chart']),song/'maidata.txt')
            self.assertEqual((verified['constant'], verified['chart_type']), (12.4, 'dx'))
            self.assertEqual(Path(weak['chart']),custom/'maidata.txt')
            self.assertEqual((weak['constant'], weak['chart_type']), (7.0, 'unknown'))
            self.assertEqual(weak['catalog_status'], 'unverified_chart_identity')
            self.assertEqual(weak['level_source'], 'local_display_approximation')
            unrelated=root/'unrelated';other=unrelated/'Different';other.mkdir(parents=True)
            (other/'maidata.txt').write_text('&title=Different\n&lv_5=12\n&inote_5=(120){4}1,E\n',encoding='utf-8')
            weak=audit_training_source(unrelated,catalog)
            self.assertEqual(weak['counts']['weak'],1)
            self.assertEqual(weak['charts'][0]['chart_type'],'unknown')
            self.assertEqual(weak['charts'][0]['level_source'],'local_display_approximation')

    def test_legacy_metadata_never_verifies_local_content(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp)
            (source/'maidata.txt').write_text(
                '&title=Test[DX]\n&lv_5=7\n&inote_5=(120){4}1,E\n', encoding='utf-8')
            snapshot = dict(schema='mct-chart-catalog-1', retrieved_at='test',
                            charts=[row(provider, 'dx') for provider in URLS])
            report = audit(source, snapshot)
            self.assertEqual(report['counts'], {'unverified_chart_identity': 1})
            self.assertNotIn('constant', report['charts'][0])

    def test_content_verification_is_per_difficulty_and_includes_offset(self):
        clean = '&title=Test[DX]\n&first=0\n&inote_4=(120){4}1,E\n&inote_5=(120){4}2,E\n'
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            official, source = root/'official', root/'source'
            official.mkdir()
            source.mkdir()
            (official/'maidata.txt').write_text(clean, encoding='utf-8')
            (source/'maidata.txt').write_text(clean.replace('&first=0', '&first=0\n&first_5=0.125'),
                                              encoding='utf-8')
            snapshot = dict(schema=SNAPSHOT_SCHEMA, retrieved_at='test',
                            charts=[dict(row(p, 'dx'), difficulty=d) for p in URLS for d in (4, 5)])
            snapshot['official_charts'] = official_chart_fingerprints(official, Catalog(snapshot))
            result = audit(source, snapshot)
            self.assertEqual([(r['difficulty'], r['status']) for r in result['charts']],
                             [(4, 'verified'), (5, 'unverified_chart_identity')])

    def test_bank_rejects_legacy_audit_and_detects_changes_after_verification(self):
        import numpy as np
        from mct_v4_bank import HOP, SR, build, hash_file

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            official, source, cache = root/'official', root/'source', root/'cache'
            official.mkdir()
            cache.mkdir()
            text = '&title=Test[DX]\n&inote_5=(120){4}1,2,3,4,5,6,7,8,E\n'
            (official/'maidata.txt').write_text(text, encoding='utf-8')
            charts = []
            for name in ('unchanged', 'changed'):
                song = source/name
                song.mkdir(parents=True)
                chart = song/'maidata.txt'
                chart.write_text(text, encoding='utf-8')
                charts.append(chart)
                (song/'track.wav').write_bytes(b'cached audio')
            digest = hash_file(charts[0].with_name('track.wav'))
            np.save(cache/(digest+'.npy'), np.zeros((round(8*SR/HOP), 80), dtype=np.float32))
            (cache/'schema.json').write_text('{"complete": true}', encoding='utf-8')
            (cache/'official_profiles.json').write_text(json.dumps([dict(audio_sha256=digest, split='train')]),
                                                        encoding='utf-8')
            snapshot = dict(schema=SNAPSHOT_SCHEMA, retrieved_at='test',
                            charts=[row(p, 'dx') for p in URLS])
            snapshot['official_charts'] = official_chart_fingerprints(official, Catalog(snapshot))
            report = audit(source, snapshot)
            audit_path = root/'audit.json'
            audit_path.write_text(json.dumps(dict(report, schema='mct-chart-catalog-audit-1')), encoding='utf-8')
            output = root/'bank'
            with self.assertRaisesRegex(ValueError, '--official-source'):
                build(source, cache, output, catalog_audit=audit_path)
            self.assertFalse(output.exists())

            audit_path.write_text(json.dumps(report), encoding='utf-8')
            charts[1].write_text(text.replace('1,2', '8,2'), encoding='utf-8')
            manifest = build(source, cache, output, catalog_audit=audit_path)
            self.assertEqual(manifest['counts']['charts'], 1)
            exclusions = json.loads((output/'exclusions.json').read_text(encoding='utf-8'))
            self.assertEqual(len(exclusions), 1)
            self.assertEqual(Path(exclusions[0]['chart']), charts[1])
            self.assertIn('谱面内容在定数核对后已改变', exclusions[0]['reason'])

    def test_explicit_exporter_tags(self):
        self.assertEqual(local_identity('LOVE ＆ JOY[SD]', '10'), ('LOVE ＆ JOY','standard'))
        self.assertEqual(local_identity('Test[SD]', '[DX] Test'), ('Test','conflict'))
        self.assertEqual(local_identity('Test', '100008'), ('Test',None))
    def resolve(self, rows, kind=None):
        return Catalog({'charts': rows}).resolve('Test', 5, kind)

    def test_exact_boundary_and_type(self):
        r=self.resolve([row('lxns'),row('diving_fish')])
        self.assertTrue(eligible(r, chart_type='standard', constant=12))
        self.assertFalse(eligible(r, chart_type='dx', constant=12))
        self.assertFalse(eligible(r, chart_type='standard', constant=11.9))

    def test_conflicts_are_not_averaged(self):
        self.assertEqual(self.resolve([row('lxns'),row('diving_fish',constant=12.5)])['status'],'constant_conflict')

    def test_both_types_require_explicit_selection(self):
        rows=[row(p,k) for p in ('lxns','diving_fish') for k in ('standard','dx')]
        self.assertEqual(self.resolve(rows)['status'],'ambiguous_type')
        self.assertEqual(self.resolve(rows,'dx')['status'],'verified')

    def test_single_source_and_duplicate_title_fail_closed(self):
        self.assertEqual(self.resolve([row('lxns')])['status'],'single_source')
        self.assertEqual(self.resolve([row('lxns'),row('lxns',identity='9')])['status'],'ambiguous_song')

    def test_provider_difficulty_to_simai(self):
        rows=normalize('lxns',{'songs':[{'id':8,'title':'Test','difficulties':{'standard':[
            {'difficulty':3,'level_value':12.4,'level':'12','version':10000}]}}]})
        self.assertEqual(rows[0]['difficulty'],5)
        self.assertEqual(rows[0]['constant'],12.4)

if __name__ == '__main__': unittest.main()
