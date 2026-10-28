import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from chart_catalog import Catalog, eligible, normalize, local_identity
from mct_v4_dashboard import audit_training_source

def row(provider, kind='standard', constant=12.4, identity='8'):
    return dict(provider=provider, provider_id=identity, title='Test', difficulty=5,
                chart_type=kind, constant=constant)

class CatalogTests(unittest.TestCase):
    def test_selected_source_is_audited_before_training(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp); catalog=root/'catalog';catalog.mkdir()
            source=root/'source';song=source/'[DX] Test';song.mkdir(parents=True)
            (song/'maidata.txt').write_text('&title=Test\n&lv_5=12\n&inote_5=(120){4}1,E\n',encoding='utf-8')
            snapshot=dict(retrieved_at='test',charts=[row(provider,'dx') for provider in ('lxns','diving_fish')])
            (catalog/'snapshot.json').write_text(json.dumps(snapshot),encoding='utf-8')
            report=audit_training_source(source,catalog)
            self.assertEqual(report['counts']['verified'],1)
            self.assertEqual(Path(report['charts'][0]['chart']),song/'maidata.txt')
            unrelated=root/'unrelated';other=unrelated/'Different';other.mkdir(parents=True)
            (other/'maidata.txt').write_text('&title=Different\n&lv_5=12\n&inote_5=(120){4}1,E\n',encoding='utf-8')
            weak=audit_training_source(unrelated,catalog)
            self.assertEqual(weak['counts']['weak'],1)
            self.assertEqual(weak['charts'][0]['chart_type'],'unknown')
            self.assertEqual(weak['charts'][0]['level_source'],'local_display_approximation')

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
