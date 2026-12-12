import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import model_registry as registry


class ModelRegistryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.candidate = self.root/'candidate.pt'
        self.baseline = self.root/'planner.pt'
        self.initial = self.root/'initial.pt'
        for path, data in ((self.candidate,b'Anon trained'),(self.baseline,b'legacy planner'),(self.initial,b'initial transformer')):
            path.write_bytes(data)
        self.report = self.root/'comparison.json'

    def register(self, name='Anon', revision='20261208-first', path=None):
        return registry.register_candidate(self.root,name,path or self.candidate,model_family=name,revision=revision)

    def write_report(self, candidate=None):
        candidate = candidate or self.candidate
        digest = registry.sha256(candidate)
        value = dict(schema=registry.COMPARISON_SCHEMA, passed=True,
                     candidate_checkpoint=str(candidate),candidate_sha256=digest,
                     baseline_checkpoint=str(self.baseline),baseline_sha256=registry.sha256(self.baseline),
                     comparisons=dict(heldout=dict(passed=True,candidate_sha256=digest,
                         initial_checkpoint=str(self.initial),initial_sha256=registry.sha256(self.initial)),
                         generation=dict(passed=True,candidate_sha256=digest)))
        self.report.write_text(json.dumps(value),encoding='utf-8')
        return value

    def promote(self, name='Anon', revision='20261208-first'):
        return registry.promote(self.root,name,self.report,revision=revision)

    def test_candidate_has_no_default(self):
        self.register()
        self.assertFalse(registry.named_models(self.root)[0]['is_default'])
        self.assertIsNone(registry._read(self.root)['default'])
        self.assertEqual(registry.default_checkpoint(registry.decorate_checkpoints(self.root,[
            dict(path=str(self.candidate),label='weights')])), '')

    def test_unregistered_sidecar_cannot_declare_itself_default(self):
        choices=[dict(path=str(self.candidate),label='weights',is_default=True)]
        decorated=registry.decorate_checkpoints(self.root,choices)
        self.assertEqual(registry.default_checkpoint(decorated),'')
        self.assertNotIn('is_default',decorated[0])

    def test_malformed_reports_cannot_change_default(self):
        self.register()
        for value in ([],None,{'comparisons':[]},{'comparisons':{'heldout':[],'generation':{}}}):
            with self.subTest(value=value):
                self.report.write_text(json.dumps(value),encoding='utf-8')
                with self.assertRaises(ValueError):self.promote()
                self.assertIsNone(registry._read(self.root)['default'])

    def test_malformed_registry_does_not_break_checkpoint_listing(self):
        target=registry.registry_path(self.root);target.parent.mkdir()
        target.write_text('[]',encoding='utf-8')
        choices=[dict(path=str(self.candidate),label='weights')]
        self.assertEqual(registry.decorate_checkpoints(self.root,choices),choices)
        target.write_text(json.dumps({'schema':registry.SCHEMA,'models':{'bad':None}}),encoding='utf-8')
        self.assertEqual(registry.named_models(self.root),[])

    def test_promote_requires_two_passes_and_byte_binding(self):
        self.register()
        for section in ('heldout','generation'):
            report=self.write_report()
            report['comparisons'][section]['passed']=False
            self.report.write_text(json.dumps(report),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'同时通过'):
                self.promote()
            self.assertIsNone(registry._read(self.root)['default'])
        report=self.write_report()
        report['comparisons']['heldout']['candidate_sha256']='wrong'
        self.report.write_text(json.dumps(report),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'未绑定'):
            self.promote()

    def test_promotion_and_first_rollback_preserve_planner(self):
        self.register(); self.write_report(); self.promote()
        item=registry.named_models(self.root)[0]
        self.assertTrue(item['is_default'])
        self.assertEqual(item['model_family'],'Anon')
        self.assertEqual(registry._read(self.root)['models'][item['id']]['checkpoint'],'candidate.pt')
        self.assertIsNone(registry.rollback(self.root))
        self.assertFalse(registry.named_models(self.root)[0]['is_default'])
        self.assertEqual(self.baseline.read_bytes(),b'legacy planner')

    def test_report_and_model_mutation_remove_default(self):
        self.register(); self.write_report(); self.promote()
        self.assertTrue(registry.named_models(self.root)[0]['is_default'])
        self.report.write_text('{}',encoding='utf-8')
        self.assertEqual(registry.named_models(self.root),[])
        self.write_report(); self.promote()
        self.candidate.write_bytes(b'changed')
        self.assertEqual(registry.named_models(self.root),[])

    def test_same_model_cannot_be_its_own_baseline(self):
        self.register(); report=self.write_report()
        report['baseline_checkpoint']=str(self.candidate)
        report['baseline_sha256']=registry.sha256(self.candidate)
        self.report.write_text(json.dumps(report),encoding='utf-8')
        with self.assertRaises(ValueError):self.promote()
        self.assertIsNone(registry._read(self.root)['default'])

    def test_multiple_revisions_do_not_replace_existing_weights(self):
        self.register()
        newer=self.root/'newer.pt';newer.write_bytes(b'Anon newer')
        with self.assertRaisesRegex(ValueError,'另一份权重'):
            self.register(path=newer)
        self.register(revision='second',path=newer)
        self.assertEqual(len(registry.named_models(self.root)),2)

    def test_default_sorting_and_label_decoration_are_idempotent(self):
        self.register(); self.write_report(); self.promote()
        choices=[dict(path=str(self.baseline),label='other'),dict(path=str(self.candidate),label='weights')]
        first=registry.decorate_checkpoints(self.root,choices)
        self.assertEqual(first[0]['model_name'],'Anon')
        self.assertIn('默认基准',first[0]['label'])
        self.assertEqual(first,registry.decorate_checkpoints(self.root,first))

    def test_failed_atomic_replace_keeps_previous_default(self):
        self.register(); self.write_report()
        before=registry.registry_path(self.root).read_bytes()
        with patch('model_registry.os.replace',side_effect=PermissionError('busy')):
            with self.assertRaises(PermissionError):self.promote()
        self.assertEqual(registry.registry_path(self.root).read_bytes(),before)
        self.assertFalse(list(registry.registry_path(self.root).parent.glob('*.tmp')))

    def test_legacy_unnamed_order_is_unchanged(self):
        choices=[dict(path=str(self.candidate),label='one'),dict(path=str(self.baseline),label='two')]
        self.assertEqual(registry.decorate_checkpoints(self.root,choices),choices)


if __name__=='__main__':unittest.main()
