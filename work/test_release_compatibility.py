import json
from pathlib import Path
import unittest
from hardware_policy import gpu_policy,supports_arch

class ReleaseCompatibilityTests(unittest.TestCase):
    def test_gpu_build_matrix(self):
        for cap,wheel in [((5,2),'cu126'),((6,1),'cu126'),((7,0),'cu126'),((7,5),'cu128'),((8,6),'cu128'),((8,9),'cu128'),((12,0),'cu128')]:
            with self.subTest(cap=cap):self.assertEqual(gpu_policy(*cap)['cuda_wheel'],wheel)

    def test_maxwell_and_pascal_do_not_use_modern_training_features(self):
        for cap in ((5,2),(6,0),(6,1)):
            p=gpu_policy(*cap)
            self.assertFalse(p['amp_allowed']);self.assertFalse(p['fused_optimizer']);self.assertFalse(p['tf32'])

    def test_arch_major_minor_compatibility_not_exact_string(self):
        self.assertTrue(supports_arch((5,2),['sm_50','sm_60']))
        self.assertTrue(supports_arch((8,9),['sm_80','sm_86']))
        self.assertFalse(supports_arch((5,2),['sm_60','sm_75']))
        self.assertFalse(supports_arch((12,0),['sm_90']))

    def test_reject_unsupported_old_devices(self):
        with self.assertRaises(ValueError):gpu_policy(3,5)

    def test_only_baseline_checkpoint_is_distributed(self):
        root=Path(__file__).resolve().parents[1]
        self.assertEqual([p.name for p in (root/'models').rglob('*.pt')],['planner.pt'])
        info=json.loads((root/'models/baseline/planner.json').read_text(encoding='utf-8'))
        self.assertEqual(info['parameters'],142705);self.assertFalse(info['transformer_included'])

    def test_default_native_model_menu_is_baseline(self):
        text=Path(__file__).with_name('qml').joinpath('MctDashboard.qml').read_text(encoding='utf-8')
        self.assertIn('model:["V4 配置规划器 · 基线"]',text)

    def test_web_model_menu_has_no_unshipped_models(self):
        import re
        text=Path(__file__).with_name('training_dashboard.html').read_text(encoding='utf-8')
        select=re.search(r'<select id="genEngine".*?</select>',text,re.S)[0]
        self.assertIn('value="v4" selected',select);self.assertNotIn('v4-transformer',select);self.assertNotIn('value="v3"',select)

if __name__=='__main__':unittest.main()
