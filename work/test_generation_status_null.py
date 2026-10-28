"""Regression: planner exports carry transformer=null."""
import unittest
from unittest.mock import patch
import training_dashboard as dashboard


class GenerationStatusNullTest(unittest.TestCase):
    def test_planner_null_transformer(self):
        def read(path, default):
            if path == dashboard.GEN_PROCESS_PATH:
                return {'engine': 'v4', 'output': 'C:/test/maidata.txt'}
            if path.name == 'composition.json':
                return {'transformer': None, 'passed': False}
            return default
        with patch.object(dashboard, 'read_json', side_effect=read), \
             patch.object(dashboard, 'generation_process', return_value=None), \
             patch.object(dashboard, 'read_tail', return_value=''):
            result = dashboard.generation_info()
        self.assertFalse(result['active'])
        self.assertEqual(result['state'], 'rejected')
        self.assertEqual(result['result']['checkpoint'], 'MCT 0.4.0 配置规划器')
