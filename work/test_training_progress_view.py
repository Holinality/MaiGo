"""The desktop and web training panels share the same phase and timing model."""
import unittest

from mct_v4_view import view


def render(**progress):
    result = view(dict({'state': 'running', 'operation': 'transformer-both'}, **progress), {})
    return result, {item['label']: item['value'] for item in result['metrics']}


class TrainingProgressViewTests(unittest.TestCase):
    def test_song_stages_share_one_preparation_clock(self):
        for stage, title in [('cache', '解析谱面与音频'), ('mert', '提取 MERT 特征'), ('structure', '识别音乐段落')]:
            with self.subTest(stage=stage):
                result, cards = render(stage=stage, batch=400, batches=2800, elapsed_seconds=2400,
                                       message='stale MERT message', samples=12000, failures=35, excluded=12)
                self.assertEqual(result['stage'], title)
                self.assertNotIn('stale', result['message'])
                self.assertIn('400 / 2,800', result['message'])
                self.assertAlmostEqual(result['progress_fraction'], 1/7)
                self.assertEqual(result['total'], 0)
                self.assertIn('切片', result['progress_label'])
                self.assertEqual(cards['已生成片段'], '12,000')
                self.assertEqual(cards['切片预计剩余'], '4 小时 0 分')
                self.assertNotIn('训练速度', cards)

    def test_startup_pauses_and_terminal_states_hide_estimates(self):
        for state, done in [('running', 0), ('running', 1), ('paused', 20), ('failed', 20),
                            ('stopped', 20), ('interrupted', 20)]:
            with self.subTest(state=state, done=done):
                _, cards = render(stage='structure', state=state, batch=done, batches=100, elapsed_seconds=120)
                self.assertEqual(cards['切片预计剩余'], '—')
        result, _ = render(stage='mert', batch=9999, batches=10000, elapsed_seconds=10)
        self.assertNotIn('100%', result['progress_label'])

    def test_annotation_does_not_inherit_verification_progress(self):
        values = dict(batch=1000, batches=1000, elapsed_seconds=8000, cache_audit={'windows': 1000, 'songs': 20})
        verify, cards = render(stage='cache_verify', **values)
        self.assertEqual(verify['progress_fraction'], 1.)
        self.assertNotIn('切片预计剩余', cards)
        load, cards = render(stage='load_features', message='正在标注手顺', **values)
        self.assertNotIn('%', load['progress_label'])
        self.assertEqual(load['progress_fraction'], 0.)
        self.assertEqual(load['message'], '正在标注手顺')
        self.assertEqual(cards['已核验片段'], '1,000')

    def test_resume_uses_worker_estimate_and_validation_never_inherits_it(self):
        progress = dict(epoch=12, epochs=16, training_batches=8000, validation_batches=2000,
                        tokens_per_second=1234, elapsed_seconds=5, eta_seconds=1200)
        train, cards = render(stage='train', batch=4000, batches=8000, **progress)
        self.assertEqual(cards['本轮训练剩余'], '20 分钟')
        self.assertEqual(cards['训练速度'], '1,234 tok/s')
        self.assertAlmostEqual(train['progress_fraction'], 11.4/16)
        self.assertIn('不含验证', train['progress_note'])
        validation, cards = render(stage='validation', batch=1000, batches=2000, **progress)
        self.assertAlmostEqual(validation['progress_fraction'], 11.9/16)
        self.assertEqual(cards['本轮验证剩余'], '—')
        self.assertEqual(cards['训练速度'], '—')
        _, cards = render(stage='validation', batch=1000, batches=2000, validation_eta_seconds=35, **progress)
        self.assertEqual(cards['本轮验证剩余'], '35 秒')
        _, cards = render(stage='validation', batch=1000, batches=2000, validation_eta_seconds=35,
                          state='paused', **progress)
        self.assertEqual(cards['本轮验证剩余'], '—')

    def test_completion_by_early_stopping_keeps_the_reason(self):
        result, _ = render(stage='early_stopping', state='complete', epoch=7, epochs=16,
                           message='保留第 3 轮最佳检查点')
        self.assertEqual(result['progress_fraction'], 1.)
        self.assertIn('提前', result['progress_label'])
        self.assertIn('第 3 轮', result['message'])


if __name__ == '__main__':
    unittest.main()
