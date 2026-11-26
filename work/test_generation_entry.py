"""Exercise generation requests through the local HTTP entry and launcher."""
import json
import importlib.util
import os
import sys
from contextlib import ExitStack
from http.server import ThreadingHTTPServer
from pathlib import Path
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import training_dashboard as dashboard


class GenerationEntryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.audio = root / 'song.wav'
        self.audio.write_bytes(b'test audio')
        self.planner = root / 'planner.pt'
        self.planner.write_bytes(b'planner')
        self.transformer = root / 'transformer.pt'
        self.transformer.write_bytes(b'transformer')
        self.commands = []
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(dashboard, 'ROOT', root))
        self.stack.enter_context(patch.object(dashboard, 'OUTPUT', root / 'output'))
        self.stack.enter_context(patch.object(dashboard, 'GEN_PROCESS_PATH', root / 'generation.json'))
        self.stack.enter_context(patch.object(dashboard, 'generation_process', return_value=None))
        self.stack.enter_context(patch.object(dashboard, 'process_state', return_value=('stopped', None)))
        transformer_item = {'path': str(self.transformer), 'schema': dashboard.mct_v4_dashboard.TRANSFORMER_SCHEMA}
        self.stack.enter_context(patch.object(dashboard.mct_v4_dashboard, 'status', return_value={
            'active': False, 'checkpoint': str(self.planner),
            'generation_checkpoints': [transformer_item],
            'generation_engines': [
                {'kind': 'v5', 'label': 'V5 配置规划器 · 基线'},
                {'kind': 'v5-transformer', 'label': 'V5 Transformer · 已训练权重'},
            ]}))
        self.stack.enter_context(patch.object(dashboard.mct_v4_dashboard, 'transformer_checkpoints', return_value=[
            {'path': str(self.transformer)}]))
        self.stack.enter_context(patch.object(dashboard.v3_dashboard, 'status', return_value={
            'active': False, 'checkpoint': str(self.planner)}))
        self.stack.enter_context(patch.object(dashboard.psutil, 'Process', return_value=SimpleNamespace(create_time=lambda: 1)))
        def launch(command, **kwargs):
            self.commands.append(command)
            return SimpleNamespace(pid=1234)
        self.stack.enter_context(patch.object(dashboard.subprocess, 'Popen', side_effect=launch))
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), dashboard.Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def submit(self, *, omit_mode=False, **options):
        data = {'engine': 'v5', 'audio': str(self.audio), 'mode': 'audio',
                'difficulty': 5, 'level': 12, 'checkpoint': 'latest'}
        data.update(options)
        if omit_mode:data.pop('mode')
        request = Request(f'http://127.0.0.1:{self.server.server_port}/api/generate/start',
            data=json.dumps(data).encode('utf-8'),
            headers={'Content-Type': 'application/json', 'X-Dashboard-Token': dashboard.CONTROL_TOKEN},
            method='POST')
        try:
            with urlopen(request, timeout=5) as response:
                return response.status, json.load(response)
        except HTTPError as error:
            return error.code, json.load(error)

    def test_v4_modes_and_optional_seed_reach_generator_command(self):
        for options, mode, seed in [
            ({}, 'accent-first', None),
            ({'planning_mode': 'joint', 'seed': ''}, 'joint', None),
            ({'planning_mode': 'when-what-where', 'seed': '0'}, 'when-what-where', '0'),
            ({'planning_mode': 'song-workload', 'seed': '101'}, 'song-workload', '101'),
            ({'planning_mode': 'locked-when', 'seed': '101'}, 'locked-when', '101'),
            ({'engine': 'v5-transformer', 'chart_type': 'dx', 'checkpoint': str(self.transformer),
              'planning_mode': 'when-what-where', 'seed': '4294967295'}, 'when-what-where', '4294967295'),
        ]:
            with self.subTest(options=options):
                status, response = self.submit(**options)
                self.assertEqual(status, 200, response)
                command = self.commands[-1]
                self.assertIn('generation_worker.py', ' '.join(command))
                self.assertIn('generate_mct_v4.py', ' '.join(command))
                self.assertEqual(command[command.index('--planning-mode') + 1], mode)
                if seed is None:
                    self.assertNotIn('--seed', command)
                else:
                    self.assertEqual(command[command.index('--seed') + 1], seed)
                if options.get('engine') == 'v5-transformer':
                    self.assertEqual(command[command.index('--transformer-checkpoint') + 1], str(self.transformer))

    def test_v4_defaults_to_fit_and_accent_first(self):
        status,response=self.submit(omit_mode=True)
        self.assertEqual(status,400,response)
        self.assertIn('Fit',response['error'])
        self.assertEqual(self.commands,[])
        status,response=self.submit(omit_mode=True,source=str(self.audio))
        self.assertEqual(status,200,response)
        command=self.commands[-1]
        self.assertEqual(command[command.index('--mode')+1],'fit')
        self.assertEqual(command[command.index('--planning-mode')+1],'accent-first')

    def test_game_version_reaches_the_v4_worker(self):
        for value,kind,expected in [('PRiSM PLUS','dx','24'),(0,'standard','0')]:
            with self.subTest(value=value):
                status,response=self.submit(game_version=value,chart_type=kind)
                self.assertEqual(status,200,response)
                command=self.commands[-1]
                self.assertEqual(command[command.index('--game-version')+1],expected)
        status,response=self.submit(game_version='FiNALE',chart_type='dx')
        self.assertEqual(status,400,response)
        status,response=self.submit(engine='v3',game_version='FiNALE')
        self.assertEqual(status,400,response)
        self.assertEqual(len(self.commands),2)

    def test_invalid_request_does_not_launch_or_pause(self):
        for options in [
            {'planning_mode': 'unknown'}, {'engine': 'v3', 'planning_mode': 'when-what-where'},
            {'planning_mode': 'song-workload', 'mode': 'fit'},
            {'planning_mode': 'locked-when', 'mode': 'fit'},
            {'seed': '-1'}, {'seed': '4294967296'}, {'seed': '1.5'}, {'seed': True},
        ]:
            with self.subTest(options=options), patch.object(dashboard.mct_v4_dashboard, 'action') as action:
                status, response = self.submit(**options)
                self.assertEqual(status, 400, response)
                self.assertFalse(response['ok'])
                self.assertEqual(self.commands, [])
                action.assert_not_called()

    def test_removed_legacy_engine_is_rejected_without_launching(self):
        status, response = self.submit(engine='v3', planning_mode='joint', seed='42')
        self.assertEqual(status, 400, response)
        self.assertIn('已移除', response['error'])
        self.assertEqual(self.commands, [])

    def test_missing_transformer_engine_is_not_reported_or_launchable(self):
        state = {
            'active': False, 'checkpoint': str(self.planner),
            'generation_checkpoints': [],
            'generation_engines': [{'kind': 'v5', 'label': 'V5 配置规划器 · 基线'}],
        }
        with patch.object(dashboard.mct_v4_dashboard, 'status', return_value=state):
            status, response = self.submit(
                engine='v5-transformer', checkpoint=str(self.transformer), chart_type='dx')
        self.assertEqual(status, 400, response)
        self.assertIn('没有当前版本可用的 Transformer', response['error'])
        self.assertEqual(self.commands, [])

    def test_invalid_sections_do_not_leave_an_output_directory(self):
        root = self.audio.parent
        output = root / 'candidate-output'
        status, response = self.submit(output=str(output), sections=str(root / 'missing.csv'))
        self.assertEqual(status, 400, response)
        self.assertFalse(output.exists())

    def test_scored_export_is_visible_in_generation_status(self):
        root = self.audio.parent
        chart = root / 'maidata.txt'
        chart.write_text('&inote_5=(120){4}1,E\n', encoding='utf-8')
        (root / 'composition.json').write_text(json.dumps({
            'audio': str(self.audio), 'passed': True,
            'section_expression': {'active': True, 'sections': [
                {'label': 'verse'}, {'label': 'chorus'}]},
            'chart_score': {'score': 85.25, 'configuration': {'references': {
                'fit_source': {'geometry': {'overlap_score': 12.5}}}}},
        }), encoding='utf-8')
        dashboard.GEN_PROCESS_PATH.write_text(json.dumps({
            'output': str(chart), 'engine': 'v5', 'log': str(root / 'generation.log'),
        }), encoding='utf-8')
        with patch.object(dashboard, 'publication_ready', return_value=True):
            status = dashboard.generation_info()
        self.assertTrue(status['output_ready'])
        self.assertEqual(status['result']['chart_score'], 85.25)
        self.assertEqual(status['result']['reference_geometry_overlap'], 12.5)
        self.assertTrue(status['result']['section_expression_active'])
        self.assertEqual(status['result']['section_count'], 2)


@unittest.skipUnless(importlib.util.find_spec('PySide6'), 'PySide6 is required for the QML entry test')
class GenerationQtEntryTests(unittest.TestCase):
    def test_qml_click_reaches_generation_backend_with_v4_values(self):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        os.environ.setdefault('QT_QUICK_BACKEND', 'software')
        import PySide6
        dll_dir = os.add_dll_directory(str(Path(PySide6.__file__).parent)) if sys.platform == 'win32' else None
        if dll_dir:
            self.addCleanup(dll_dir.close)
        from PySide6.QtCore import QObject, QPoint, QPointF, Qt, QUrl
        from PySide6.QtQml import QQmlApplicationEngine
        from PySide6.QtQuickControls2 import QQuickStyle
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QApplication
        import mct_desktop_qt as desktop
        from mct_game_versions import GAME_VERSIONS
        from dashboard_endpoint import identity_payload

        fixture = GenerationEntryTests(methodName='test_v4_modes_and_optional_seed_reach_generator_command')
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        state = {**identity_payload(desktop.ROOT), 'control_token': dashboard.CONTROL_TOKEN, 'game_versions': list(GAME_VERSIONS),
                 'v5': {'active': False, 'checkpoint': str(fixture.planner),
                        'generation_checkpoints': [], 'generation_engines': [
                            {'kind': 'v5', 'label': 'V5 配置规划器 · 基线'}]},
                 'v3': {'active': False}, 'generation': {}, 'training': {'state': 'stopped'}}
        with patch.object(desktop, 'API_ROOT', f'http://127.0.0.1:{fixture.server.server_port}'), \
             patch.object(dashboard, 'payload', return_value=state), \
             patch.object(dashboard, 'gpu_info', return_value={}), \
             patch.object(dashboard, 'system_info', return_value={}), \
             patch.object(desktop.DashboardBackend, 'start', lambda _self: None):
            QQuickStyle.setStyle('Basic')
            app = QApplication.instance() or QApplication([])
            backend = desktop.DashboardBackend()
            backend._status = state
            backend._token = dashboard.CONTROL_TOKEN
            backend._connected = True
            posted = []
            def post_via_dashboard(path, data=None):
                posted.append((path, dict(data or {})))
                return {'ok': True}
            backend._post = post_via_dashboard
            engine = QQmlApplicationEngine()
            warnings = []
            engine.warnings.connect(lambda items: warnings.extend(item.toString() for item in items))
            engine.rootContext().setContextProperty('backend', backend)
            engine.load(QUrl.fromLocalFile(str(desktop.QML)))
            self.assertTrue(engine.rootObjects(), 'The actual desktop QML did not load: ' + '; '.join(warnings))
            window = engine.rootObjects()[0]
            window.setProperty('page', 2)
            backend.statusChanged.emit()
            backend.connectedChanged.emit()
            QTest.qWait(600)
            audio = window.findChild(QObject, 'generationAudio')
            source = window.findChild(QObject, 'generationSource')
            mode = window.findChild(QObject, 'generationMode')
            planning = window.findChild(QObject, 'generationPlanningMode')
            seed = window.findChild(QObject, 'generationSeed')
            version = window.findChild(QObject, 'generationGameVersion')
            button = window.findChild(QObject, 'generationStart')
            self.assertTrue(all((audio, source, mode, planning, seed, version, button)))
            self.assertEqual(mode.property('currentIndex'), 1)
            self.assertEqual(planning.property('currentIndex'), 0)
            self.assertEqual(seed.property('text'), '')
            self.assertFalse(button.property('enabled'), 'Blank required inputs must not start generation')
            audio.setProperty('text', str(fixture.audio))
            source.setProperty('text', str(fixture.audio))
            seed.setProperty('text', '4294967295')
            version.setProperty('currentIndex', GAME_VERSIONS.index('PRiSM PLUS')+1)
            self.assertTrue(button.property('visible'))
            self.assertTrue(button.property('enabled'))
            QTest.qWait(100)
            pos = button.mapToScene(QPointF(button.width() / 2, button.height() / 2))
            QTest.mouseClick(window, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                             QPoint(round(pos.x()), round(pos.y())))
            for _ in range(100):
                if posted:
                    break
                QTest.qWait(50)
            self.assertTrue(posted, 'Click did not reach the generation backend')
            path, data = posted[-1]
            self.assertEqual(path, '/api/generate/start')
            self.assertEqual(data['engine'], 'v5')
            self.assertEqual(data['mode'], 'fit')
            self.assertEqual(data['planning_mode'], 'accent-first')
            self.assertEqual(data['game_version'], GAME_VERSIONS.index('PRiSM PLUS'))
            self.assertEqual(data['seed'], '4294967295')
            backend.shutdown()
            backend._pool.shutdown(wait=True)
            window.close()


if __name__ == '__main__':
    unittest.main()
