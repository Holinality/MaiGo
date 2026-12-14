import json
from pathlib import Path
import subprocess
import sys
import threading
from tempfile import TemporaryDirectory
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from unittest.mock import Mock, patch

import native_file_dialog as picker
import training_dashboard as dashboard


class PickerTests(unittest.TestCase):
    def tearDown(self):
        self.assertFalse(picker._PICKER_LOCK.locked())

    def test_missing_tk_uses_qt_native_filters_and_preserves_cancel(self):
        qt = Mock()
        qt.QApplication.instance.return_value = None
        dialog = qt.QFileDialog
        with patch.dict(sys.modules, {'tkinter': None, 'PySide6.QtWidgets': qt}):
            for kind, expected in (('audio', '*.opus'), ('chart', 'maidata.txt'),
                                   ('sections', '*.lab'), ('miacode', 'MiaCode.exe')):
                with self.subTest(kind=kind):
                    dialog.getOpenFileName.return_value = ('D:/谱面/测试', '')
                    self.assertEqual(picker.choose(kind), 'D:/谱面/测试')
                    self.assertIn(expected, dialog.getOpenFileName.call_args.args[3])
            dialog.getExistingDirectory.return_value = ''
            self.assertEqual(picker.choose('output'), '')
            dialog.getExistingDirectory.assert_called_once_with(None, '选择生成结果目录')
            self.assertEqual(qt.QApplication.call_count, 5)

    def test_tk_picker_keeps_its_filters_and_closes_parent_on_cancel(self):
        tk = Mock()
        tk.filedialog.askopenfilename.return_value = ''
        with patch.dict(sys.modules, {'tkinter': tk}):
            self.assertEqual(picker.choose('sections'), '')
        self.assertEqual(tk.filedialog.askopenfilename.call_args.kwargs['filetypes'],
                         (('段落标注', '*.json *.csv *.lab'), ('所有文件', '*.*')))
        tk.Tk.return_value.destroy.assert_called_once()

    def test_unicode_paths_and_cancel_are_returned_by_child_protocol(self):
        for value in ('F:/制谱/狐雨/track.mp3',''):
            child=Mock(returncode=0)
            child.communicate.return_value=(json.dumps({'path':value},ensure_ascii=False),'')
            with patch.object(picker.subprocess,'Popen',return_value=child) as spawn:
                self.assertEqual(picker.pick_path('audio'),value)
            args=spawn.call_args.args[0]
            self.assertEqual(args[-2:],['--kind','audio'])
            self.assertFalse(spawn.call_args.kwargs.get('shell',False))

    def test_request_thread_never_creates_tk_window(self):
        errors=[]
        def request():
            try:picker.choose('audio')
            except RuntimeError as exc:errors.append(str(exc))
        thread=threading.Thread(target=request);thread.start();thread.join(timeout=2)
        self.assertEqual(len(errors),1)
        self.assertIn('主线程',errors[0])

    def test_invalid_picker_does_not_spawn_and_timeout_releases_dialog_lock(self):
        with patch.object(picker.subprocess,'Popen') as spawn:
            with self.assertRaisesRegex(ValueError,'未知'):picker.pick_path('delete-files')
            spawn.assert_not_called()
        child=Mock()
        child.communicate.side_effect=subprocess.TimeoutExpired('picker',1)
        with patch.object(picker.subprocess,'Popen',return_value=child),patch.object(picker,'_close_process_tree') as close:
            with self.assertRaisesRegex(RuntimeError,'超时'):picker.pick_path('chart',timeout=1)
            close.assert_called_once_with(child)

    def test_second_dialog_is_rejected_without_holding_training_control_lock(self):
        picker._PICKER_LOCK.acquire()
        try:
            with patch.object(picker.subprocess,'Popen') as spawn:
                with self.assertRaisesRegex(ValueError,'已有'):picker.pick_path('audio')
                spawn.assert_not_called()
        finally:picker._PICKER_LOCK.release()


class DashboardTests(unittest.TestCase):
    def test_open_picker_does_not_block_training_pause_request(self):
        entered=threading.Event();release=threading.Event()
        def blocking_picker(kind):
            entered.set();release.wait(3);return ''
        server=ThreadingHTTPServer(('127.0.0.1',0),dashboard.Handler)
        service=threading.Thread(target=server.serve_forever,daemon=True);service.start()
        url='http://127.0.0.1:'+str(server.server_address[1])
        def post(path,data):
            request=urllib.request.Request(url+path,json.dumps(data).encode(),headers={
                'Content-Type':'application/json','X-Dashboard-Token':dashboard.CONTROL_TOKEN})
            with urllib.request.urlopen(request,timeout=2) as response:return json.load(response)
        errors=[]
        def open_picker():
            try:post('/api/pick',{'kind':'audio'})
            except Exception as exc:errors.append(exc)
        try:
            with (patch.object(dashboard,'pick_path',side_effect=blocking_picker),
                  patch.object(dashboard,'pause_training',return_value={'ok':True}) as pause):
                thread=threading.Thread(target=open_picker);thread.start()
                self.assertTrue(entered.wait(1))
                try:
                    self.assertTrue(post('/api/control/pause',{})['ok'])
                    self.assertFalse(release.is_set())
                    pause.assert_called_once()
                finally:
                    release.set();thread.join(timeout=3)
            self.assertFalse(errors)
        finally:
            release.set();server.shutdown();server.server_close();service.join(timeout=2)

    def test_baseline_uses_actual_bound_planner_path(self):
        self.assertEqual(dashboard.composition_checkpoint({'planner':{'checkpoint':'F:/planner.pt'}}),'F:/planner.pt')
        self.assertEqual(dashboard.composition_checkpoint({'planner':'F:/legacy-planner.pt'}),'F:/legacy-planner.pt')
        self.assertEqual(dashboard.composition_checkpoint({'planner':{'checkpoint':'planner.pt'},
            'transformer':{'checkpoint':'Anon.pt'}}),'Anon.pt')
        self.assertEqual(dashboard.composition_checkpoint({'transformer':None}), 'V5 配置规划器')

    def test_missing_legacy_assets_fail_before_running_preflight_or_launch(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            with (patch.object(dashboard,'ROOT',root),patch.object(dashboard,'OUTPUT',root/'output'),
                  patch.object(dashboard.mct_v4_dashboard,'status',return_value={'active':False}),
                  patch.object(dashboard.v3_dashboard,'status',return_value={'active':False}),
                  patch.object(dashboard,'generation_process',return_value=None),
                  patch.object(dashboard,'process_state',return_value=('stopped',None)),
                  patch.object(dashboard,'run_preflight') as preflight,
                  patch.object(dashboard.subprocess,'Popen') as spawn):
                with self.assertRaisesRegex(ValueError,'旧版 V2'):dashboard.start_training()
                preflight.assert_not_called();spawn.assert_not_called()

    def test_missing_legacy_preflight_has_clear_error(self):
        with TemporaryDirectory() as tmp,patch.object(dashboard,'ROOT',Path(tmp)):
            with self.assertRaisesRegex(ValueError,'旧版 V2'):dashboard.run_preflight()


if __name__=='__main__':unittest.main()
