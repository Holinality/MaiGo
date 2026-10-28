import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from v3_worker import atomic, Reporter


class ProgressIOTests(unittest.TestCase):
    def test_transient_lock_retries_and_cleans_temp(self):
        with tempfile.TemporaryDirectory() as directory:
            target=Path(directory)/'progress.json'
            atomic(target,{'old':True})
            replace=os.replace
            calls=[]
            def flaky(src,dst):
                calls.append(src)
                if len(calls)<3:
                    self.assertEqual(json.loads(target.read_text()),{'old':True})
                    raise PermissionError('simulated Windows lock')
                replace(src,dst)
            with patch('v3_worker.os.replace',side_effect=flaky),patch('v3_worker.time.sleep'):
                atomic(target,{'new':True})
            self.assertEqual(json.loads(target.read_text()),{'new':True})
            self.assertEqual(len(calls),3)
            self.assertEqual(list(Path(directory).glob('*.tmp')),[])

    def test_locked_progress_does_not_abort_and_recovers(self):
        with tempfile.TemporaryDirectory() as directory:
            report=Reporter(Path(directory))
            with patch('v3_worker.atomic',side_effect=PermissionError('locked')):
                report.update(state='running',batch=109)
            report.update(state='running',batch=110)
            self.assertEqual(json.loads((Path(directory)/'progress.json').read_text())['batch'],110)

    def test_terminal_marker_survives_progress_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            report=Reporter(Path(directory))
            def locked_progress(path,data):
                if path.name=='progress.json':raise PermissionError('locked')
                atomic(path,data)
            with patch('v3_worker.atomic',side_effect=locked_progress):
                report.update(state='completed')
            self.assertEqual(json.loads((Path(directory)/'result.json').read_text())['state'],'completed')

    def test_controls_fail_closed_after_retry_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch('v3_worker.os.replace',side_effect=PermissionError('locked')),patch('v3_worker.time.sleep'):
                with self.assertRaises(PermissionError):atomic(Path(directory)/'control.json',{'action':'stop'})
            self.assertEqual(list(Path(directory).glob('*.tmp')),[])

    @unittest.skipUnless(os.name=='nt','Windows sharing semantics')
    def test_real_windows_open_handle(self):
        import ctypes
        from ctypes import wintypes
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.CreateFileW.argtypes=[wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,ctypes.c_void_p,wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE]
        kernel.CreateFileW.restype=wintypes.HANDLE
        kernel.CloseHandle.argtypes=[wintypes.HANDLE]
        with tempfile.TemporaryDirectory() as directory:
            target=Path(directory)/'progress.json';atomic(target,{'old':True})
            handle=kernel.CreateFileW(str(target),0x80000000,1|2,None,3,0,None)
            self.assertNotEqual(handle,ctypes.c_void_p(-1).value)
            try:
                with patch('v3_worker.time.sleep'):
                    with self.assertRaises(PermissionError):atomic(target,{'new':True})
                report=Reporter(Path(directory))
                with patch('v3_worker.time.sleep'):report.update(state='running',batch=109)
                self.assertEqual(json.loads(target.read_text()),{'old':True})
            finally:kernel.CloseHandle(handle)
            report.update(state='running',batch=110)
            self.assertEqual(json.loads(target.read_text())['batch'],110)

if __name__=='__main__':unittest.main()
