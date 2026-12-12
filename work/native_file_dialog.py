"""Run a Web file picker on a disposable process's main Tk thread."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import threading

KINDS=('audio','chart','sections','output','miacode')
_PICKER_LOCK=threading.Lock()


def _close_process_tree(child):
    import psutil
    try:
        process=psutil.Process(child.pid)
        family=process.children(recursive=True)+[process]
        for item in family:
            try:item.terminate()
            except psutil.Error:pass
        _,alive=psutil.wait_procs(family,timeout=2)
        for item in alive:
            try:item.kill()
            except psutil.Error:pass
    except psutil.NoSuchProcess:
        pass
    child.wait(timeout=5)


def pick_path(kind, *, timeout=300):
    if kind not in KINDS:raise ValueError('未知的选择器类型')
    if not _PICKER_LOCK.acquire(blocking=False):
        raise ValueError('已有文件选择窗口打开，请先完成或关闭该窗口')
    try:
        from runtime_python import python_executable
        child=subprocess.Popen([str(python_executable()),'-X','utf8',str(Path(__file__).resolve()),
                                '--kind',kind],stdin=subprocess.DEVNULL,
                               stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                               text=True,encoding='utf-8',
                               creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        try:stdout,stderr=child.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            _close_process_tree(child)
            raise RuntimeError('文件选择窗口等待超时，请重新打开') from exc
        if child.returncode:
            raise RuntimeError('文件选择窗口未能打开：'+stderr[-1000:].strip())
        try:result=json.loads(stdout)
        except ValueError as exc:raise RuntimeError('文件选择器返回了无效结果') from exc
        if not isinstance(result,dict) or not isinstance(result.get('path'),str):
            raise RuntimeError('文件选择器返回了无效路径')
        return result['path']
    finally:
        _PICKER_LOCK.release()


def choose(kind):
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError('文件选择窗口必须在独立进程的主线程运行')
    if kind not in KINDS:raise ValueError('未知的选择器类型')
    import tkinter as tk
    from tkinter import filedialog
    root=tk.Tk();root.withdraw();root.attributes('-topmost',True)
    try:
        if kind=='audio':
            return filedialog.askopenfilename(title='选择音频',parent=root,filetypes=[
                ('音频文件','*.mp3 *.wav *.flac *.ogg *.m4a *.aac *.opus *.wma'),('所有文件','*.*')])
        if kind=='chart':
            return filedialog.askopenfilename(title='选择谱面',parent=root,filetypes=[
                ('maimai 谱面','maidata.txt *.simai *.txt'),('所有文件','*.*')])
        if kind=='sections':
            return filedialog.askopenfilename(title='选择段落标注',parent=root,filetypes=[
                ('段落标注','*.json *.csv *.lab'),('所有文件','*.*')])
        if kind=='output':return filedialog.askdirectory(title='选择生成结果目录',parent=root)
        return filedialog.askopenfilename(title='选择 MiaCode.exe',parent=root,filetypes=[
            ('MiaCode','MiaCode.exe'),('可执行文件','*.exe'),('所有文件','*.*')])
    finally:
        root.destroy()


def main():
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=KINDS,required=True)
    a=p.parse_args();print(json.dumps({'path':choose(a.kind) or ''},ensure_ascii=False))


if __name__=='__main__':main()
