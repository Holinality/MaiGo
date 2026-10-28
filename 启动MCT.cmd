@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
 echo 请先运行一键配置环境.cmd
 pause
 exit /b 1
)
".venv\Scripts\python.exe" -X utf8 "tools\launch.py"
if errorlevel 1 pause
