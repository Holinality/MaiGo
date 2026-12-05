@echo off
setlocal DisableDelayedExpansion
chcp 65001 >nul
if not exist "%~dp0.venv\Scripts\python.exe" (
    echo 请先运行一键配置环境.cmd
    pause
    exit /b 1
)
"%~dp0.venv\Scripts\python.exe" -X utf8 "%~dp0tools\launch.py" %*
set "maigo_exit=%errorlevel%"
if not "%maigo_exit%"=="0" pause
exit /b %maigo_exit%
