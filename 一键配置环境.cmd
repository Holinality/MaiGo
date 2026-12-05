@echo off
setlocal DisableDelayedExpansion
chcp 65001 >nul
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\setup_environment.ps1" -InstallPython %*
set "maigo_exit=%errorlevel%"
pause
exit /b %maigo_exit%
