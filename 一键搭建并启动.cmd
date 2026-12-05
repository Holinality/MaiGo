@echo off
setlocal DisableDelayedExpansion
chcp 65001 >nul
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\setup_environment.ps1" -InstallPython -Launch %*
set "maigo_exit=%errorlevel%"
if not "%maigo_exit%"=="0" pause
exit /b %maigo_exit%
