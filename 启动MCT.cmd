@echo off
setlocal DisableDelayedExpansion
chcp 65001 >nul
call "%~dp0启动MaiGo.cmd" %*
exit /b %errorlevel%
