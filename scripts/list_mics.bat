@echo off
chcp 65001 >nul
cd /d "%~dp0.."
set "PY=%~dp0..\.venv-clean\Scripts\python.exe"
if not exist "%PY%" set "PY=%~dp0..\.venv\Scripts\python.exe"
"%PY%" main.py --list-mics
echo.
echo 记下你要用的编号，然后： scripts\start_chat.bat --mic-device 编号
pause
