@echo off
chcp 65001 >nul
cd /d "%~dp0.."
set "PY=%~dp0..\.venv-clean\Scripts\python.exe"
if not exist "%PY%" set "PY=%~dp0..\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" main.py --list-mics
echo.
"%PY%" scripts\hint.py mics_hint
pause
