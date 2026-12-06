@echo off
setlocal
cd /d "%~dp0.."
set "NO_PROXY=127.0.0.1,localhost,::1,0.0.0.0"
set "no_proxy=%NO_PROXY%"
set "HF_HUB_OFFLINE=1"
set "PYTHONIOENCODING=utf-8"
set "PY=%~dp0..\.venv-clean\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
rem ===== backend (Haru model) + desktop pet =====
rem both run in this window; Ctrl+C to stop the pet, close the window to stop all
start "Haru backend" cmd /k ""%PY%" main.py %*"
timeout /t 3 >nul
"%PY%" desktop\pet_window.py
