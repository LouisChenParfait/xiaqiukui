@echo off
setlocal
cd /d "%~dp0.."
set "NO_PROXY=127.0.0.1,localhost,::1,0.0.0.0"
set "no_proxy=%NO_PROXY%"
set "HF_HUB_OFFLINE=1"
set "PYTHONIOENCODING=utf-8"
set "PY=%~dp0..\.venv-clean\Scripts\python.exe"
if not exist "%PY%" set "PY=%~dp0..\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
rem ===== desktop pet shell only (no model) =====
rem sprite set: ui\assets\pixelkid  (16-bit pixel kid animations)
rem right click ON the pet: persona / voice / memory / quit
rem keyboard: Alt+drag to move, Ctrl+Alt+Q to quit
"%PY%" desktop\pet_window.py %*
