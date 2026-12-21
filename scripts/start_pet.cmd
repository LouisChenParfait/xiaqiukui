@echo off
rem ===== Desktop pet window (3D) =====
rem ASCII-only on purpose (see start_backend.cmd).
chcp 65001 >nul
cd /d "%~dp0.."
set "NO_PROXY=127.0.0.1,localhost,::1,0.0.0.0"
set "no_proxy=%NO_PROXY%"
set "PYTHONIOENCODING=utf-8"
set "PY=%~dp0..\.venv-clean\Scripts\python.exe"
if not exist "%PY%" set "PY=%~dp0..\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
if not exist "logs" mkdir "logs"
if exist "logs\pet_window.log" move /y "logs\pet_window.log" "logs\pet_window.prev.log" >nul
"%PY%" desktop\pet_window.py --log-file "logs\pet_window.log" %*
