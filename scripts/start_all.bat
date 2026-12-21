@echo off
rem ===== Haru desktop pet: one-click start =====
rem ASCII-only on purpose: cmd mis-parses non-ASCII text in a UTF-8 batch file
rem and then runs half-sentences as commands ("... is not recognized").
rem All Chinese messages are printed by Python instead.
chcp 65001 >nul
setlocal
cd /d "%~dp0.."
set "NO_PROXY=127.0.0.1,localhost,::1,0.0.0.0"
set "no_proxy=%NO_PROXY%"
set "HF_HUB_OFFLINE=1"
set "PYTHONIOENCODING=utf-8"
set "PY=%~dp0..\.venv-clean\Scripts\python.exe"
if not exist "%PY%" set "PY=%~dp0..\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
if not exist "logs" mkdir "logs"

"%PY%" scripts\run_backend.py --banner
echo.

rem ===== reuse an already running backend on 8999 =====
"%PY%" -c "import socket,sys;s=socket.socket();s.settimeout(2);r=s.connect_ex(('127.0.0.1',8999));s.close();sys.exit(0 if r==0 else 1)" >nul 2>&1
if errorlevel 1 goto :launch_backend
echo [start_all] Backend already running on 8999, reusing it.
goto :wait_ready

:launch_backend
echo [start_all] Starting the backend window...
start "Haru backend" cmd /k "%~dp0start_backend.cmd %*"

:wait_ready
echo [start_all] Waiting for the backend to be ready (model load + warmup, up to 5 min)...
"%PY%" scripts\wait_backend.py 8999 300 --log-file "logs\backend.log" --dead-marker "[backend] process exited"
if errorlevel 1 echo [start_all] Backend not ready in time; the pet still runs, lines apply later.

echo.
echo [start_all] Starting the pet window...
if exist "logs\pet_window.log" move /y "logs\pet_window.log" "logs\pet_window.prev.log" >nul
"%PY%" desktop\pet_window.py --log-file "logs\pet_window.log"
echo.
echo [start_all] The pet window exited. To release the model memory fully:
echo           tray icon right-click -> quit and release backend memory,
echo           or just close the backend window.
pause
