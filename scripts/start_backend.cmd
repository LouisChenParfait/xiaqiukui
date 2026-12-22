@echo off
rem ===== Haru backend launcher (4B model + offline ASR) =====
rem ASCII-only on purpose: cmd mis-parses non-ASCII text in a UTF-8 batch file
rem and then runs half-sentences as commands ("... is not recognized").
rem All Chinese messages are printed by Python instead.
chcp 65001 >nul
cd /d "%~dp0.."
set "NO_PROXY=127.0.0.1,localhost,::1,0.0.0.0"
set "no_proxy=%NO_PROXY%"
set "HF_HUB_OFFLINE=1"
set "PYTHONIOENCODING=utf-8"
set "PY=%~dp0..\.venv-clean\Scripts\python.exe"
if not exist "%PY%" set "PY=%~dp0..\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
if not exist "logs" mkdir "logs"
rem keep the previous log aside: wait_backend.py watches for the exit marker
if exist "logs\backend.log" move /y "logs\backend.log" "logs\backend.prev.log" >nul
rem strategist = a small local LLM gives topic hints in the background,
rem so she can dig deeper instead of staying on the surface.
rem Set HARU_STRATEGIST=off (env var) to run without it.
if "%HARU_STRATEGIST%"=="off" goto :no_strategist
"%PY%" scripts\run_backend.py --backend torch --asr medium --log-file "logs\backend.log" --strategist local %*
goto :done
:no_strategist
"%PY%" scripts\run_backend.py --backend torch --asr medium --log-file "logs\backend.log" %*
:done
echo.
echo [backend] Backend process exited. Full log: logs\backend.log
pause
