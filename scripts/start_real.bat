@echo off
rem ASCII-only on purpose: cmd mis-parses non-ASCII text in a UTF-8 batch file
rem and then runs half-sentences as commands ("... is not recognized").
rem Chinese messages are printed by Python (scripts/hint.py).
chcp 65001 >nul
cd /d "%~dp0.."
set "NO_PROXY=127.0.0.1,localhost,::1,0.0.0.0"
set "no_proxy=%NO_PROXY%"
set "HF_HUB_OFFLINE=1"
set "PYTHONIOENCODING=utf-8"
set "PY=%~dp0..\.venv-clean\Scripts\python.exe"
if not exist "%PY%" set "PY=%~dp0..\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -c "import torch;assert torch.cuda.is_available(),'torch is not a CUDA build'" || goto :fail
set "REF="
if exist "%~dp0..\assets\voice.wav" set "REF=--reference assets\voice.wav"
if exist "%~dp0..\assets\voice.flac" set "REF=--reference assets\voice.flac"
if not defined REF "%PY%" scripts\hint.py no_ref
"%PY%" main.py --model models/Haru-4B --device cuda %REF% %*
goto :eof
:fail
"%PY%" scripts\hint.py env_not_ready
pause
