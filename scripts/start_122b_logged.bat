@echo off
setlocal
cd /d "%~dp0.."
set "NO_PROXY=127.0.0.1,localhost,::1,0.0.0.0"
set "no_proxy=%NO_PROXY%"
set "HF_HUB_OFFLINE=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONUNBUFFERED=1"
set "PY=%~dp0..\.venv-clean\Scripts\python.exe"
if not exist "%PY%" set "PY=%~dp0..\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
set "HARU_LLAMA_HOME=%~dp0..\models\.haru_llama"
set "HARU_LLAMA_LIB=%~dp0..\models\.haru_llama\libharu_llama.so"
set "CT=%~dp0..\models\.haru_llama\cuda13"
if exist "%CT%\bin\x64" set "PATH=%CT%\bin;%CT%\bin\x64;%PATH%"
if not exist "logs" mkdir "logs"
rem stdout = app diagnostics, stderr = llama.cpp noise (graph spam)
"%PY%" main.py --backend llama --llama-quant IQ2_S-IQ4_XS --gguf "%~dp0..\models\Haru-122B-GGUF" --reference assets\voice.wav %* > "logs\haru-122b.log" 2> "logs\haru-122b.err.log"
