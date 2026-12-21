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
rem ===== Haru-122B-A10B-Preview (GGUF / llama.cpp, RTX 4090 24GB) =====
rem build the llama.cpp backend once (needs git + cmake + MSVC + a CUDA toolkit):
rem   "%PY%" -m pip install -e "%~dp0..\vendor\Haru\haru_llama"
rem   "%PY%" scripts\fetch_cuda13_toolkit.py
rem   scripts\build_122b_backend.bat
rem local GGUF repo: models\Haru-122B-GGUF (IQ2_S-IQ4_XS + NVFP4)
set "HARU_LLAMA_HOME=%~dp0..\models\.haru_llama"
set "HARU_LLAMA_LIB=%~dp0..\models\.haru_llama\libharu_llama.so"
rem the local CUDA 13 toolkit holds the runtime DLLs (cudart, cublasLt) of the backend
set "CT=%~dp0..\models\.haru_llama\cuda13"
if exist "%CT%\bin\x64" set "PATH=%CT%\bin;%CT%\bin\x64;%PATH%"
if exist "assets\voice.wav" (
  "%PY%" main.py --backend llama --llama-quant IQ2_S-IQ4_XS --gguf "%~dp0..\models\Haru-122B-GGUF" --reference assets\voice.wav %*
) else (
  "%PY%" main.py --backend llama --llama-quant IQ2_S-IQ4_XS --gguf "%~dp0..\models\Haru-122B-GGUF" %*
)
