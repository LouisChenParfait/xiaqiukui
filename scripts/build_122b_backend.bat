@echo off
rem Build the Haru 122B llama.cpp backend (libharu_llama.so) on Windows.
rem Needs: MSVC (vcvars64), CUDA toolkit, cmake and ninja. Nothing is installed system-wide.
setlocal
set "ROOT=%~dp0.."
set "VENV=%ROOT%\.venv-clean"
if not exist "%VENV%" set "VENV=%ROOT%\.venv"
set "HH=%ROOT%\models\.haru_llama"
set "NINJA=%ROOT%\tools\ninja"
set "CT=%ROOT%\models\.haru_llama\cuda13"
if not exist "%CT%\bin\nvcc.exe" (
  echo [build] ERROR: local CUDA 13 toolkit missing. Run: python scripts\fetch_cuda13_toolkit.py
  exit /b 1
)

rem locate vcvars64.bat under the usual Visual Studio install roots
set "VCVARS="
for /f "delims=" %%F in ('dir /b /s "%ProgramFiles%\Microsoft Visual Studio\vcvars64.bat" 2^>nul') do if not defined VCVARS set "VCVARS=%%F"
if not defined VCVARS for /f "delims=" %%F in ('dir /b /s "%ProgramFiles(x86)%\Microsoft Visual Studio\vcvars64.bat" 2^>nul') do if not defined VCVARS set "VCVARS=%%F"
if not exist "%VCVARS%" (
  echo [build] ERROR: vcvars64.bat not found. Install Visual Studio Build Tools with the C++ workload.
  exit /b 1
)

call "%VCVARS%" >nul
if errorlevel 1 (
  echo [build] ERROR: vcvars64.bat failed.
  exit /b 1
)

set "PATH=%CT%\bin;%CT%\bin\x64;%NINJA%;%VENV%\Scripts;%PATH%"
set "CUDAToolkit_ROOT=%CT%"
set "HARU_LLAMA_HOME=%HH%"
set "HARU_LLAMA_LIB=%HH%\libharu_llama.so"
rem CUDA 12.8 (installed) crashes in cudafe++ with the VS 2026 compiler; the local
rem CUDA 13.4 toolkit in models\.haru_llama\cuda13 is used instead.
set "NVCC_PREPEND_FLAGS=-allow-unsupported-compiler"

echo [build] home=%HH%
echo [build] configure: Ninja, CUDA arch 89
"%VENV%\Scripts\python.exe" -m haru_llama.build --home "%HH%" --generator Ninja --cuda-architectures 89 --jobs 16 --cmake-arg=-DCMAKE_CUDA_COMPILER=%CT%/bin/nvcc.exe
if errorlevel 1 (
  echo [build] ERROR: build failed.
  exit /b 1
)
echo [build] OK: %HARU_LLAMA_LIB%
endlocal
