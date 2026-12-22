@echo off
rem ===== Haru backend launcher =====
rem Scheme B (MiniCPM5-1B text brain + CosyVoice throat + offline ASR) is used when
rem both pieces are present locally; otherwise fall back to Haru-4B (torch backend).
rem Force one or the other: set HARU_LAUNCH=4b or HARU_LAUNCH=b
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
rem --- scheme B detection: CosyVoice sidecar python + MiniCPM5-1B weights ---
set "COSY_ROOT=%HARU_COSY_VOICE_ROOT%"
if not defined COSY_ROOT set "COSY_ROOT=D:\AI_TTS\CosyVoice-V50\CosyVoice-V50\CosyVoice-V50"
set "USE_B="
if exist "%COSY_ROOT%\wzf310\python.exe" set "USE_B=1"
if not exist "models\MiniCPM5-1B\config.json" if not exist "D:\hf_models\MiniCPM5-1B\config.json" set "USE_B="
if /i "%HARU_LAUNCH%"=="4b" set "USE_B="
set "BK_ARGS=--backend torch --asr medium"
if defined USE_B set "BK_ARGS=--backend minicpm --asr small --tts-voice cosyvoice:qiuku"
rem strategist = a small local LLM gives topic hints in the background,
rem so she can dig deeper instead of staying on the surface.
rem Set HARU_STRATEGIST=off (env var) to run without it.
if "%HARU_STRATEGIST%"=="off" goto :no_strategist
"%PY%" scripts\run_backend.py %BK_ARGS% --log-file "logs\backend.log" --strategist local %*
goto :done
:no_strategist
"%PY%" scripts\run_backend.py %BK_ARGS% --log-file "logs\backend.log" %*
:done
echo.
echo [backend] Backend process exited. Full log: logs\backend.log
pause
