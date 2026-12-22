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
rem ===== free chat (microphone) =====
rem desktop pet shell runs separately: desktop\pet_window.py
rem scheme B (MiniCPM5-1B + CosyVoice) when both are available, else Haru-4B
set "COSY_ROOT=%HARU_COSY_VOICE_ROOT%"
if not defined COSY_ROOT set "COSY_ROOT=D:\AI_TTS\CosyVoice-V50\CosyVoice-V50\CosyVoice-V50"
set "USE_B="
if exist "%COSY_ROOT%\wzf310\python.exe" set "USE_B=1"
if not exist "models\MiniCPM5-1B\config.json" if not exist "D:\hf_models\MiniCPM5-1B\config.json" set "USE_B="
if /i "%HARU_LAUNCH%"=="4b" set "USE_B="
set "BK_ARGS=--backend torch --asr medium"
if defined USE_B set "BK_ARGS=--backend minicpm --asr small --tts-voice cosyvoice:qiuku"
if exist "assets\voice.wav" (
  "%PY%" main.py %BK_ARGS% --reference assets\voice.wav %*
) else (
  "%PY%" main.py %BK_ARGS% %*
)
