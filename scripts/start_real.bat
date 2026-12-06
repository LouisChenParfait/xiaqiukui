@echo off
chcp 65001 >nul
cd /d "%~dp0.."
set "NO_PROXY=127.0.0.1,localhost,::1,0.0.0.0"
set "no_proxy=%NO_PROXY%"
set "HF_HUB_OFFLINE=1"
set "PY=%~dp0..\.venv-clean\Scripts\python.exe"
if not exist "%PY%" set "PY=%~dp0..\.venv\Scripts\python.exe"
"%PY%" -c "import torch;assert torch.cuda.is_available(),'torch 不是 CUDA 版'" || goto :fail
set "REF="
if exist "%~dp0..\assets\voice.wav" set "REF=--reference assets\voice.wav"
if exist "%~dp0..\assets\voice.flac" set "REF=--reference assets\voice.flac"
if not defined REF echo [提示] 未找到 assets\voice.wav：没有参考音频时音色会漂移、会蹦外语。
"%PY%" main.py --model models/Haru-4B --device cuda %REF% %*
goto :eof
:fail
echo 环境未就绪：先按 README 建 venv、装 CUDA 版 torch 与 requirements.txt。
pause
