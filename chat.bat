@echo off
setlocal
set HSA_OVERRIDE_GFX_VERSION=10.3.0
set WORK=D:\LocalAI\gibber ma
set PY=D:\LocalAI\Generator\ComfyUI_TheRock\venv\Scripts\python.exe
cd /d "%WORK%"
echo Starting Gibber Ma chat...
echo Browser will open automatically.
echo Press Ctrl+C to stop the server.
echo.
"%PY%" serve.py --ckpt "runs\sft\sft_best.pt"
pause
