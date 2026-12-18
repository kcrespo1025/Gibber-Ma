@echo off
setlocal
set HSA_OVERRIDE_GFX_VERSION=10.3.0
set PY=D:\LocalAI\Generator\ComfyUI_TheRock\venv\Scripts\python.exe
set WORK=D:\LocalAI\gibber ma
cd /d "%WORK%"

echo ============================================================
echo  Gibber Ma - Autonomous Training Pipeline
echo  Started: %DATE% %TIME%
echo  Logs: runs\pipeline\
echo ============================================================
echo.
echo This window must stay open. Close it only to stop training.
echo To resume after a crash, just run this bat again.
echo.

"%PY%" pipeline.py 2>&1

echo.
echo ============================================================
echo  Pipeline exited: %DATE% %TIME%
echo ============================================================
pause
