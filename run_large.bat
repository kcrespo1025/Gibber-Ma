@echo off
setlocal
set HSA_OVERRIDE_GFX_VERSION=10.3.0
set PY=D:\LocalAI\Generator\ComfyUI_TheRock\venv\Scripts\python.exe
set WORK=D:\LocalAI\gibber ma
cd /d "%WORK%"
echo ============================================================
echo  Gibber Ma - LARGE Model Training Pipeline
echo  Started: %DATE% %TIME%
echo  This will take approximately 8-10 hours.
echo  Logs: runs\pipeline_large\
echo  DO NOT close this window.
echo  If it closes, just run this bat again to resume.
echo ============================================================
echo.
"%PY%" pipeline_large.py 2>&1
echo.
echo Pipeline exited: %DATE% %TIME%
pause
