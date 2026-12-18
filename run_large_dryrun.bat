@echo off
setlocal
set HSA_OVERRIDE_GFX_VERSION=10.3.0
set PY=D:\LocalAI\Generator\ComfyUI_TheRock\venv\Scripts\python.exe
set WORK=D:\LocalAI\gibber ma
cd /d "%WORK%"
echo ============================================================
echo  Gibber Ma - LARGE Pipeline DRY RUN
echo ============================================================
"%PY%" pipeline_large.py --dry-run --reset 2>&1
pause
