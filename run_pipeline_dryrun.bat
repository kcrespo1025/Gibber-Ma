@echo off
setlocal
set HSA_OVERRIDE_GFX_VERSION=10.3.0
set PY=D:\LocalAI\Generator\ComfyUI_TheRock\venv\Scripts\python.exe
set WORK=D:\LocalAI\gibber ma
cd /d "%WORK%"

echo ============================================================
echo  Gibber Ma - Pipeline DRY RUN (smoke test, no real training)
echo  Started: %DATE% %TIME%
echo ============================================================
echo.

"%PY%" pipeline.py --dry-run --reset 2>&1

echo.
echo ============================================================
echo  Dry run exited: %DATE% %TIME%
echo ============================================================
pause
