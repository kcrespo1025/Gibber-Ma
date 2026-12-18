@echo off
setlocal
set PY=D:\LocalAI\Generator\ComfyUI_TheRock\venv\Scripts\python.exe
set WORK=D:\LocalAI\gibber ma
cd /d "%WORK%"
"%PY%" check_progress.py
pause
