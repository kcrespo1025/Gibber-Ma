@echo off
setlocal

set PY=D:\LocalAI\Generator\ComfyUI_TheRock\venv\Scripts\python.exe
set HSA_OVERRIDE_GFX_VERSION=10.3.0
set WORK=D:\LocalAI\gibber ma

cd /d "%WORK%"

echo ============================================================
echo  Gibber Ma - Full training pipeline
echo  Started: %DATE% %TIME%
echo ============================================================

:: ---------- STEP 1: PRETRAIN (resume from last checkpoint) ----------
echo.
echo [1/2] Pretraining...
"%PY%" train.py ^
    --preset medium ^
    --batch-size 4 ^
    --grad-accum 5 ^
    --max-tokens 220000000 ^
    --resume auto ^
    2>&1 | "%PY%" -u -c "import sys,os; log=open(r'runs\pretrain\train_stdout.txt','a'); [print(l,end='') or log.write(l) or log.flush() for l in iter(sys.stdin.readline,'')]"

if errorlevel 1 (
    echo.
    echo ERROR: Pretraining failed. Check runs\pretrain\train_stdout.txt
    echo Stopping.
    pause
    exit /b 1
)

echo.
echo Pretraining complete: %DATE% %TIME%

:: ---------- STEP 2: SFT ----------
echo.
echo [2/2] Instruction tuning (SFT)...
"%PY%" sft.py ^
    --ckpt runs\pretrain\best.pt ^
    --out runs\sft ^
    --epochs 2 ^
    2>&1 | "%PY%" -u -c "import sys,os; log=open(r'runs\sft\sft_stdout.txt','a'); [print(l,end='') or log.write(l) or log.flush() for l in iter(sys.stdin.readline,'')]"

if errorlevel 1 (
    echo.
    echo ERROR: SFT failed. Check runs\sft\sft_stdout.txt
    pause
    exit /b 1
)

echo.
echo ============================================================
echo  All done! %DATE% %TIME%
echo  Pretrain checkpoint : runs\pretrain\best.pt
echo  SFT checkpoint      : runs\sft\sft_best.pt
echo  Chat (browser)      : python serve.py --ckpt runs\sft\sft_best.pt
echo  Chat (terminal)     : python chat.py  --ckpt runs\sft\sft_best.pt
echo ============================================================
pause
