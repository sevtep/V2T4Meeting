@echo off
:: Find conda
where conda >nul 2>&1
if %errorlevel% neq 0 (
    echo Conda not found. Please run install.bat first.
    pause
    exit /b 1
)

:: Activate and run
call conda activate whisperx
start /b pythonw "%~dp0gui.py"
