@echo off
title Voice2Text4Meeting - Setup
echo ============================================
echo   Voice2Text4Meeting - One-time Setup
echo   by Jacob Zhu 2026
echo ============================================
echo.

:: Check if conda is available
where conda >nul 2>&1
if %errorlevel% neq 0 (
    echo [!] Conda not found. Please install Miniconda or Anaconda first:
    echo     https://docs.anaconda.com/miniconda/install/
    echo.
    pause
    exit /b 1
)

:: Create conda environment
echo [1/4] Creating conda environment (whisperx, Python 3.11)...
call conda create -n whisperx python=3.11 -y
if %errorlevel% neq 0 (
    echo [!] Failed to create conda environment.
    pause
    exit /b 1
)

:: Activate environment
call conda activate whisperx

:: Install PyTorch with CUDA
echo.
echo [2/4] Installing PyTorch (CUDA 12.4)...
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
if %errorlevel% neq 0 (
    echo [!] PyTorch install failed. Trying CPU version...
    pip install torch torchaudio
)

:: Install WhisperX + GUI dependencies
echo.
echo [3/4] Installing WhisperX and GUI dependencies...
pip install whisperx customtkinter

:: Install FFmpeg
echo.
echo [4/4] Installing FFmpeg...
winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements 2>nul
if %errorlevel% neq 0 (
    echo [!] winget FFmpeg install failed. Trying conda...
    conda install -c conda-forge ffmpeg -y
)

echo.
echo ============================================
echo   Setup complete!
echo   Run "run.bat" to start the application.
echo ============================================
echo.
pause
