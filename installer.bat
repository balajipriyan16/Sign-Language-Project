@echo off
title AI Sign Language Translator - Setup and Run
cd /d "%~dp0"

echo ======================================================================
echo    AI SIGN LANGUAGE TRANSLATOR - ONE-CLICK SETUP AND LAUNCHER
echo ======================================================================
echo.

:: 1. Check Python installation
echo [*] Checking Python installation...
where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python was not found in your system PATH!
    echo Please install Python 3.10, 3.11, 3.12, or 3.13+ from https://www.python.org/
    echo Be sure to check the box: "Add Python to PATH" during installation.
    echo.
    pause
    exit /b 1
)

for /f "tokens=*" %%i in ('python --version 2^>^&1') do set "PY_VER=%%i"
echo [+] Found: %PY_VER%
echo.

:: 2. Check and Create Virtual Environment (.venv)
set "VENV_DIR=%~dp0.venv"
if not exist "%VENV_DIR%\Scripts\python.exe" (
    if exist "%~dp0..\.venv\Scripts\python.exe" (
        set "VENV_DIR=%~dp0..\.venv"
    )
)

if not exist "%VENV_DIR%\Scripts\python.exe" (
    echo [*] Virtual environment not found. Creating .venv...
    python -m venv "%~dp0.venv"
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment!
        pause
        exit /b 1
    )
    set "VENV_DIR=%~dp0.venv"
    echo [+] Successfully created virtual environment!
) else (
    echo [+] Virtual environment found at: %VENV_DIR%
)
echo.

:: 3. Upgrade Core Build Tools
set "PYTHON_EXE=%VENV_DIR%\Scripts\python.exe"
echo [*] Upgrading core build tools (pip, setuptools, wheel)...
"%PYTHON_EXE%" -m pip install --upgrade pip setuptools wheel

:: 4. Install Required Packages
echo [*] Checking and installing required packages from requirements.txt...
"%PYTHON_EXE%" -m pip install -r "%~dp0requirements.txt"
if errorlevel 1 (
    echo [ERROR] Package installation failed!
    echo Please verify your internet connection and try running installer.bat again.
    pause
    exit /b 1
)

echo.
echo ======================================================================
echo             [+] SETUP COMPLETED SUCCESSFULLY!
echo ======================================================================
echo.
echo Hello
echo Starting Application in 3 seconds...
echo Press 's' to speak translated sentence
echo Press 'c' to clear word sequence
echo Press 'q' to quit
echo.

timeout /t 3 >nul 2>&1

"%PYTHON_EXE%" "%~dp0standalone_tracker.py"

pause
