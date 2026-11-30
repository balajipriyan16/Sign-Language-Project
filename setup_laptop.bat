@echo off
title AI Sign Language Translator - Laptop Setup Wizard
cd /d "%~dp0"

echo ======================================================================
echo    AI SIGN LANGUAGE TRANSLATOR - ONE-CLICK LAPTOP SETUP WIZARD
echo ======================================================================
echo.
echo This wizard will set up the project on your laptop so you can
echo present and demo the application seamlessly.
echo.

:: 1. Check Python installation
echo [1/4] Checking Python installation on your laptop...
where python >nul 2>&1
if errorlevel 1 (
    echo.
    echo ======================================================================
    echo [ERROR] Python was not found in your system PATH!
    echo.
    echo To fix this:
    echo  1. Download Python 3.10, 3.11, 3.12, or 3.13 from:
    echo     https://www.python.org/downloads/
    echo  2. IMPORTANT: During installation, CHECK the box:
    echo     [X] "Add python.exe to PATH"
    echo  3. After installation finishes, run setup_laptop.bat again!
    echo ======================================================================
    echo.
    pause
    exit /b 1
)

for /f "tokens=*" %%i in ('python --version 2^>^&1') do set "PY_VER=%%i"
echo [+] Found Python: %PY_VER%
echo.

:: 2. Create Virtual Environment (.venv) on this laptop
echo [2/4] Setting up clean virtual environment (.venv)...
set "VENV_DIR=%~dp0.venv"
if not exist "%VENV_DIR%\Scripts\python.exe" (
    echo [*] Creating virtual environment (.venv)...
    python -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment!
        pause
        exit /b 1
    )
    echo [+] Created .venv successfully!
) else (
    echo [+] Existing .venv detected. Reusing environment!
)
echo.

:: 3. Install Requirements
echo [3/4] Installing all required libraries from requirements.txt...
echo (This includes OpenCV, MediaPipe, TensorFlow, Keras, Streamlit, PyTTSx3, NLTK, Transformers)
set "PYTHON_EXE=%VENV_DIR%\Scripts\python.exe"
"%PYTHON_EXE%" -m pip install --upgrade pip
"%PYTHON_EXE%" -m pip install -r "%~dp0requirements.txt"
if errorlevel 1 (
    echo.
    echo [ERROR] Package installation encountered an issue!
    echo Please ensure your laptop is connected to the internet and run setup_laptop.bat again.
    pause
    exit /b 1
)
echo.

:: 4. Verify System Pipeline
echo [4/4] Verifying pipeline and pre-trained models...
"%PYTHON_EXE%" -c "import cv2, mediapipe, streamlit, pyttsx3, tensorflow, keras, nltk, transformers; print('[+] All core libraries verified successfully!')"
if errorlevel 1 (
    echo [WARNING] One or more modules could not be verified. Check logs above.
) else (
    echo.
    echo ======================================================================
    echo       [+] SETUP COMPLETED SUCCESSFULLY! READY FOR PRESENTATION!
    echo ======================================================================
    echo.
    echo You can now present the project using either of the launcher scripts:
    echo   1. Double-click "run_app.bat"        - Streamlit Web Dashboard
    echo   2. Double-click "run_standalone.bat" - OpenCV Desktop Application
    echo.
)

set /p CHOICE="Would you like to start the Streamlit presentation app now? (Y/N): "
if /i "%CHOICE%"=="Y" (
    echo Starting Streamlit app...
    call "%~dp0run_app.bat"
) else (
    echo You can start the app anytime by double-clicking run_app.bat!
    pause
)
