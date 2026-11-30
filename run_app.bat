@echo off
setlocal
cd /d "%~dp0"
title AI Sign Language Translator - Streamlit Web Dashboard

set "STREAMLIT_CONFIG_DIR=%~dp0.streamlit"
set "STREAMLIT_BROWSER_GATHER_USAGE_STATS=false"

set "PY_EXE=%~dp0.venv\Scripts\python.exe"
if exist "%PY_EXE%" goto FOUND_PY

set "PY_EXE=%~dp0..\.venv\Scripts\python.exe"
if exist "%PY_EXE%" goto FOUND_PY

echo [ERROR] Python environment was not found.
echo Checked:
echo   %~dp0.venv\Scripts\python.exe
echo   %~dp0..\.venv\Scripts\python.exe
echo.
echo Please run setup_laptop.bat first.
echo.
pause
exit /b 1

:FOUND_PY
echo ======================================================================
echo    AI Sign Language Translator - Streamlit Web Dashboard
echo ======================================================================
echo Features:
echo   - Interactive Web Dashboard on http://localhost:8501
echo   - Live Hand and Arm skeleton overlays
echo   - GRU Neural Network (32 ISL Signs) + Heuristic ASL
echo   - Popout Click-to-Speak Audio Synthesis
echo ======================================================================
echo.

"%PY_EXE%" -m streamlit run "%~dp0app.py" %*

echo.
echo Application closed.
pause
