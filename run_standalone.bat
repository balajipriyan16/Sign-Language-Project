@echo off
setlocal
cd /d "%~dp0"
title AI Sign Language Translator - Standalone Desktop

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
echo    AI Sign Language Translator - Standalone Desktop Application
echo ======================================================================
echo Features:
echo   - Real-time MediaPipe Hand and Arm tracking
echo   - Bidirectional GRU Neural Network (32 ISL Signs, ~3ms Latency)
echo   - On-Demand Speech Synthesis (Click-to-Speak or Press 'S')
echo   - Multi-Word Sequence Accumulator and NLP Grammar Engine
echo.
echo Controls inside window:
echo   [S] Speak  /  [U] Undo  /  [C] Clear  /  [M] Model  /  [R] Camera  /  [Q] Exit
echo ======================================================================
echo.

"%PY_EXE%" "%~dp0standalone_tracker.py" %*

echo.
echo Application closed.
pause
