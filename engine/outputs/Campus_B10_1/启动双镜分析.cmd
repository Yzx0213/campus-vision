@echo off
setlocal
cd /d "%~dp0"
if not defined B101_PYTHON if exist "%~dp0..\..\.venv\Scripts\python.exe" set "B101_PYTHON=%~dp0..\..\.venv\Scripts\python.exe"
if not defined B101_PYTHON if exist "F:\CV_Project\.venv\Scripts\python.exe" set "B101_PYTHON=F:\CV_Project\.venv\Scripts\python.exe"
if not defined B101_PYTHON set "B101_PYTHON=python"
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
"%B101_PYTHON%" -B "code\runtime101.py" gui
if errorlevel 1 pause
endlocal
