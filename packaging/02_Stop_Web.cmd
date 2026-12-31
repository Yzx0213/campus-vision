@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
set "PYTHONHOME="
set "BIN="
if defined CAMPUS_WEB_PYTHON set "BIN=%CAMPUS_WEB_PYTHON%"
if not defined BIN if defined CAMPUS_PYTHON set "BIN=%CAMPUS_PYTHON%"
if not defined BIN if exist "CV_Project\.venv\Scripts\python.exe" set "BIN=CV_Project\.venv\Scripts\python.exe"
if not defined BIN if exist ".venv\Scripts\python.exe" set "BIN=.venv\Scripts\python.exe"
if not defined BIN if exist "..\09_B101_Runtime\.venv\Scripts\python.exe" set "BIN=..\09_B101_Runtime\.venv\Scripts\python.exe"
if not defined BIN if exist "..\CV_Project\.venv\Scripts\python.exe" set "BIN=..\CV_Project\.venv\Scripts\python.exe"
if defined BIN goto chosen
py -3.12 -V >nul 2>&1
if errorlevel 1 goto default
py -3.12 -B -X utf8 tools\portable.py --stop %*
goto finish
:default
set "BIN=python"
:chosen
"%BIN%" -B -X utf8 tools\portable.py --stop %*
:finish
set "STATUS=%ERRORLEVEL%"
if not "%STATUS%"=="0" echo 若无法启动，请检查 Python 3.12 与依赖，详见 00_先看这里.html。
if not "%STATUS%"=="0" if not defined CAMPUS_NO_PAUSE pause
exit /b %STATUS%
