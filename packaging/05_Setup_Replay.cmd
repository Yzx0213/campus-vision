@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONNOUSERSITE=1"
set "PYTHONPATH="
set "PYTHONHOME="
echo 仅供需要安装回放环境的成员。会联网安装依赖到当前目录下的 .venv，不修改原项目。
if exist ".venv\Scripts\python.exe" goto install
py -3.12 -V >nul 2>&1
if errorlevel 1 goto default
py -3.12 -m venv .venv
if errorlevel 1 goto error
goto install
:default
python -c "import sys;sys.exit(0 if sys.version_info[:2]==(3,12) else 1)"
if errorlevel 1 goto error
python -m venv .venv
if errorlevel 1 goto error
:install
".venv\Scripts\python.exe" -m pip install -r tools\requirements-replay.txt
if errorlevel 1 goto error
echo 回放依赖已就绪。请双击 01_Start_Web.cmd。
if not defined CAMPUS_NO_PAUSE pause
exit /b 0
:error
echo 未完成。请检查 Python 3.12 和网络，或使用已准备好的课程环境。
if not defined CAMPUS_NO_PAUSE pause
exit /b 1
