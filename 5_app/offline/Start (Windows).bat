@echo off
rem Knee OA grader - offline launcher for Windows. Double-click to start.
cd /d "%~dp0"
set PY=
where py >nul 2>nul && set PY=py -3
if "%PY%"=="" where python >nul 2>nul && set PY=python
if "%PY%"=="" (
  echo Python 3.10 or newer is needed. Install it from https://www.python.org/downloads/ ^(tick "Add python.exe to PATH"^), then double-click this file again.
  pause & exit /b 1
)
if not exist .venv (
  echo Setting up ^(first run only^)...
  %PY% -m venv .venv || (echo Could not create the environment. & pause & exit /b 1)
)
call .venv\Scripts\activate.bat
if not exist .venv\installed.txt (
  echo Installing the required packages ^(first run only, about 5 minutes^)...
  python -m pip install --upgrade pip && python -m pip install -r requirements.txt && echo ok> .venv\installed.txt || (echo Installation failed: check the internet connection, then try again. & pause & exit /b 1)
)
python run_offline.py
pause
