@echo off
cd /d "%~dp0"
title SatyaLens
if not exist "app\winner.pt" (
    echo The trained model is missing. Put winner.pt inside the "app" folder.
    pause
    exit /b 1
)
if exist ".venv\ready.txt" goto run

set "PY=py -3"
%PY% --version >nul 2>&1 || set "PY=python"
%PY% -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>&1
if errorlevel 1 (
    echo Python 3.11 or newer is needed. Install Python 3.13 from python.org
    echo and tick "Add python.exe to PATH" during the installation.
    pause
    exit /b 1
)
echo First start: installing the programs. This needs internet and some minutes.
%PY% -m venv .venv || goto failed
".venv\Scripts\python.exe" -m pip install -r requirements-demo.txt || goto failed
echo ready> ".venv\ready.txt"

:run
echo Starting SatyaLens. The browser opens by itself. Keep this window open.
".venv\Scripts\python.exe" app\app.py
pause
exit /b 0

:failed
echo The installation did not finish. Check the internet and start this file again.
pause
exit /b 1
