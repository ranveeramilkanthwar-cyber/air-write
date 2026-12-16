@echo off
cd /d "%~dp0"

set "PY="
if exist "%~dp0.venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"
if not defined PY if exist "%APPDATA%\uv\python\cpython-3.12.16-windows-x86_64-none\python.exe" set "PY=%APPDATA%\uv\python\cpython-3.12.16-windows-x86_64-none\python.exe"
if not defined PY (
    for /d %%D in ("%APPDATA%\uv\python\cpython-3.12*") do (
        if exist "%%~fD\python.exe" set "PY=%%~fD\python.exe"
    )
)
if not defined PY set "PY=python"

echo Starting AirWrite 3D Web Dashboard on http://localhost:8000 ...
start "" http://localhost:8000
%PY% main.py --web
if errorlevel 1 pause
