@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

set "PY="
if exist "%~dp0.venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"
if not defined PY if exist "%APPDATA%\uv\python\cpython-3.12.16-windows-x86_64-none\python.exe" set "PY=%APPDATA%\uv\python\cpython-3.12.16-windows-x86_64-none\python.exe"
if not defined PY (
    for /d %%D in ("%APPDATA%\uv\python\cpython-3.12*") do (
        if exist "%%~fD\python.exe" set "PY=%%~fD\python.exe"
    )
)
if not defined PY (
    where py >nul 2>nul && (
        py -3.12 -c "import sys" >nul 2>nul && set "PY=py -3.12"
    )
)
if not defined PY (
    where python >nul 2>nul && set "PY=python"
)

if not defined PY (
    echo [ERROR] Python 3.10-3.12 not found. Please install Python 3.12 and retry.
    pause
    exit /b 1
)

if not exist "%~dp0.deps" (
    %PY% -c "import cv2, mediapipe, moderngl, pygame, numpy" >nul 2>nul
    if errorlevel 1 (
        echo Installing dependencies from requirements.txt...
        if not exist "%~dp0.venv" %PY% -m venv "%~dp0.venv"
        if exist "%~dp0.venv\Scripts\python.exe" (
            "%~dp0.venv\Scripts\python.exe" -m pip install --upgrade pip
            "%~dp0.venv\Scripts\python.exe" -m pip install -r requirements.txt
            set "PY=%~dp0.venv\Scripts\python.exe"
        ) else (
            %PY% -m pip install -r requirements.txt
        )
    )
)

echo Starting AirWrite 3D (Desktop Transparent Overlay + Web Dashboard on http://localhost:8000)...
start "" http://localhost:8000
%PY% main.py
if errorlevel 1 pause
