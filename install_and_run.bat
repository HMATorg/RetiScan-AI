@echo off
setlocal
cd /d "%~dp0"
echo ============================================================
echo   RetiScan-AI - One-Click Windows Installer and Launcher
echo ============================================================
if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating isolated Python virtual environment...
    where py >nul 2>nul
    if %errorlevel%==0 (
        py -3.13 -m venv .venv 2>nul || py -3 -m venv .venv
    ) else (
        python -m venv .venv
    )
    if errorlevel 1 (
        echo [ERROR] Python 3.11-3.13 not found. Install Python from https://www.python.org/
        pause
        exit /b 1
    )
    echo [2/3] Installing RetiScan-AI dependencies...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\pip.exe" install -r requirements-portable.txt
    if errorlevel 1 (
        echo [ERROR] Dependency installation failed.
        pause
        exit /b 1
    )
)
echo [3/3] Running pre-flight checkpoint and integrity verification...
".venv\Scripts\python.exe" scripts\preflight_check.py
if errorlevel 1 (
    pause
    exit /b 1
)
echo Launching RetiScan-AI on http://localhost:8505 ...
".venv\Scripts\streamlit.exe" run app.py --server.port 8505
