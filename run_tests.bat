@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\pytest.exe" (
    echo [ERROR] Virtual environment not found. Run:
    echo   py -3.13 -m venv .venv
    echo   .\.venv\Scripts\pip.exe install -r requirements.txt
    exit /b 1
)
echo Running RetiScan-AI preflight verification...
".venv\Scripts\python.exe" scripts\preflight_check.py
if errorlevel 1 exit /b 1
echo.
echo Running full automated test suite...
".venv\Scripts\pytest.exe" -v
