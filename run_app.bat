@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\streamlit.exe" (
    echo [ERROR] Virtual environment not found. Run:
    echo   py -3.13 -m venv .venv
    echo   .\.venv\Scripts\pip.exe install -r requirements.txt
    exit /b 1
)
echo Launching RetiScan-AI Research Prototype...
".venv\Scripts\streamlit.exe" run app.py
