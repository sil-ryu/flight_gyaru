@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    echo KAGE LIVE is not installed yet. Run install.bat first.
    pause
    exit /b 1
)
.venv\Scripts\python.exe -m app.main %*
