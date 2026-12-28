@echo off
setlocal
cd /d "%~dp0"
echo === KAGE LIVE installer ===

set PY=
for %%V in (3.13 3.12 3.11) do (
    if not defined PY (
        py -%%V -c "import sys" >nul 2>&1 && set PY=py -%%V
    )
)
if not defined PY (
    python -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>&1 && set PY=python
)
if not defined PY (
    echo ERROR: Python 3.11 or newer was not found.
    echo Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
    exit /b 1
)
echo Using %PY%

if not exist .venv\Scripts\python.exe (
    echo Creating virtual environment in .venv ...
    %PY% -m venv .venv || (echo ERROR: could not create the virtual environment & exit /b 1)
)

echo Installing dependencies (this can take a few minutes) ...
.venv\Scripts\python.exe -m pip install --upgrade pip >nul
.venv\Scripts\python.exe -m pip install -r requirements.txt || (
    echo ERROR: dependency installation failed. See the messages above.
    exit /b 1
)

echo Checking the installation ...
.venv\Scripts\python.exe -c "import PySide6, cv2, numpy, mss; print('core packages OK')" || exit /b 1
.venv\Scripts\python.exe -c "import rapidocr_onnxruntime; print('HUD OCR available')" 2>nul || echo NOTE: HUD OCR is not available; HUD values will be reported as unavailable.

echo.
echo Done. Start KAGE LIVE with run.bat
echo   run.bat --demo lead_pursuit     (start a synthetic training scenario immediately)
echo   .venv\Scripts\python.exe -m pytest   (run the automated tests)
endlocal
