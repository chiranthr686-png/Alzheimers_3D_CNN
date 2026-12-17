@echo off
echo ============================================================
echo   Alzheimer's Disease Classification Using 3D CNN
echo   Project ID: 4PS24CI008  ^|  Student: CHIRANTH R
echo   Setting up Python Virtual Environment and Dependencies...
echo ============================================================

where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH.
    echo Please install Python 3.10 - 3.13 from https://www.python.org/
    pause
    exit /b 1
)

if not exist ".venv" (
    echo Creating virtual environment in .venv ...
    python -m venv .venv
)

call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt

echo.
echo [SUCCESS] Setup complete!
echo Next steps:
echo   1. Place 3D NIfTI MRI scans in data\raw\^<Class Name^>\
echo   2. Run: .venv\Scripts\python.exe train.py
echo   3. Launch web app: run_app.bat
pause
