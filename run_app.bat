@echo off
echo ============================================================
echo   Launching Streamlit Web App - Alzheimer's 3D CNN
echo   Project ID: 4PS24CI008  ^|  Student: CHIRANTH R
echo ============================================================

if exist ".venv\Scripts\python.exe" (
    .venv\Scripts\python.exe -m streamlit run app.py
) else (
    echo [INFO] .venv not found, using system python...
    python -m streamlit run app.py
)
pause
