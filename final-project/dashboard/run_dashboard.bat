@echo off
cd /d "%~dp0"
echo Starting Streamlit Dashboard...
python -m streamlit run app.py
if errorlevel 1 (
    echo.
    echo Failed to start the dashboard. Press any key to close.
    pause >nul
)
