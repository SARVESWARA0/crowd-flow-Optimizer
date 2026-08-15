@echo off
echo ============================================================
echo  CrowdFlow AI — Crowd Intelligence Command Center v2.0
echo ============================================================
echo.

echo [1/3] Checking Python...
python --version 2>NUL
if %errorlevel% NEQ 0 (
    echo ERROR: Python not found. Please install Python 3.10+ first.
    pause
    exit /b 1
)

echo.
echo [2/3] Setting up Python environment...
cd backend
if not exist venv (
    echo Creating virtual environment...
    python -m venv venv
)
call venv\Scripts\activate.bat
echo Installing dependencies...
pip install -r requirements.txt
if %errorlevel% NEQ 0 (
    echo ERROR: pip install failed.
    pause
    exit /b 1
)

echo.
echo [3/3] Launching CrowdFlow AI Server...
echo.
echo  Dashboard: http://localhost:8000/app
echo  API Docs:  http://localhost:8000/docs
echo.

start "" "http://localhost:8000/app"

python main.py

pause
