@echo off
echo ============================================================
echo  CrowdFlow AI — Quick Start
echo ============================================================
echo.

echo [1/3] Checking Python...
python --version 2>NUL
if %errorlevel% NEQ 0 (
    echo ERROR: Python not found. Install Python 3.10+ first.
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
echo [3/3] Starting CrowdFlow server...
echo.
echo  Frontend: Open frontend/index.html in your browser
echo  OR visit: http://localhost:8000/app
echo.
echo  API docs: http://localhost:8000/docs
echo.
echo ============================================================
echo  To train the ML model first, run:
echo    cd backend ^& python train_model.py --runs 200
echo ============================================================
echo.
python main.py

pause
