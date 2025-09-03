@echo off
setlocal

echo ==========================================
echo   Ultimate Proctor Setup (Python 3.11)
echo ==========================================

:: Check if python 3.11 is available
for /f "tokens=2 delims= " %%v in ('py -0p ^| find "3.11"') do (
    set PY311=%%v
)

if not defined PY311 (
    echo [ERROR] Python 3.11 is not installed or not registered with py launcher.
    echo Please install Python 3.11 from https://www.python.org/downloads/
    pause
    exit /b 1
)

echo [OK] Found Python 3.11 at %PY311%

:: Create virtual environment
echo Creating virtual environment "veno"...
py -3.11 -m venv veno

:: Activate venv
echo Activating virtual environment...
call veno\Scripts\activate.bat

:: Upgrade pip
echo Upgrading pip...
python -m pip install --upgrade pip

:: Install requirements
if exist requirements.txt (
    echo Installing requirements from requirements.txt...
    pip install -r requirements.txt
) else (
    echo [WARN] requirements.txt not found. Installing known dependencies...
    pip install opencv-python mediapipe customtkinter pillow sounddevice numpy psutil
)

echo ==========================================
echo   Setup complete! To start using:
echo   veno\Scripts\activate
echo   python Ultimate.py
echo ==========================================
pause
