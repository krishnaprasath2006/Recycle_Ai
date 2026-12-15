@echo off
setlocal
cd /d "%~dp0"
echo ==========================================
echo ReCycleAI - Windows Environment Setup
echo ==========================================

set PY_CMD=
py -3.11 --version >nul 2>&1
if %errorlevel%==0 set PY_CMD=py -3.11
if not defined PY_CMD (
  py -3.12 --version >nul 2>&1
  if %errorlevel%==0 set PY_CMD=py -3.12
)
if not defined PY_CMD (
  echo Python 3.11 or 3.12 was not found.
  echo Install Python 3.11 or 3.12, enable the Python Launcher, then run this file again.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo Creating project virtual environment...
  %PY_CMD% -m venv .venv
  if errorlevel 1 goto :error
) else (
  echo Existing .venv found. Reusing it.
)

echo Upgrading pip...
.venv\Scripts\python.exe -m pip install --upgrade pip
if errorlevel 1 goto :error

echo Installing backend requirements...
.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
if errorlevel 1 goto :error

echo.
echo Python environment setup complete.
echo Virtual environment: %CD%\.venv

echo.
where npm >nul 2>&1
if %errorlevel%==0 (
  echo Installing frontend npm packages...
  cd frontend
  call npm install
  if errorlevel 1 goto :error
  cd ..
) else (
  echo Node.js/npm not found. Install Node.js LTS, then run frontend\npm install manually.
)
echo.
echo Setup finished. Start backend with run_backend.bat and frontend with run_frontend.bat.
pause
exit /b 0

:error
echo.
echo Setup failed. Read the error above, fix it, and run setup_windows.bat again.
pause
exit /b 1
