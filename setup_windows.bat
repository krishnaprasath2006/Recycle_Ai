@echo off
setlocal
cd /d "%~dp0"
where npm >nul 2>&1 || goto :missing
if exist ".venv\Scripts\python.exe" goto :install
py -3.12 --version >nul 2>&1
if not errorlevel 1 (
  py -3.12 -m venv .venv
) else (
  py -3.11 -m venv .venv
)
if errorlevel 1 goto :missing
:install
set PY=.venv\Scripts\python.exe
%PY% -m pip install --upgrade pip || goto :error
%PY% -m pip install -r backend\requirements.txt || goto :error
%PY% backend\tools\export.py || goto :error
call npm --prefix frontend ci || goto :error
call npm --prefix frontend run build || goto :error
echo Setup complete. Double-click run_backend.bat to start ReCycleAI.
pause
exit /b 0
:missing
echo Install Python 3.12 or 3.11 with the py launcher and Node.js LTS.
:error
echo Setup failed. Check the errors above.
pause
exit /b 1
