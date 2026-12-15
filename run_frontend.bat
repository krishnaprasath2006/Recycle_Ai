@echo off
cd /d "%~dp0frontend"
if not exist "node_modules" (
  echo Frontend dependencies missing. Run npm install in the frontend folder.
  pause
  exit /b 1
)
echo Starting ReCycleAI frontend on http://127.0.0.1:5175 ...
call npm run dev -- --host 127.0.0.1 --port 5175 --strictPort
pause
