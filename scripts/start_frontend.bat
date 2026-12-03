@echo off
setlocal
cd /d "%~dp0..\frontend"
if not exist "node_modules" (
  echo [ERROR] npm install belum dijalankan pada folder frontend.
  pause
  exit /b 1
)
call npm run dev
pause
