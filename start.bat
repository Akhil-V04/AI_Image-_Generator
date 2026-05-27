@echo off
title Anti Gravity - AI Image Studio
color 0D

echo.
echo  ============================================
echo   ⚡ Anti Gravity - AI Image Studio
echo  ============================================
echo.
echo  Starting backend and frontend servers...
echo.
echo  Backend:  http://localhost:8000
echo  Frontend: http://localhost:4000
echo  API Docs: http://localhost:8000/docs
echo.
echo  Press Ctrl+C in each window to stop.
echo.

:: Set environment variables for VRAM optimization
set PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
set CUDA_LAUNCH_BLOCKING=0

:: Start Backend
echo  [1/2] Starting Backend (FastAPI)...
start "Anti Gravity - Backend" cmd /k "cd /d %~dp0backend && call venv\Scripts\activate.bat && python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload"

:: Wait for backend to start
echo  Waiting for backend to initialize...
timeout /t 5 /nobreak >nul

:: Start Frontend
echo  [2/2] Starting Frontend (Next.js)...
start "Anti Gravity - Frontend" cmd /k "cd /d %~dp0frontend && npm run dev"

:: Wait for frontend to start
timeout /t 5 /nobreak >nul

:: Open browser
echo.
echo  Opening browser...
start http://localhost:4000

echo.
echo  ============================================
echo   ⚡ Anti Gravity is running!
echo  ============================================
echo.
echo  Close this window or press any key to exit.
echo  (The servers will keep running in their own windows)
echo.
pause
