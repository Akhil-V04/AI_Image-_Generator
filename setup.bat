@echo off
title Anti Gravity - Setup
color 0D

echo.
echo  ============================================
echo   ⚡ Anti Gravity - AI Image Studio Setup
echo  ============================================
echo.
echo  This will set up everything you need to run
echo  Anti Gravity on your system.
echo.
echo  System Requirements:
echo    - NVIDIA GPU with 4GB+ VRAM
echo    - Python 3.10+
echo    - Node.js 18+
echo    - 16GB+ RAM
echo.
pause

:: ============================================
:: Step 1: Check NVIDIA GPU / CUDA
:: ============================================
echo.
echo [1/7] Checking NVIDIA GPU...
nvidia-smi >nul 2>&1
if %errorlevel% neq 0 (
    echo  [ERROR] nvidia-smi not found!
    echo  Please install the latest NVIDIA drivers from:
    echo  https://www.nvidia.com/download/index.aspx
    echo.
    pause
    exit /b 1
)
echo  [OK] NVIDIA GPU detected:
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo.

:: ============================================
:: Step 2: Check Python
:: ============================================
echo [2/7] Checking Python...
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo  [ERROR] Python not found!
    echo  Please install Python 3.10, 3.11, or 3.12 from:
    echo  https://www.python.org/downloads/
    echo  Make sure to check "Add Python to PATH" during installation.
    echo.
    pause
    exit /b 1
)
python -c "import sys; sys.exit(0 if sys.version_info < (3, 13) else 1)"
if %errorlevel% neq 0 (
    echo  [ERROR] Your Python version is too new!
    echo  PyTorch currently only supports up to Python 3.12.
    echo  You are using:
    python --version
    echo  Please uninstall your current Python and install Python 3.12.
    echo.
    pause
    exit /b 1
)
echo  [OK] Python found:
python --version
echo.

:: ============================================
:: Step 3: Check Node.js
:: ============================================
echo [3/7] Checking Node.js...
node --version >nul 2>&1
if %errorlevel% neq 0 (
    echo  [ERROR] Node.js not found!
    echo  Please install Node.js 18+ from:
    echo  https://nodejs.org/
    echo.
    pause
    exit /b 1
)
echo  [OK] Node.js found:
node --version
echo.

:: ============================================
:: Step 4: Create Python Virtual Environment
:: ============================================
echo [4/7] Setting up Python virtual environment...
cd /d "%~dp0backend"
if not exist "venv" (
    python -m venv venv
    echo  [OK] Virtual environment created
) else (
    echo  [OK] Virtual environment already exists
)
echo.

:: ============================================
:: Step 5: Install Python Dependencies
:: ============================================
echo [5/7] Installing Python dependencies...
echo  This may take 10-30 minutes depending on your internet speed.
echo  Installing PyTorch with CUDA...
call venv\Scripts\activate.bat

pip install --upgrade pip >nul 2>&1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
if %errorlevel% neq 0 (
    echo  [WARNING] CUDA 12.4 PyTorch installation failed.
    echo  Trying CUDA 12.1...
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
    if %errorlevel% neq 0 (
        echo  [WARNING] CUDA 12.1 PyTorch installation failed.
        echo  Trying CUDA 11.8...
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
    )
)

echo.
echo  Installing remaining dependencies...
pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo  [ERROR] Failed to install some dependencies.
    echo  Please check the error messages above.
    pause
    exit /b 1
)
echo  [OK] Python dependencies installed
echo.

:: ============================================
:: Step 6: Install xFormers
:: ============================================
echo [6/7] Installing xFormers for memory optimization...
pip install xformers --index-url https://download.pytorch.org/whl/cu124 >nul 2>&1
if %errorlevel% neq 0 (
    echo  [WARNING] xFormers installation failed. This is optional.
    echo  The app will still work but may use more VRAM.
) else (
    echo  [OK] xFormers installed
)
echo.

:: ============================================
:: Step 7: Install Frontend Dependencies
:: ============================================
echo [7/7] Installing frontend dependencies...
cd /d "%~dp0frontend"
call npm install
if %errorlevel% neq 0 (
    echo  [ERROR] Failed to install frontend dependencies.
    pause
    exit /b 1
)
echo  [OK] Frontend dependencies installed
echo.

:: ============================================
:: Create output directories
:: ============================================
cd /d "%~dp0"
if not exist "outputs\txt2img" mkdir "outputs\txt2img"
if not exist "outputs\img2img" mkdir "outputs\img2img"
if not exist "outputs\enhanced" mkdir "outputs\enhanced"
if not exist "outputs\workflows" mkdir "outputs\workflows"
if not exist "ai_models\checkpoints" mkdir "ai_models\checkpoints"
if not exist "ai_models\loras" mkdir "ai_models\loras"
if not exist "ai_models\vaes" mkdir "ai_models\vaes"
if not exist "ai_models\controlnet" mkdir "ai_models\controlnet"
if not exist "ai_models\embeddings" mkdir "ai_models\embeddings"
if not exist "ai_models\enhancement" mkdir "ai_models\enhancement"

:: ============================================
:: Done
:: ============================================
echo.
echo  ============================================
echo   ⚡ Setup Complete!
echo  ============================================
echo.
echo  To start Anti Gravity, run:
echo    start.bat
echo.
echo  Or manually:
echo    Terminal 1: cd backend ^&^& venv\Scripts\activate ^&^& python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
echo    Terminal 2: cd frontend ^&^& npm run dev
echo.
echo  Then open http://localhost:4000 in your browser.
echo.
echo  First time? Use the Model Manager to download
echo  an AI model (recommended: SDXL Lightning or
echo  Realistic Vision v5.1).
echo.
pause
