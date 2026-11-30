@echo off
cd /d "%~dp0"
echo ============================================================
echo   Setup Environment - ASL Alphabet Translator
echo   Membuat .venv dan menginstall dependensi ringan...
echo ============================================================
where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python tidak ditemukan! Install Python 3.10+ terlebih dahulu dari https://www.python.org
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Membuat virtual environment .venv ...
    python -m venv .venv
)

echo [2/3] Upgrade pip ...
".venv\Scripts\python.exe" -m pip install --upgrade pip

echo [3/3] Menginstall paket dari requirements.txt ...
".venv\Scripts\python.exe" -m pip install -r requirements.txt

echo.
echo ============================================================
echo   SETUP SELESAI!
echo   Sekarang klik 2x run_webcam.bat atau run_web.bat untuk mulai.
echo ============================================================
pause
