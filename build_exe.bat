@echo off
REM Builds a standalone PhotoScan.exe (no Python needed on the PC that runs it).
cd /d "%~dp0"
if not exist .venv call "Start PhotoScan.bat"
.venv\Scripts\python -m pip install pyinstaller
.venv\Scripts\pyinstaller --noconfirm --windowed --name PhotoScan app.py
echo.
echo Done: dist\PhotoScan\PhotoScan.exe
pause
