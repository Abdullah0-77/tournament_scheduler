@echo off
setlocal
cd /d "%~dp0"

if exist ".runtime\python.exe" (
    ".runtime\python.exe" main.py
    exit /b
)

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" main.py
    exit /b
)

echo Python environment not found. Run setup.bat first.
exit /b 1
