@echo off
cd /d C:\Docs\Prog\git\kandinsky-image-sr
if not exist ".venv\Scripts\python.exe" (
    echo Missing .venv. Install the project dependencies first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" menu_upscale.py
if errorlevel 1 pause
