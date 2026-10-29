@echo off
cd /d "%~dp0"
where ollama >nul 2>nul
if errorlevel 1 (
  echo Ollama was not found on PATH. Install Ollama or start it manually.
  pause
  exit /b 1
)
start "Ollama" /min ollama serve
py -3 server.py
if errorlevel 1 python server.py
pause
