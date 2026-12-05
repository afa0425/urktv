@echo off
rem Double-click to start or continue the song factory (pipeline\aisongs\factory.py).
rem Safe to close at any time; the next start carries on. Kept ASCII-only: cmd misreads UTF-8 lines.
chcp 65001 >nul
setlocal
title URKTV song factory
set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"
set "PATH=C:\Users\AFA\urktv-work\tools\ffmpeg\bin;%PATH%"
if not exist "C:\Users\AFA\urktv-work\logs" mkdir "C:\Users\AFA\urktv-work\logs"
"C:\Users\AFA\urktv-work\venv-eval\Scripts\python.exe" "%~dp0pipeline\aisongs\factory.py" --hello --log "C:\Users\AFA\urktv-work\logs\factory.log" %*
pause >nul
