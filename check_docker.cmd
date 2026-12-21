@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
python -m scripts.docker_check
if errorlevel 1 (
  echo Docker check failed. See the error above.
  pause
  exit /b 1
)
echo Done. Result saved in artifacts\docker.json
pause
