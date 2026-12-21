@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set OMP_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
set MODEL_VARIANT=candidate
set DORM_HOME=%CD%\.runtime
set DORM_LOG=%CD%\.runtime\requests.jsonl
if not exist ".venv\Scripts\python.exe" (
  python -m venv .venv || goto fail
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip install --disable-pip-version-check -r requirements.txt || goto fail
"%PY%" -m pytest -q || goto fail
"%PY%" -m pipeline all || goto fail
echo Open http://127.0.0.1:8000/docs in a browser. Stop with Ctrl+C.
"%PY%" -m uvicorn app.main:app --no-access-log --host 127.0.0.1 --port 8000
if errorlevel 1 goto fail
exit /b 0
:fail
echo Check Python 3.13, the internet connection and port 8000.
pause
exit /b 1
