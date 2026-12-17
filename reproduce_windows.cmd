@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
where py >nul 2>&1
if errorlevel 1 (set "PY=python") else (set "PY=py -3")
%PY% -B -c "import numpy" >nul 2>&1
if errorlevel 1 (
  echo Install NumPy first with %PY% -m pip install -r requirements.txt
  pause
  exit /b 1
) else (
  %PY% -B rerun.py replay
)
if errorlevel 1 (
  echo Failed. Check the message above.
  pause
  exit /b 1
)
echo Tables 1-8 are in runs\replay. The original data are in reference.
pause
