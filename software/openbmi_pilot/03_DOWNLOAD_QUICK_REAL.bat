@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set OMP_NUM_THREADS=2
set OPENBLAS_NUM_THREADS=2
set MKL_NUM_THREADS=2
set NUMEXPR_NUM_THREADS=2
set "PILOT_PY=%CD%\.venv\Scripts\python.exe"
if not exist "%PILOT_PY%" (
  echo ERROR: Run 01_SETUP_WINDOWS.bat first.
  pause
  exit /b 1
)
echo Preparing the first REAL-data check: 4 participants, session 1, all three tasks.
echo Original MAT files can be large. Check the selected data drive has ample space.
"%PILOT_PY%" -m openbmi_pilot plan --config configs/quick_real.yaml
if errorlevel 1 goto failed
"%PILOT_PY%" -m openbmi_pilot download --config configs/quick_real.yaml
if errorlevel 1 goto failed
echo Next run 04_RUN_QUICK_REAL.bat.

echo.
echo COMPLETE.
pause
exit /b 0
:failed
echo.
echo FAILED. Read the error above. Existing downloads and completed folds are retained.
echo See README.md for recovery and results-bundle instructions.
pause
exit /b 1
