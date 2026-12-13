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
echo Preparing the complete pilot: 10 participants, both days, all three tasks.
echo Original files already downloaded for the quick check are reused.
"%PILOT_PY%" -m openbmi_pilot plan --config configs/pilot.yaml
if errorlevel 1 goto failed
"%PILOT_PY%" -m openbmi_pilot download --config configs/pilot.yaml
if errorlevel 1 goto failed
echo Next run 06_RUN_PILOT.bat.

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
