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
echo Checking imports and the current environment...
"%PILOT_PY%" -m openbmi_pilot doctor
if errorlevel 1 goto failed
echo Running included tests...
"%PILOT_PY%" -m pytest -q
if errorlevel 1 goto failed
echo Running GENERATED signals through the full pipeline. This is not a real EEG result.
"%PILOT_PY%" -m openbmi_pilot demo --config configs/demo.yaml
if errorlevel 1 goto failed
echo Synthetic diagnostic report: results\synthetic_demo\diagnostic_report.html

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
