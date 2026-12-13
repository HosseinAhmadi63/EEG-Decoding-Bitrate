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
echo Running the complete pilot. Default parallelism is two fold workers.
echo To use less RAM, see the --jobs 1 command in START_HERE.txt.
"%PILOT_PY%" -m openbmi_pilot run --config configs/pilot.yaml
if errorlevel 1 goto failed
"%PILOT_PY%" -m openbmi_pilot report --config configs/pilot.yaml
if errorlevel 1 goto failed
echo Open results\pilot\diagnostic_report.html. Then run 07_PACKAGE_RESULTS.bat.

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
