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
echo Running the first real-data pilot. Missing files are not silently downloaded.
"%PILOT_PY%" -m openbmi_pilot run --config configs/quick_real.yaml
if errorlevel 1 goto failed
"%PILOT_PY%" -m openbmi_pilot report --config configs/quick_real.yaml
if errorlevel 1 goto failed
echo Open results\quick_real\diagnostic_report.html in your browser.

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
