@echo off
setlocal
cd /d "%~dp0"
rem Creates an isolated app environment; does not change Conda base or download models.
if exist ".venv\Scripts\python.exe" goto install
if defined ANNOTATOR_PYTHON (
  "%ANNOTATOR_PYTHON%" -c "import sys; sys.exit(0 if sys.version_info >= (3,11) else 2)"
  if errorlevel 1 goto missing_python
  "%ANNOTATOR_PYTHON%" -m venv .venv
  if errorlevel 1 goto failed
  goto install
)
python -c "import sys; sys.exit(0 if sys.version_info >= (3,11) else 2)" >nul 2>&1
if not errorlevel 1 (
  python -m venv .venv
  if errorlevel 1 goto failed
  goto install
)
py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3,11) else 2)" >nul 2>&1
if errorlevel 1 goto missing_python
py -3 -m venv .venv
if errorlevel 1 goto failed
:install
".venv\Scripts\python.exe" -c "import sys; sys.exit(0 if sys.version_info >= (3,11) else 2)"
if errorlevel 1 goto failed
rem Also repairs pip if an earlier venv creation was interrupted.
".venv\Scripts\python.exe" -m ensurepip --upgrade
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install -e .
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m annotator.launcher --check
if errorlevel 1 goto failed
echo.
echo Checking GPU and PyTorch/Transformers availability...
".venv\Scripts\python.exe" -m annotator.runtime --check-pytorch --state-dir ".studio"
if errorlevel 3 (
  echo.
  set /p "INSTALL_PT=Install the auto-detected PyTorch + Transformers build into .venv now? [y/N]: "
  if /i "%INSTALL_PT%"=="y" (
    ".venv\Scripts\python.exe" -m annotator.runtime --check-pytorch --install --state-dir ".studio"
    if errorlevel 1 echo Note: You can also configure or install PyTorch later inside Models ^& downloads.
  ) else (
    echo Skipping PyTorch install. You can install or point to an existing Python environment later in Models ^& downloads.
  )
)
echo.
echo Setup complete. Double-click start-studio.cmd to open the application.
echo Model weights and local runtimes can also be managed inside Models ^& downloads.
pause
exit /b 0
:missing_python
echo Python 3.11+ was not found. Install Python with Tcl/Tk or Miniconda first.
echo See INSTALL.md for the Conda alternative.
pause
exit /b 2
:failed
echo Setup did not complete. Read the error above; rerunning this script is safe.
pause
exit /b 1
