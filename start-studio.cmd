@echo off
setlocal
cd /d "%~dp0"
rem Explicit interpreter wins; otherwise prefer setup-studio.cmd's local environment.
if defined ANNOTATOR_PYTHON goto launch
if exist "%~dp0.venv\Scripts\python.exe" (
  set "ANNOTATOR_PYTHON=%~dp0.venv\Scripts\python.exe"
  goto launch
)
set "ANNOTATOR_PYTHON=python"
:launch
"%ANNOTATOR_PYTHON%" -c "import sys; print('Launching with: ' + sys.executable)"
if errorlevel 1 goto missing_python
"%ANNOTATOR_PYTHON%" -m annotator.launcher %*
set "STUDIO_RESULT=%ERRORLEVEL%"
if not "%STUDIO_RESULT%"=="0" pause
exit /b %STUDIO_RESULT%
:missing_python
echo Python was not found. Install Python 3.11+ with Tcl/Tk or Miniconda first.
echo Then run setup-studio.cmd, or follow the Conda setup in INSTALL.md.
pause
exit /b 2
