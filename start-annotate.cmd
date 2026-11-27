@echo off
rem Open the standalone annotation GUI from Explorer using the auto-detected Python environment.
rem Override with:  set "ANNOTATOR_PYTHON=C:\path\to\python.exe"
rem Usage:   start-annotate.cmd  PATH_TO_PROJECT_OR_CONFIG  [extra annotator gui options]
rem Example: start-annotate.cmd path\to\images --model qwen2.5-vl-7b-instruct
setlocal
cd /d "%~dp0"
set "STUDIO_PY="
if defined ANNOTATOR_PYTHON if exist "%ANNOTATOR_PYTHON%" set "STUDIO_PY=%ANNOTATOR_PYTHON%"
if not defined STUDIO_PY if defined QWARF_PYTHON if exist "%QWARF_PYTHON%" set "STUDIO_PY=%QWARF_PYTHON%"
if not defined STUDIO_PY if exist "%~dp0.venv\Scripts\python.exe" set "STUDIO_PY=%~dp0.venv\Scripts\python.exe"
if not defined STUDIO_PY (
  python -c "import sys; sys.exit(0 if sys.version_info >= (3,11) else 2)" >nul 2>&1
  if not errorlevel 1 set "STUDIO_PY=python"
)
if not defined STUDIO_PY (
  echo Python 3.11+ was not found. Run setup-studio.cmd first, or set ANNOTATOR_PYTHON.
  pause
  exit /b 2
)
if "%~1"=="" (
  echo Usage: start-annotate.cmd PATH_TO_PROJECT_OR_CONFIG [options]
  echo    e.g. start-annotate.cmd path\to\images --model qwen2.5-vl-7b-instruct
  echo    interpreter: "%STUDIO_PY%"
  echo.
  "%STUDIO_PY%" annotate.py --help
  pause
  exit /b
)
"%STUDIO_PY%" annotate.py gui %*
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" pause
exit /b %RESULT%
