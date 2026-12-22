@echo off
chcp 65001 >nul
setlocal
title FaceID 本地可视化服务
cd /d "%~dp0.."
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHON_BIN="
if defined FACEID_PYTHON if exist "%FACEID_PYTHON%" set "PYTHON_BIN=%FACEID_PYTHON%"
if not defined PYTHON_BIN if exist ".venv\Scripts\python.exe" set "PYTHON_BIN=.venv\Scripts\python.exe"
if not defined PYTHON_BIN if exist ".venv\python.exe" set "PYTHON_BIN=.venv\python.exe"
if not defined PYTHON_BIN if exist "D:\anaconda3\envs\faceid311\python.exe" set "PYTHON_BIN=D:\anaconda3\envs\faceid311\python.exe"
if defined PYTHON_BIN goto run_quoted
where py >nul 2>nul
if not errorlevel 1 goto run_py
where python >nul 2>nul
if not errorlevel 1 goto run_python
echo 未找到可用的 Python 3 解释器。请安装 Python，或设置 FACEID_PYTHON 指向项目原有解释器。
pause
exit /b 1

:run_quoted
"%PYTHON_BIN%" -B "HTML\server.py" %*
set "EXIT_CODE=%ERRORLEVEL%"
goto done

:run_py
py -3 -B "HTML\server.py" %*
set "EXIT_CODE=%ERRORLEVEL%"
goto done

:run_python
python -B "HTML\server.py" %*
set "EXIT_CODE=%ERRORLEVEL%"

:done
if not "%EXIT_CODE%"=="0" pause
exit /b %EXIT_CODE%
