@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Субтитры EN-RU

set PY=python
py -3.12 -c "" >nul 2>nul && set PY=py -3.12
py -3.11 -c "" >nul 2>nul && set PY=py -3.11

if not exist ".venv\Scripts\python.exe" (
  echo Первый запуск: создаю окружение Python...
  %PY% -m venv .venv || (echo Не найден Python. Установите Python 3.11 с python.org, отметьте "Add to PATH". & pause & exit /b 1)
)

if not exist ".venv\installed.ok" (
  echo Устанавливаю компоненты, это займёт несколько минут...
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt || (echo Ошибка установки. & pause & exit /b 1)
  echo ok> ".venv\installed.ok"
)

echo Запускаю субтитры. Это окно можно свернуть, но не закрывать.
".venv\Scripts\python.exe" subtitles.py %*
if errorlevel 1 pause
