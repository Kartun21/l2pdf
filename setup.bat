@echo off
chcp 866 >nul
cd /d "%~dp0"

echo ==========================================
echo   Установка lecture2pdf
echo ==========================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo ОШИБКА: Python не найден в PATH.
    echo Установите Python 3.8+ с https://www.python.org/downloads/
    echo ВАЖНО: отметьте галочку "Add Python to PATH".
    echo.
    pause
    exit /b 1
)

echo Python:
python --version
echo.

echo [1/2] Создаю виртуальное окружение (venv)...
if exist "venv\Scripts\python.exe" (
    echo     venv уже существует, пропускаю.
) else (
    python -m venv venv
    if errorlevel 1 (
        echo.
        echo ОШИБКА: не удалось создать venv.
        pause
        exit /b 1
    )
)

echo.
echo [2/2] Устанавливаю библиотеки (1-2 минуты)...
venv\Scripts\python -m pip install --upgrade pip --quiet
venv\Scripts\pip install -r requirements.txt --quiet
if errorlevel 1 (
    echo.
    echo ОШИБКА: не удалось установить библиотеки.
    echo Попробуйте запустить setup.bat ещё раз.
    pause
    exit /b 1
)
echo     Готово.

echo.
echo ==========================================
echo   Установка завершена!
echo ==========================================
echo.
echo Теперь запускайте run.bat
echo.
pause
