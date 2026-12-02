@echo off
chcp 866 >nul
cd /d "%~dp0"

echo ==========================================
echo   lecture2pdf - лекция в PDF
echo ==========================================
echo.

REM Проверка venv
if not exist "venv\Scripts\python.exe" (
    echo Виртуальное окружение не найдено.
    echo Сначала запустите setup.bat для установки.
    echo.
    pause
    exit /b 1
)

REM Получаем путь к видео (аргумент или ручной ввод)
set "VIDEO=%~1"
if "%VIDEO%"=="" (
    echo Перетащите видеофайл в это окно или введите полный путь:
    set /p "VIDEO="
)
set "VIDEO=%VIDEO:"=%"
if "%VIDEO%"=="" (
    echo Путь не указан.
    echo.
    pause
    exit /b 1
)
if not exist "%VIDEO%" (
    echo Файл не найден: %VIDEO%
    echo.
    pause
    exit /b 1
)

echo.
echo ==========================================
echo   ШАГ 1 из 2: Выбор области веб-камеры
echo ==========================================
echo.
echo Откроется окно с кадром из видео.
echo Выделите мышкой прямоугольник вокруг веб-камеры преподавателя.
echo.
echo   Enter / Пробел  - подтвердить
echo   A / D           - предыдущий / следующий кадр
echo   R               - сбросить выделение
echo   Esc             - отмена (использовать автодетект)
echo.

set "WEBCAM="
for /f "delims=" %%i in ('venv\Scripts\python pick_webcam.py "%VIDEO%" --quiet 2^>nul') do (
    if not defined WEBCAM set "WEBCAM=%%i"
)

echo.
echo ==========================================
echo   ШАГ 2 из 2: Конвертация в PDF
echo ==========================================
echo.

if "%WEBCAM%"=="" (
    echo Координаты не получены - автодетект веб-камеры.
    echo.
    venv\Scripts\python lecture2pdf.py "%VIDEO%"
) else (
    echo Веб-камера: %WEBCAM%
    echo.
    venv\Scripts\python lecture2pdf.py "%VIDEO%" --webcam %WEBCAM%
)

echo.
echo ==========================================
if errorlevel 1 (
    echo   ОШИБКА при обработке. Смотрите лог выше.
) else (
    echo   Готово! PDF сохранён рядом с видео.
)
echo ==========================================
echo.
pause
