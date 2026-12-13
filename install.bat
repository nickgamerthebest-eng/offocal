@echo off
echo Instalando Offocal...
echo.
REM Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo Python não encontrado! Instale Python 3.8 ou superior.
    pause
    exit /b 1
)

REM Install dependencies
echo Instalando dependencias...
pip install -r requirements.txt

echo.
echo Instalacao concluida!
echo Para usar: python offocal.py
pause
