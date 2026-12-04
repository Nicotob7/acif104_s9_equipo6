@echo off
setlocal
cd /d "%~dp0"
set LOG=%~dp0log_fase3.txt
echo === INICIO %DATE% %TIME% > "%LOG%"

set PY=
py -3 --version >nul 2>&1 && set PY=py -3
if "%PY%"=="" (python --version >nul 2>&1 && set PY=python)
if "%PY%"=="" (
  echo No se encontro Python en el PATH. & pause & exit /b 1
)

if not exist venv (
  echo Creando entorno virtual, esto toma un momento...
  %PY% -m venv venv >> "%LOG%" 2>&1
)
call venv\Scripts\activate.bat

echo Instalando dependencias (la primera vez descarga alrededor de 500 MB)...
python -m pip install --disable-pip-version-check -q --upgrade pip >> "%LOG%" 2>&1
python -m pip install --disable-pip-version-check -r requirements.txt >> "%LOG%" 2>&1
echo PIP_FIN=%ERRORLEVEL% >> "%LOG%"

if not exist data\oc_salud_2026_08.csv (
  echo.
  echo FALTA EL DATASET: copie oc_salud_2026_08.csv dentro de la carpeta data\
  echo.
  pause
  exit /b 1
)

echo.
echo Refinamiento y optimizacion del modelo, puede tardar varios minutos...
python src\refinamiento.py >> "%LOG%" 2>&1
echo REFINAMIENTO_FIN=%ERRORLEVEL% >> "%LOG%"
echo === TERMINO %DATE% %TIME% >> "%LOG%"

echo.
echo ==========================================================
echo  Listo. Revise resultados\figuras y resultados\tablas
echo  El detalle quedo en log_fase3.txt
echo ==========================================================
echo.
pause
