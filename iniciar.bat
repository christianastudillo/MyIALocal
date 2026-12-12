@echo off
cd /d "%~dp0"
echo Limpiando instancia previa en puerto 8000 si existe...
powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }"
echo Iniciando Nathaly en http://127.0.0.1:8000 ...
start "" http://127.0.0.1:8000
".venv\Scripts\python.exe" -m mi_ia_local.cli serve
pause
