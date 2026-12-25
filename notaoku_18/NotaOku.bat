@echo off
rem Windows: bu dosyaya çift tıkla -> NotaOku masaüstü uygulaması açılır.
chcp 65001 >nul
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (
  py -3 NotaOku.py %*
) else (
  python NotaOku.py %*
)
if errorlevel 1 pause
