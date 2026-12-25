@echo off
rem Windows için tek dosya uygulama: python -m pip install pyinstaller
pyinstaller --noconfirm --onefile --windowed --name NotaOku --paths . --add-data "models;models" --add-data "app\fonts;app\fonts" app\__main__.py
echo Cikti: dist\NotaOku.exe
