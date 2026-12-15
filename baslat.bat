@echo off
rem FDM arayuzunu tek tikla acar. Cift tikla ya da masaustune kisayolunu koy.
rem Python ortami sirayla aranir: FDM_VENV ortam degiskeni, C:\venvs\fdm,
rem %USERPROFILE%\venvs\ysa, proje icindeki .venv; hicbiri yoksa sistem Python'u.
chcp 65001 >nul
title FDM Baski Kusur Siniflandirma
cd /d "%~dp0"

set "PY="
for %%V in ("%FDM_VENV%" "C:\venvs\fdm" "%USERPROFILE%\venvs\ysa" "%~dp0.venv") do (
    if not defined PY if exist "%%~V\Scripts\python.exe" set "PY=%%~V\Scripts\python.exe"
)
if not defined PY set "PY=python"

set PYTHONUTF8=1
echo Python: %PY%
echo Arayuz aciliyor; tarayici kendiliginden acilacak. Kapatmak icin bu pencereyi kapat.
echo.
"%PY%" -m streamlit run arayuz/uygulama.py
if errorlevel 1 (
    echo.
    echo Arayuz baslatilamadi. Kurulum rehberinin 4. adimini kontrol et
    echo ^(Python ortami ve "pip install -r requirements.txt"^).
    pause
)
