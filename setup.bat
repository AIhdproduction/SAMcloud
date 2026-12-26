@echo off
rem SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
setlocal
cd /d "%~dp0"

echo === SAMcloud setup ===
echo.

where colmap >nul 2>nul
if %errorlevel% neq 0 (
    if not exist "colmap\COLMAP.bat" (
        echo COLMAP was not found.
        echo.
        echo Download the current Windows CUDA release from:
        echo   https://github.com/colmap/colmap/releases
        echo Extract the ZIP so this file exists:
        echo   %~dp0colmap\COLMAP.bat
        echo Or install COLMAP elsewhere and add it to PATH.
        echo.
        pause
        exit /b 1
    )
)
echo COLMAP found.

where py >nul 2>nul
if %errorlevel% neq 0 (
    echo Python Launcher was not found. Install Python 3.13 and try again.
    pause
    exit /b 1
)

set "PYTHON_CMD=py -3.13"
%PYTHON_CMD% -c "import sys; assert (3,10) <= sys.version_info[:2] < (3,14)" >nul 2>nul
if %errorlevel% neq 0 (
    echo Python 3.13 was not found. Install Python 3.13 and try again.
    pause
    exit /b 1
)

if not exist "venv" (
    echo Creating virtual environment...
    %PYTHON_CMD% -m venv venv
) else (
    venv\Scripts\python.exe -c "import sys; assert (3,10) <= sys.version_info[:2] < (3,14)" >nul 2>nul
    if %errorlevel% neq 0 (
        echo The existing venv uses an incompatible Python version.
        echo Remove the venv folder and run setup.bat again.
        pause
        exit /b 1
    )
)

if not exist "models" mkdir models

echo Installing dependencies...
set "PIP_DEFAULT_TIMEOUT=300"
set "PIP_RETRIES=10"
venv\Scripts\python.exe -m pip install --upgrade pip
venv\Scripts\python.exe -m pip install -r requirements.txt

echo Installing the indoor depth model MoGe-2 (MIT licence; needs git, weights 1.3 GB)...
venv\Scripts\python.exe -m pip install --no-deps -r requirements-moge.txt
if %errorlevel% neq 0 echo WARNING: The MoGe-2 package could not be installed. Indoor runs continue without a depth model.
if not exist "models\moge2\vitl-normal\model.pt" (
    venv\Scripts\python.exe -c "from huggingface_hub import hf_hub_download; hf_hub_download('Ruicheng/moge-2-vitl-normal', 'model.pt', revision='cb0e8bbd6b1e243589717c78e750b1ba4c093acf', local_dir='models/moge2/vitl-normal')"
    if errorlevel 1 echo WARNING: The MoGe-2 weights could not be downloaded. Indoor runs continue without a depth model.
)

echo Ensuring the Swiss LN02 height grid is available...
venv\Scripts\python.exe -m pyproj sync --system-directory --file ch_swisstopo_chgeo2004_ETRS89_LN02.tif
if %errorlevel% neq 0 (
    echo WARNING: The Swiss LN02 height grid could not be downloaded.
    echo LV95 exports require ch_swisstopo_chgeo2004_ETRS89_LN02.tif and will fail until it is installed.
)

echo.
echo SAM3 weights are access-gated and are not downloaded automatically.
echo Request access at https://huggingface.co/facebook/sam3, download sam3.pt,
echo and place it in models\sam3.pt before running classification.
echo.
echo Optional component: TRELLIS (indoor furniture helper of the AI review).
echo   Needs WSL2 and an NVIDIA GPU, about 40 GB on the data drive, and a Hugging Face account
echo   for the gated DINOv3 image encoder. SAMcloud works fully without it.
choice /c YN /n /m "Install the TRELLIS helper now? [Y/N] "
if errorlevel 2 goto after_trellis
venv\Scripts\python.exe tools\trellis\setup_trellis.py
if %errorlevel% equ 2 echo WSL2 is missing: see the message above, restart and run setup.bat again.
if %errorlevel% equ 3 echo DINOv3 access is missing: see the message above.
:after_trellis

echo.
echo Optional component: splat trainer gsplat (photo-like 3D view). Needs an NVIDIA GPU and Python 3.10, about 3 GB.
choice /c YN /n /t 15 /d N /m "Install the splat trainer now? [Y/N] "
if not "%errorlevel%"=="1" goto after_gsplat
call setup_gsplat.bat
:after_gsplat

echo.
choice /c YN /n /t 15 /d N /m "Install local AI (Strata)? [Y/N] "
if not "%errorlevel%"=="1" goto after_strata
echo Strata is a local AI server. Get the official release from the Strata project page and install it
echo to D:\Strata (or %%LOCALAPPDATA%%\Strata^). Start it on a free local port, then choose the provider
echo "Other" in the SAMcloud settings and enter its local URL.
:after_strata
echo Setup complete. Run start.bat to open SAMcloud.
pause
