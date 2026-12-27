@echo off
rem SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
rem Sets up the splat trainer (gsplat, Apache-2.0) in an environment of its own; the main venv stays unchanged.
setlocal
cd /d "%~dp0"

py -3.10 -c "import struct; assert struct.calcsize('P') == 8" >nul 2>nul
if errorlevel 1 (
    echo Python 3.10 ^(64-bit^) was not found. The Windows build of gsplat needs exactly this version.
    echo Install it from https://www.python.org/downloads/ next to your other Python and try again.
    pause
    exit /b 1
)

echo Installing the splat trainer to tools\gsplat, about 3 GB to download...
if not exist "tools\gsplat\.venv\Scripts\python.exe" py -3.10 -m venv "tools\gsplat\.venv"
if errorlevel 1 goto failed
"tools\gsplat\.venv\Scripts\python.exe" -m pip install --timeout 300 --retries 10 -r requirements-gsplat.txt
if errorlevel 1 goto failed
rem SAMcloud remembers a failed test drawing; after this setup it has to test again
if exist "projects\.samcloud_splat_check.json" del /q "projects\.samcloud_splat_check.json"
echo Checking that it can draw...
"tools\gsplat\.venv\Scripts\python.exe" -c "import torch; assert torch.cuda.is_available(), 'PyTorch found no NVIDIA graphics card'; from samcloud.splat.gsplat_trainer import check; check()"
if errorlevel 1 goto failed
echo The splat trainer is ready.
pause
exit /b 0

:failed
echo The splat trainer could not be set up, see the message above. SAMcloud works without it.
pause
exit /b 1
