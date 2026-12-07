@echo off
rem start_windows.bat - one double-click start for Windows.
rem
rem What it does, in order:
rem   1. Moves to the folder this file lives in.
rem   2. Warns if the folder path is long (very long paths can break the
rem      Python environment on Windows). If the folder was moved since the
rem      last run it deletes the old .venv so the environment is rebuilt for
rem      the new place (the programs inside .venv remember the folder they
rem      were built in).
rem   3. Finds uv (the tool that installs Python and the packages). If uv is
rem      missing it asks you Y or N and then runs the OFFICIAL uv installer.
rem   4. uv sync --frozen            installs the exact packages in uv.lock.
rem   5. python -m build_eval.check_setup  checks that everything works.
rem   6. python -m jupyterlab orientation.ipynb  opens the first notebook.
rem No key and no account are needed. The course runs offline from recordings.
rem (Set COURSE_SKIP_JUPYTER to any value to stop after step 2; the CI workflow does.)
rem
rem The uv installer command below was checked against
rem https://docs.astral.sh/uv/getting-started/installation/ on 2026-12-07.
rem Re-check it there if the install step ever fails.
rem
rem Line endings must stay CRLF in this file (see .gitattributes).

setlocal EnableExtensions
cd /d "%~dp0"
if errorlevel 1 goto :fail_folder

set "HERE=%~dp0"
set "HERE=%HERE:~0,-1%"
echo Starting AI Build and Eval from: %HERE%

rem Long paths can break the Python environment. 80 characters is the warning line.
if not "%HERE:~80,1%"=="" goto :long_path
goto :check_venv

:long_path
echo.
echo WARNING: this folder path is more than 80 characters long.
echo A long path can cause strange errors on Windows. If setup fails, move this
echo folder to C:\build_eval and run this file again from there. The old .venv
echo folder is rebuilt for the new place automatically. If you start by hand
echo instead, delete the .venv folder first.

:check_venv
rem The programs inside .venv hold the absolute path of the folder they were
rem built in, so a moved folder leaves them broken. .venv\course_folder.txt
rem remembers the folder; when it differs, the environment is rebuilt. Python
rem writes and compares that note (as UTF-8): cmd's echo would store a folder
rem name with an accented letter in the console code page. If the .venv python
rem cannot even start, the answer is also "rebuild".
if not exist ".venv" goto :find_uv
".venv\Scripts\python.exe" scripts\venv_stamp.py check >nul 2>&1
if not errorlevel 1 goto :find_uv
echo.
echo The Python environment (.venv) was built for another folder or by hand,
echo so it is being rebuilt for this one. This takes a minute.
rmdir /s /q ".venv"
if exist ".venv" goto :fail_venv

:find_uv
set "UV="
where uv >nul 2>&1
if not errorlevel 1 set "UV=uv"
if not defined UV if exist "%USERPROFILE%\.local\bin\uv.exe" set "UV=%USERPROFILE%\.local\bin\uv.exe"
if not defined UV if exist "%USERPROFILE%\.cargo\bin\uv.exe" set "UV=%USERPROFILE%\.cargo\bin\uv.exe"
if defined UV goto :have_uv

echo.
echo uv is not installed. uv is the tool that installs Python 3.12 and the
echo packages this course needs. It is safe, free and installs in your user
echo folder (no administrator rights).
set "ANSWER="
set /p "ANSWER=Install uv now from astral.sh? [Y/N] "
if /i not "%ANSWER%"=="Y" goto :declined

rem Official standalone installer for Windows (checked 2026-12-07).
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
if errorlevel 1 goto :fail_install

if exist "%USERPROFILE%\.local\bin\uv.exe" set "UV=%USERPROFILE%\.local\bin\uv.exe"
if not defined UV if exist "%USERPROFILE%\.cargo\bin\uv.exe" set "UV=%USERPROFILE%\.cargo\bin\uv.exe"
if not defined UV goto :fail_install

:have_uv
echo.
"%UV%" --version

echo.
echo Step 1 of 3: installing the course packages. The first run takes a few minutes.
"%UV%" sync --frozen
if errorlevel 1 goto :fail_sync
if not exist ".venv\Scripts\python.exe" goto :stamp_done
".venv\Scripts\python.exe" scripts\venv_stamp.py write
:stamp_done

echo.
echo Step 2 of 3: checking your setup.
"%UV%" run python -m build_eval.check_setup
if errorlevel 1 goto :fail_check

rem CI sets COURSE_SKIP_JUPYTER so a test can run steps 1 and 2 without opening JupyterLab.
if defined COURSE_SKIP_JUPYTER goto :done

echo.
echo Step 3 of 3: opening JupyterLab on orientation.ipynb. Leave this window open
echo while you work. Press Control and C in this window to stop JupyterLab.
"%UV%" run python -m jupyterlab orientation.ipynb
if errorlevel 1 goto :fail_jupyter
goto :done

:fail_folder
echo.
echo ERROR: could not open the folder this file is in. Move the course folder to
echo C:\build_eval and try again.
goto :fail

:declined
echo.
echo uv was not installed, so setup stopped. Install it from
echo https://docs.astral.sh/uv/getting-started/installation/ and run this file again.
goto :fail

:fail_install
echo.
echo ERROR: the uv install did not finish. Close this window, open a new one and
echo run this file again, or follow
echo https://docs.astral.sh/uv/getting-started/installation/
goto :fail

:fail_sync
echo.
echo ERROR: uv sync failed. Read the message above. If it mentions a network
echo error, check your internet connection. If it mentions a long path, move this
echo folder to C:\build_eval. Then run this file again (it rebuilds .venv itself).
goto :fail

:fail_venv
echo.
echo ERROR: could not delete the old .venv folder. Close JupyterLab and any
echo other window that uses this folder, delete the .venv folder yourself and
echo run this file again.
goto :fail

:fail_check
echo.
echo ERROR: the setup check found a problem. Read the message above, fix it and
echo run this file again.
goto :fail

:fail_jupyter
echo.
echo ERROR: JupyterLab stopped with an error. Read the message above.
goto :fail

:fail
echo.
pause
endlocal
exit /b 1

:done
endlocal
exit /b 0
