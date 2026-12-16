@echo off
rem Double-click to start Research Intelligence and open it in your browser.
rem Close this window (or press Ctrl+C) to stop it.
cd /d "%~dp0"

if not exist "venv\Scripts\python.exe" (
    echo Setting up for the first time. This takes a few minutes...
    py -m venv venv || goto :error
    venv\Scripts\python.exe -m pip install -r requirements.txt || goto :error
)
if not exist ".env" (
    copy .env.example .env >nul
    echo Created .env - open it, set GROQ_API_KEY, then run start.bat again.
    notepad .env
    exit /b 1
)

rem Use port 8000 unless another program (another project's server, say) already has it.
for /f %%p in ('venv\Scripts\python.exe scripts\free_port.py') do set PORT=%%p
if not defined PORT set PORT=8000

echo Starting Research Intelligence on http://127.0.0.1:%PORT%/ ... the browser opens when it is ready.
rem Wait for the server in the background, then open the page (set NO_BROWSER=1 to skip).
if not defined NO_BROWSER start "" /b powershell -NoProfile -Command "for ($i=0; $i -lt 120; $i++) { try { Invoke-WebRequest -UseBasicParsing http://127.0.0.1:%PORT%/health | Out-Null; Start-Process 'http://127.0.0.1:%PORT%/'; break } catch { Start-Sleep 1 } }"
venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port %PORT%
exit /b 0

:error
echo Setup failed. See the messages above.
pause
exit /b 1
