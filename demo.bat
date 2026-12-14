@echo off
setlocal
rem One-click start for the NTI chatbot test UI.
rem   demo.bat           start Qdrant, Ollama and the app, then open the browser
rem   demo.bat rebuild   also rebuild the Qdrant index first (first run on a new machine)
cd /d "%~dp0"

echo [1/4] Checking Docker...
docker info >nul 2>&1
if errorlevel 1 (
  echo Docker is not running. Start Docker Desktop, then run demo.bat again.
  pause
  exit /b 1
)
docker compose up -d qdrant
if errorlevel 1 (
  echo Could not start Qdrant.
  pause
  exit /b 1
)

echo [2/4] Checking the LLM...
set USE_GROQ=
if exist .env findstr /r /b /c:"GROQ_API_KEY=[^ ]" .env >nul 2>&1 && set USE_GROQ=1
if defined USE_GROQ (
  echo Groq key found in .env, using Groq. Ollama is not needed.
) else (
  ollama list >nul 2>&1
  if errorlevel 1 (
    echo No Groq key in .env. Starting Ollama...
    start "Ollama" /min ollama serve
    timeout /t 5 /nobreak >nul
  )
  ollama list | findstr /i "gemma3-gpu" >nul
  if errorlevel 1 echo WARNING: model gemma3-gpu:latest was not found in "ollama list".
)

echo [3/4] Preparing Python...
cd backend
if exist venv\Scripts\activate.bat (
  call venv\Scripts\activate.bat
) else if exist ..\venv\Scripts\activate.bat (
  call ..\venv\Scripts\activate.bat
) else if exist ..\.venv\Scripts\activate.bat (
  call ..\.venv\Scripts\activate.bat
) else (
  echo No venv found, using the global Python.
)
if not defined DEBUG_UI set DEBUG_UI=1
if not defined EMBEDDING_DEVICE set EMBEDDING_DEVICE=cpu
if not defined LLM_MODEL set LLM_MODEL=gemma3-gpu:latest

if /i "%~1"=="rebuild" (
  echo Rebuilding the Qdrant index...
  python -m app.retrieval.build_index rebuild
  if errorlevel 1 (
    echo Index rebuild failed.
    pause
    exit /b 1
  )
)

echo [4/4] Starting the app at http://localhost:8000/test
echo The first question takes about 45 seconds while the models load. Close this window to stop.
start "" /b cmd /c "timeout /t 8 /nobreak >nul & start http://localhost:8000/test"
python -m uvicorn app.main:app
pause
