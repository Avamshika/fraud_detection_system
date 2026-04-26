@echo off
echo Starting PaySim Fraud Detection System...

:: Activate Virtual Environment
if exist .venv\Scripts\activate.bat (
    call .venv\Scripts\activate.bat
) else (
    echo Virtual environment not found! Please ensure .venv exists.
    exit /b 1
)

:: Start FastAPI Server in the background
echo Starting FastAPI Server...
start "FastAPI Server" /B uvicorn api.main:app --host 127.0.0.1 --port 8000

:: Wait for a few seconds to let FastAPI start
timeout /t 5 /nobreak > nul

:: Start Streamlit Dashboard
echo Starting Streamlit Dashboard...
streamlit run dashboard/streamlit_app.py

echo Both servers are now running.
echo API: http://127.0.0.1:8000
echo Dashboard: http://localhost:8501
