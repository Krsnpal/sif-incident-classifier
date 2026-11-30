@echo off
echo Starting SIF Precursor Detector Dashboard...
cd /d "%~dp0"
call .venv\Scripts\activate.bat
start "" "http://localhost:8501"
python -m streamlit run app/main.py --server.port=8501
pause
