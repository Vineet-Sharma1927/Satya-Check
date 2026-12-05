@echo off
echo [1/3] Starting Satya-Check Backend (Python)...

:: FIX 1: Use quotes "" to handle spaces in "Socital Issue"
:: FIX 2: Install flask-cors automatically if missing
start "Satya Backend" cmd /k "cd /d "D:\Semester 6\Socital Issue\SatyaCheck_Project" && call venv\Scripts\activate && pip install flask-cors && python app.py"

echo [2/3] Waiting 5 seconds for AI to load...
timeout /t 5 /nobreak >nul

echo [3/3] Starting Frontend (Next.js)...
:: FIX 3: Quotes here too
start "Satya Frontend" cmd /k "cd /d "D:\Semester 6\Socital Issue\SatyaCheck_Project\satya-frontend" && npm run dev"

echo [SUCCESS] System is Live! Opening Dashboard...
timeout /t 5 /nobreak >nul
start http://localhost:3000