@echo off
REM One run of the crypto trend PAPER bot. Safe to repeat: it trades at most once per UTC day.
REM Without the crypto paper keys in .env it only records its signal. Setup: docs\CRYPTO-BOT.md
cd /d "%~dp0.."
if not exist "var\logs" mkdir "var\logs"
.venv\Scripts\python.exe -m quantlab.cli crypto-bot run >> var\logs\crypto-bot.log 2>&1
set RC=%ERRORLEVEL%
if not "%1"=="quiet" type var\crypto_bot\journal.jsonl
exit /b %RC%
