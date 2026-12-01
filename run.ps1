# Quick-Start Launcher for Eye Disease Detection System (Windows PowerShell)

param(
    [string]$Mode = "menu"
)

$baseDir = $PSScriptRoot

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "  Eye Disease Detection System - Multi-Class AI Screening" -ForegroundColor White
Write-Host "==========================================================" -ForegroundColor Cyan

function Start-Backend {
    Write-Host "[1/2] Starting FastAPI Backend on http://localhost:8000..." -ForegroundColor Green
    Set-Location "$baseDir"
    Start-Process -FilePath "powershell.exe" -ArgumentList "-NoExit", "-Command", "cd '$baseDir'; .\.venv\Scripts\Activate.ps1; python backend/main.py"
}

function Start-Frontend {
    Write-Host "[2/2] Starting Vite React Frontend on http://localhost:3000..." -ForegroundColor Green
    Set-Location "$baseDir\frontend"
    Start-Process -FilePath "powershell.exe" -ArgumentList "-NoExit", "-Command", "cd '$baseDir\frontend'; npm run dev"
}

function Start-Streamlit {
    Write-Host "Starting Streamlit UI on http://localhost:8501..." -ForegroundColor Green
    Set-Location "$baseDir"
    & "$baseDir\.venv\Scripts\python.exe" -m streamlit run app_streamlit.py
}

function Run-Tests {
    Write-Host "Running Backend API Unit Tests..." -ForegroundColor Yellow
    Set-Location "$baseDir"
    & "$baseDir\.venv\Scripts\python.exe" backend/test_api.py
}

if ($Mode -eq "all") {
    Start-Backend
    Start-Sleep -Seconds 2
    Start-Frontend
    Write-Host "`nAll services launched! Access UI at http://localhost:3000" -ForegroundColor Cyan
} elseif ($Mode -eq "streamlit") {
    Start-Streamlit
} elseif ($Mode -eq "test") {
    Run-Tests
} else {
    Write-Host "Select an option to run:" -ForegroundColor Yellow
    Write-Host "  1) Launch Full Stack (FastAPI Backend + Vite React Frontend)"
    Write-Host "  2) Launch Zero-NPM Streamlit UI (Pure Python)"
    Write-Host "  3) Run Backend API Tests"
    Write-Host "  4) Exit"
    
    $choice = Read-Host "`nEnter your choice (1-4)"
    switch ($choice) {
        "1" {
            Start-Backend
            Start-Sleep -Seconds 2
            Start-Frontend
            Write-Host "`nAll services launched! Access UI at http://localhost:3000" -ForegroundColor Cyan
        }
        "2" {
            Start-Streamlit
        }
        "3" {
            Run-Tests
        }
        default {
            Write-Host "Exiting." -ForegroundColor Gray
        }
    }
}
