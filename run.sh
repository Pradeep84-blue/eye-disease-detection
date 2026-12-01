#!/usr/bin/env bash
# Quick-Start Launcher for Eye Disease Detection System (Linux / macOS / WSL)

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=========================================================="
echo "  Eye Disease Detection System - Multi-Class AI Screening"
echo "=========================================================="

echo "Select an option:"
echo "  1) Launch Full Stack (FastAPI Backend + Vite React Frontend)"
echo "  2) Launch Streamlit UI (Pure Python)"
echo "  3) Run Backend API Unit Tests"
echo "  4) Exit"

read -p "Enter choice [1-4]: " choice

case $choice in
  1)
    echo "Starting FastAPI Backend..."
    (cd "$BASE_DIR" && source .venv/bin/activate && python backend/main.py) &
    sleep 2
    echo "Starting Vite Frontend..."
    (cd "$BASE_DIR/frontend" && npm run dev)
    ;;
  2)
    echo "Starting Streamlit UI..."
    cd "$BASE_DIR" && .venv/bin/python -m streamlit run app_streamlit.py
    ;;
  3)
    echo "Running unit tests..."
    cd "$BASE_DIR" && .venv/bin/python backend/test_api.py
    ;;
  *)
    echo "Exiting."
    ;;
esac
