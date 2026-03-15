#!/bin/bash
cd ~/TeluguShortsAI
source venv/bin/activate

# 🔥 This keeps your Mac awake until you close the app
caffeinate -d &

streamlit run app.py