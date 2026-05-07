@echo off
cd /d C:\Users\chaur\OneDrive\Desktop\fake new detector
pip install fastapi uvicorn scikit-learn joblib nltk pandas numpy python-multipart pydantic regex
start "" "frontend\index.html"
uvicorn app.main:app --reload