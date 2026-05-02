@echo off
cd /d "%~dp0"
echo.
echo ==================================================
echo   Edge Patient Monitor  ^|  Tharun Kumar V
echo   1GA22AI055  ^|  On-device Anomaly Detection
echo ==================================================
echo.

if not exist ".venv" (
    echo Creating virtual environment...
    python -m venv .venv
)

call .venv\Scripts\activate.bat

echo Installing dependencies (sklearn, streamlit - no TensorFlow needed)...
pip install -q scikit-learn pandas numpy joblib streamlit

echo Generating synthetic vitals data...
python data\generate_data.py

echo Training Isolation Forest model...
python models\train.py

echo.
echo Setup complete! Launching dashboard at http://localhost:8501
echo.
streamlit run app.py --server.port 8501
