#!/usr/bin/env bash
# Edge Patient Monitor — One-shot setup & run
# Tharun Kumar V (1GA22AI055)
set -e
cd "$(dirname "$0")"

echo ""
echo "=================================================="
echo "  Edge Patient Monitor  |  Tharun Kumar V"
echo "  1GA22AI055  |  On-device Anomaly Detection"
echo "=================================================="
echo ""

if [ ! -d ".venv" ]; then
  echo "Creating virtual environment..."
  python3 -m venv .venv
fi
source .venv/bin/activate

echo "Installing dependencies (sklearn, streamlit - no TF)..."
pip install -q --upgrade pip
pip install -q scikit-learn pandas numpy joblib streamlit

echo "Generating synthetic vitals data..."
python data/generate_data.py

echo "Training Isolation Forest model..."
python models/train.py

echo ""
echo "Setup complete! Launching dashboard at http://localhost:8501"
echo ""
streamlit run app.py --server.port 8501 --server.headless true
