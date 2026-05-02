# Edge Patient Monitor
### Remote Patient Monitoring with On-Device Anomaly Detection

**Author:** Tharun Kumar V  |  **USN:** 1GA22AI055  
**Event:** 4-Hour Edge AI Build Challenge  
**Problem:** Remote patient monitoring with on-device anomaly detection

---

## Requirements

- **Python 3.8 to 3.12** (Python 3.13/3.14 NOT supported by streamlit yet)
- No TensorFlow needed — uses **scikit-learn** only

> **If you have Python 3.14 (like you might):** Install Python 3.12 from https://python.org  
> Then use `py -3.12` instead of `python` in the commands below.

---

## Run on Windows (Quick Start)

```bat
:: Double-click this file, OR run in PowerShell:
run_windows.bat
```

Then open **http://localhost:8501** in your browser.

---

## Manual Commands (Windows PowerShell)

```powershell
# Step 1 - Create virtual environment with Python 3.12
py -3.12 -m venv .venv

# Step 2 - Activate it
.venv\Scripts\activate

# Step 3 - Install dependencies (NO TensorFlow!)
pip install scikit-learn pandas numpy joblib streamlit

# Step 4 - Generate training data
python data\generate_data.py

# Step 5 - Train the model (takes ~1 second)
python models\train.py

# Step 6 - Launch dashboard
streamlit run app.py
```

Open **http://localhost:8501**

---

## If Python version is the issue

```powershell
# Check what Python versions you have:
py --list

# Install Python 3.12 from: https://www.python.org/downloads/release/python-3120/
# Then use py -3.12 for all commands above
```

---

## Project Structure

```
edge_patient_monitor/
├── app.py                   # Streamlit dashboard
├── run_windows.bat          # Windows one-click setup
├── run.sh                   # Linux/Mac one-click setup
├── requirements.txt
├── README.md
├── data/
│   ├── generate_data.py
│   ├── normal_vitals.csv    # 5000 normal samples (pre-generated)
│   └── anomalous_vitals.csv # 700 anomaly samples (pre-generated)
├── models/
│   ├── train.py             # Isolation Forest training
│   ├── anomaly_model.joblib # Pre-trained model (0.68 MB)
│   ├── scaler.pkl
│   └── meta.json
└── utils/
    ├── inference.py         # On-device inference engine
    └── simulator.py         # Real-time vitals simulator
```

---

## Demo Scenarios (sidebar in dashboard)

| Scenario | What It Simulates |
|---|---|
| Normal | Healthy resting patient |
| Tachycardia | HR → 140 bpm |
| Bradycardia | HR → 38 bpm |
| Hypoxia | SpO2 → 85% |
| Fever | Temperature → 39.8°C |
| Hypertension | SBP → 170, DBP → 108 |
| Hypotension | SBP → 80 |

---

## Challenge Constraints Met

| Constraint | Result |
|---|---|
| On-device inference only | Scikit-learn, zero cloud |
| Model < 50 MB | **0.68 MB** |
| Latency < 100 ms | **< 1 ms** per inference |
| ROC-AUC | **0.98** |
