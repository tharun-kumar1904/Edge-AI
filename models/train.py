"""
Train anomaly detection model using scikit-learn only.
No TensorFlow/PyTorch required — works on Python 3.8-3.14.
Uses: Isolation Forest
Author: Tharun Kumar V (1GA22AI055)
"""
import numpy as np
import pandas as pd
import pickle, json, os, time
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score
import joblib

np.random.seed(42)

FEATURES = ['heart_rate', 'spo2', 'temperature', 'respiration_rate',
            'systolic_bp', 'diastolic_bp']
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

def load_data():
    normal    = pd.read_csv("data/normal_vitals.csv")[FEATURES].values
    anomalous = pd.read_csv("data/anomalous_vitals.csv")[FEATURES].values
    return normal, anomalous

def main():
    print("=" * 55)
    print("  Edge Patient Monitor - Model Training")
    print("  Tharun Kumar V - 1GA22AI055")
    print("=" * 55)
    normal, anomalous = load_data()
    print(f"Normal: {len(normal)}  |  Anomalous: {len(anomalous)}")

    scaler = StandardScaler()
    normal_scaled    = scaler.fit_transform(normal)
    anomalous_scaled = scaler.transform(anomalous)

    print("\nTraining Isolation Forest (sklearn, no TF needed)...")
    t0 = time.perf_counter()
    model = IsolationForest(n_estimators=200, contamination=0.05,
                            max_samples='auto', random_state=42, n_jobs=-1)
    model.fit(normal_scaled)
    print(f"Done in {time.perf_counter()-t0:.2f}s")

    all_X  = np.vstack([normal_scaled, anomalous_scaled])
    all_y  = np.array([0]*len(normal_scaled) + [1]*len(anomalous_scaled))
    preds  = (model.predict(all_X) == -1).astype(int)
    scores = -model.score_samples(all_X)

    normal_scores = -model.score_samples(normal_scaled)
    threshold     = float(np.percentile(normal_scores, 95))

    print("\nClassification Report:")
    print(classification_report(all_y, preds, target_names=['Normal','Anomaly']))
    roc = roc_auc_score(all_y, scores)
    print(f"ROC-AUC: {roc:.4f}")

    model_path = os.path.join(MODEL_DIR, "anomaly_model.joblib")
    joblib.dump(model, model_path, compress=3)
    with open(os.path.join(MODEL_DIR, "scaler.pkl"), 'wb') as f:
        pickle.dump(scaler, f)

    size_mb = os.path.getsize(model_path) / 1024 / 1024
    print(f"\nModel saved -> {model_path}  ({size_mb:.3f} MB)")

    meta = {"threshold": round(threshold,6), "features": FEATURES,
            "model_size_mb": round(size_mb,4), "roc_auc": round(roc,4),
            "training_samples": int(len(normal_scaled)),
            "model_type": "IsolationForest", "n_estimators": 200}
    with open(os.path.join(MODEL_DIR, "meta.json"), 'w') as f:
        json.dump(meta, f, indent=2)

    print("\nAll artefacts saved!")
    print(json.dumps(meta, indent=2))

if __name__ == "__main__":
    main()
