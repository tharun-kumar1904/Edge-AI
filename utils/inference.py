"""
On-device inference engine using scikit-learn Isolation Forest.
No TensorFlow needed. Works on Python 3.8-3.14.
Sub-millisecond inference latency.
"""
import numpy as np
import pickle, json, time, os
from pathlib import Path
import joblib

MODEL_DIR = Path(__file__).parent.parent / "models"

FEATURES = ['heart_rate', 'spo2', 'temperature',
            'respiration_rate', 'systolic_bp', 'diastolic_bp']

VITAL_RANGES = {
    'heart_rate':       (40, 180,  55, 100,  'bpm'),
    'spo2':             (70, 100,  94, 100,  '%'),
    'temperature':      (34, 42,   36, 38,   'C'),
    'respiration_rate': (8,  40,   12, 20,   'br/min'),
    'systolic_bp':      (70, 200,  90, 140,  'mmHg'),
    'diastolic_bp':     (40, 130,  60, 90,   'mmHg'),
}


class EdgeInferenceEngine:
    def __init__(self):
        self._load()

    def _load(self):
        model_path  = MODEL_DIR / "anomaly_model.joblib"
        scaler_path = MODEL_DIR / "scaler.pkl"
        meta_path   = MODEL_DIR / "meta.json"

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {model_path}. Run: python models/train.py")

        self._model  = joblib.load(model_path)
        with open(scaler_path, 'rb') as f:
            self._scaler = pickle.load(f)
        with open(meta_path) as f:
            self._meta = json.load(f)
        self._threshold = self._meta['threshold']

    def predict(self, vitals: dict) -> dict:
        t0 = time.perf_counter()
        rule_violations = self._rule_check(vitals)

        x        = np.array([[vitals[f] for f in FEATURES]])
        x_scaled = self._scaler.transform(x)

        # score_samples: lower = more anomalous; negate so higher = worse
        score    = float(-self._model.score_samples(x_scaled)[0])
        anomaly  = score > self._threshold or bool(rule_violations)
        latency  = (time.perf_counter() - t0) * 1000

        return {
            'anomaly':         anomaly,
            'score':           round(score, 6),
            'threshold':       round(self._threshold, 6),
            'latency_ms':      round(latency, 3),
            'rule_violations': rule_violations,
            'severity':        self._severity(score, rule_violations),
        }

    def get_meta(self) -> dict:
        return self._meta

    @staticmethod
    def _rule_check(vitals: dict) -> list:
        violations = []
        rules = {
            'heart_rate':       [(lambda v: v < 40,   'Critical bradycardia (HR < 40)'),
                                 (lambda v: v > 150,  'Severe tachycardia (HR > 150)')],
            'spo2':             [(lambda v: v < 90,   'Hypoxia (SpO2 < 90%)')],
            'temperature':      [(lambda v: v > 39.5, 'High fever (Temp > 39.5C)'),
                                 (lambda v: v < 35.5, 'Hypothermia (Temp < 35.5C)')],
            'respiration_rate': [(lambda v: v > 25,   'Tachypnea (RR > 25)')],
            'systolic_bp':      [(lambda v: v > 160,  'Hypertensive crisis (SBP > 160)'),
                                 (lambda v: v < 85,   'Hypotension (SBP < 85)')],
            'diastolic_bp':     [(lambda v: v > 100,  'Hypertensive crisis (DBP > 100)')],
        }
        for feat, checks in rules.items():
            val = vitals.get(feat)
            if val is None:
                continue
            for fn, msg in checks:
                if fn(val):
                    violations.append(msg)
        return violations

    @staticmethod
    def _severity(score: float, violations: list) -> str:
        if violations:      return 'CRITICAL'
        if score > 0.6:     return 'HIGH'
        if score > 0.55:    return 'MEDIUM'
        return 'LOW'


_engine = None

def get_engine() -> EdgeInferenceEngine:
    global _engine
    if _engine is None:
        _engine = EdgeInferenceEngine()
    return _engine
