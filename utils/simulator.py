"""
Real-time patient vitals simulator.
Simulates a patient over time with optional anomaly injection.
"""
import numpy as np
import time
from collections import deque

FEATURES = ['heart_rate', 'spo2', 'temperature',
            'respiration_rate', 'systolic_bp', 'diastolic_bp']

BASELINE = {
    'heart_rate':       75.0,
    'spo2':             97.5,
    'temperature':      37.0,
    'respiration_rate': 16.0,
    'systolic_bp':      120.0,
    'diastolic_bp':     80.0,
}

NOISE = {
    'heart_rate':       1.5,
    'spo2':             0.2,
    'temperature':      0.05,
    'respiration_rate': 0.5,
    'systolic_bp':      2.0,
    'diastolic_bp':     1.5,
}

# Anomaly scenarios
SCENARIOS = {
    'normal':      BASELINE.copy(),
    'tachycardia': {**BASELINE, 'heart_rate': 140, 'respiration_rate': 22},
    'bradycardia': {**BASELINE, 'heart_rate': 38,  'systolic_bp': 95},
    'hypoxia':     {**BASELINE, 'spo2': 85,  'respiration_rate': 26},
    'fever':       {**BASELINE, 'temperature': 39.8, 'heart_rate': 102},
    'hypertension':{**BASELINE, 'systolic_bp': 170, 'diastolic_bp': 108},
    'hypotension': {**BASELINE, 'systolic_bp': 80,  'heart_rate': 110},
    'hypothermia': {**BASELINE, 'temperature': 34.5, 'heart_rate': 55},
    'tachypnea':   {**BASELINE, 'respiration_rate': 32, 'spo2': 94},
    'hyperpyrexia':{**BASELINE, 'temperature': 41.2, 'heart_rate': 125},
    'sepsis_suspect': {**BASELINE, 'temperature': 39.5, 'heart_rate': 120, 'systolic_bp': 85},
}


class VitalsSimulator:
    def __init__(self, history_len: int = 60):
        self.scenario   = 'normal'
        self._target    = BASELINE.copy()
        self._current   = BASELINE.copy()
        self._t         = 0
        self.history    = {f: deque(maxlen=history_len) for f in FEATURES}
        self.timestamps = deque(maxlen=history_len)

    def set_scenario(self, name: str):
        if name in SCENARIOS:
            self.scenario = name
            self._target  = SCENARIOS[name].copy()

    def step(self) -> dict:
        """Return one reading, smoothly transitioning to target."""
        self._t += 1
        reading = {}
        for feat in FEATURES:
            # smooth approach to target
            self._current[feat] += 0.15 * (self._target[feat] - self._current[feat])
            # add physiological noise
            noise = np.random.normal(0, NOISE[feat])
            # subtle sine variation for realism
            sine  = np.sin(self._t * 0.1) * NOISE[feat] * 0.5
            val   = self._current[feat] + noise + sine
            reading[feat] = round(float(val), 2)
            self.history[feat].append(reading[feat])
        self.timestamps.append(time.time())
        return reading

    def get_history(self) -> dict:
        return {f: list(self.history[f]) for f in FEATURES}

    @staticmethod
    def list_scenarios() -> list:
        return list(SCENARIOS.keys())
