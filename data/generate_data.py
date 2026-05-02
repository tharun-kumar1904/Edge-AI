"""
Synthetic patient vitals data generator.
Generates normal and anomalous readings for training and demo.
"""
import numpy as np
import pandas as pd
import os

np.random.seed(42)

def generate_normal_vitals(n=5000):
    """Generate normal patient vitals."""
    heart_rate = np.random.normal(75, 8, n).clip(55, 100)
    spo2 = np.random.normal(97.5, 0.8, n).clip(94, 100)
    temperature = np.random.normal(37.0, 0.3, n).clip(36.0, 38.0)
    respiration_rate = np.random.normal(16, 2, n).clip(12, 20)
    systolic_bp = np.random.normal(120, 10, n).clip(90, 140)
    diastolic_bp = np.random.normal(80, 7, n).clip(60, 90)
    return pd.DataFrame({
        'heart_rate': heart_rate,
        'spo2': spo2,
        'temperature': temperature,
        'respiration_rate': respiration_rate,
        'systolic_bp': systolic_bp,
        'diastolic_bp': diastolic_bp,
        'label': 0
    })

def generate_anomalous_vitals(n=500):
    """Generate anomalous patient vitals covering various conditions."""
    rows = []
    conditions = ['tachycardia', 'bradycardia', 'hypoxia', 'fever', 'hypertension', 'hypotension', 'tachypnea']
    per = n // len(conditions)
    
    for cond in conditions:
        if cond == 'tachycardia':
            hr = np.random.normal(130, 10, per).clip(110, 180)
            spo2 = np.random.normal(97, 1, per).clip(93, 99)
            temp = np.random.normal(37.2, 0.4, per).clip(36, 38.5)
            rr = np.random.normal(18, 2, per).clip(14, 24)
            sbp = np.random.normal(125, 12, per).clip(95, 150)
            dbp = np.random.normal(82, 8, per).clip(60, 100)
        elif cond == 'bradycardia':
            hr = np.random.normal(40, 5, per).clip(28, 52)
            spo2 = np.random.normal(96, 1.5, per).clip(91, 99)
            temp = np.random.normal(36.8, 0.3, per).clip(35.5, 37.5)
            rr = np.random.normal(14, 2, per).clip(10, 18)
            sbp = np.random.normal(100, 10, per).clip(80, 120)
            dbp = np.random.normal(65, 8, per).clip(50, 80)
        elif cond == 'hypoxia':
            hr = np.random.normal(90, 10, per).clip(70, 115)
            spo2 = np.random.normal(87, 3, per).clip(78, 92)
            temp = np.random.normal(37.1, 0.4, per).clip(36, 38)
            rr = np.random.normal(22, 3, per).clip(18, 30)
            sbp = np.random.normal(115, 12, per).clip(90, 140)
            dbp = np.random.normal(78, 8, per).clip(55, 95)
        elif cond == 'fever':
            hr = np.random.normal(100, 8, per).clip(85, 120)
            spo2 = np.random.normal(96.5, 1, per).clip(93, 99)
            temp = np.random.normal(39.5, 0.5, per).clip(38.5, 41.5)
            rr = np.random.normal(20, 3, per).clip(15, 28)
            sbp = np.random.normal(118, 10, per).clip(95, 140)
            dbp = np.random.normal(76, 7, per).clip(55, 90)
        elif cond == 'hypertension':
            hr = np.random.normal(85, 10, per).clip(65, 110)
            spo2 = np.random.normal(97, 1, per).clip(93, 99)
            temp = np.random.normal(37.0, 0.3, per).clip(36, 38)
            rr = np.random.normal(17, 2, per).clip(13, 22)
            sbp = np.random.normal(165, 12, per).clip(145, 195)
            dbp = np.random.normal(105, 8, per).clip(92, 122)
        elif cond == 'hypotension':
            hr = np.random.normal(105, 10, per).clip(85, 130)
            spo2 = np.random.normal(96, 1.5, per).clip(91, 99)
            temp = np.random.normal(36.5, 0.4, per).clip(35.5, 37.5)
            rr = np.random.normal(20, 3, per).clip(15, 28)
            sbp = np.random.normal(82, 6, per).clip(65, 90)
            dbp = np.random.normal(52, 5, per).clip(40, 60)
        else:  # tachypnea
            hr = np.random.normal(88, 8, per).clip(70, 108)
            spo2 = np.random.normal(95, 1.5, per).clip(90, 98)
            temp = np.random.normal(37.5, 0.5, per).clip(36.5, 39)
            rr = np.random.normal(28, 4, per).clip(22, 40)
            sbp = np.random.normal(118, 10, per).clip(90, 140)
            dbp = np.random.normal(78, 7, per).clip(55, 92)
        
        for i in range(per):
            rows.append({
                'heart_rate': hr[i], 'spo2': spo2[i],
                'temperature': temp[i], 'respiration_rate': rr[i],
                'systolic_bp': sbp[i], 'diastolic_bp': dbp[i],
                'label': 1, 'condition': cond
            })
    
    return pd.DataFrame(rows)

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    normal = generate_normal_vitals(5000)
    anomalous = generate_anomalous_vitals(700)
    normal.to_csv("data/normal_vitals.csv", index=False)
    anomalous.to_csv("data/anomalous_vitals.csv", index=False)
    print(f"Generated {len(normal)} normal + {len(anomalous)} anomalous samples.")
