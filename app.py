"""
Edge Patient Monitor — Streamlit Dashboard
Remote patient monitoring with on-device anomaly detection.
No cloud APIs. All inference runs locally.

Author: Tharun Kumar V (1GA22AI055)
USN:    1GA22AI055
"""

import streamlit as st
import pandas as pd
import numpy as np
import time, json, os, sys
from pathlib import Path

# ── path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from utils.simulator import VitalsSimulator, FEATURES
from utils.inference  import get_engine, VITAL_RANGES

# ── page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Edge Patient Monitor",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;700&display=swap');

:root {
    --bg-dark: #050810;
    --card-bg: rgba(17, 25, 40, 0.75);
    --card-border: rgba(255, 255, 255, 0.1);
    --accent-primary: #6366f1;
    --accent-success: #10b981;
    --accent-warning: #f59e0b;
    --accent-danger: #ef4444;
}

html, body, [class*="css"] { 
    font-family: 'Plus Jakarta Sans', sans-serif; 
    color: #e2e8f0;
}

.main { 
    background: radial-gradient(circle at top right, #1e1b4b, #050810);
    background-attachment: fixed;
}

.block-container { 
    padding: 2rem 3rem !important; 
    max-width: 1600px; 
}

/* Glassmorphism Cards */
.vital-card {
    background: var(--card-bg);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid var(--card-border);
    border-radius: 20px;
    padding: 1.5rem;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
}

.vital-card:hover {
    transform: translateY(-5px);
    border-color: rgba(255, 255, 255, 0.2);
    box-shadow: 0 12px 40px 0 rgba(0, 0, 0, 0.4);
}

.vital-card.normal  { border-bottom: 4px solid var(--accent-success); }
.vital-card.warning { border-bottom: 4px solid var(--accent-warning); }
.vital-card.danger  { border-bottom: 4px solid var(--accent-danger); }

.vital-label { 
    font-size: 0.8rem; 
    color: #94a3b8; 
    font-weight: 600;
    text-transform: uppercase; 
    letter-spacing: 0.05em;
    margin-bottom: 0.5rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

.vital-value { 
    font-family: 'JetBrains Mono', monospace; 
    font-size: 2.5rem; 
    font-weight: 700; 
    background: linear-gradient(to right, #fff, #94a3b8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.vital-unit { 
    font-size: 0.9rem; 
    color: #64748b; 
    margin-left: 0.4rem; 
    font-weight: 500;
}

/* Alert Boxes */
.alert-box {
    background: rgba(239, 68, 68, 0.1);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(239, 68, 68, 0.3);
    border-radius: 16px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1.5rem;
    border-left: 6px solid var(--accent-danger);
    animation: slideIn 0.5s ease-out;
}

.ok-box {
    background: rgba(16, 185, 129, 0.05);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(16, 185, 129, 0.2);
    border-radius: 16px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1.5rem;
    border-left: 6px solid var(--accent-success);
}

@keyframes slideIn {
    from { opacity: 0; transform: translateY(-10px); }
    to { opacity: 1; transform: translateY(0); }
}

.score-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    padding: 0.25rem 0.75rem;
    border-radius: 8px;
    background: rgba(255, 255, 255, 0.05);
    color: #94a3b8;
    border: 1px solid rgba(255, 255, 255, 0.1);
}

.latency-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: #64748b;
    background: rgba(0, 0, 0, 0.2);
    padding: 0.2rem 0.5rem;
    border-radius: 4px;
}

.section-title {
    font-size: 0.9rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #cbd5e1;
    margin-bottom: 1.2rem;
    margin-top: 2rem;
    display: flex;
    align-items: center;
    gap: 0.75rem;
}

.section-title::after {
    content: "";
    height: 1px;
    flex-grow: 1;
    background: linear-gradient(to right, rgba(255, 255, 255, 0.1), transparent);
}

.header-tag {
    display: inline-flex;
    align-items: center;
    background: rgba(99, 102, 241, 0.1);
    border: 1px solid rgba(99, 102, 241, 0.2);
    border-radius: 8px;
    padding: 0.25rem 0.75rem;
    font-size: 0.75rem;
    color: #818cf8;
    font-weight: 600;
    font-family: 'Plus Jakarta Sans', sans-serif;
}

/* Sidebar Customization */
div[data-testid="stSidebar"] {
    background: #020617 !important;
    border-right: 1px solid rgba(255, 255, 255, 0.05);
}

div[data-testid="stSidebar"] .stButton button {
    border-radius: 12px;
    font-weight: 600;
    transition: all 0.2s;
}

/* Chart Container */
.chart-container {
    background: rgba(15, 23, 42, 0.5);
    border: 1px solid rgba(255, 255, 255, 0.05);
    border-radius: 20px;
    padding: 1.5rem;
    margin-top: 1rem;
}

/* Custom Scrollbar */
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(255, 255, 255, 0.1); border-radius: 10px; }
::-webkit-scrollbar-thumb:hover { background: rgba(255, 255, 255, 0.2); }

</style>
""", unsafe_allow_html=True)

# ── state init ────────────────────────────────────────────────────────────────
if 'sim'        not in st.session_state: st.session_state.sim         = VitalsSimulator(history_len=80)
if 'running'    not in st.session_state: st.session_state.running     = False
if 'alert_log'  not in st.session_state: st.session_state.alert_log   = []
if 'last_result'not in st.session_state: st.session_state.last_result = None
if 'engine_ok'  not in st.session_state:
    try:
        get_engine()
        st.session_state.engine_ok = True
    except Exception as e:
        st.session_state.engine_ok = False
        st.session_state.engine_err = str(e)

sim    = st.session_state.sim
engine = get_engine() if st.session_state.engine_ok else None

# ── sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🫀 Edge Patient Monitor")
    st.markdown('<span class="header-tag">on-device · no cloud</span>', unsafe_allow_html=True)
    st.markdown("---")

    # patient info
    st.markdown("**Patient**")
    patient_name = st.text_input("Name", "Tharun Kumar V", label_visibility="collapsed")
    patient_id   = st.text_input("ID",   "1GA22AI055",      label_visibility="collapsed")

    st.markdown("---")
    st.markdown("**Scenario**")
    scenario = st.selectbox(
        "Simulate", sim.list_scenarios(),
        format_func=lambda s: {
            'normal':'✅ Normal', 'tachycardia':'⚡ Tachycardia',
            'bradycardia':'🔻 Bradycardia', 'hypoxia':'💨 Hypoxia',
            'fever':'🌡️ Fever', 'hypertension':'🔺 Hypertension',
            'hypotension':'🔻 Hypotension', 'hypothermia':'🥶 Hypothermia',
            'tachypnea':'🫁 Tachypnea', 'hyperpyrexia':'🔥 Hyperpyrexia',
            'sepsis_suspect':'🦠 Sepsis Suspect'
        }.get(s, s),
        label_visibility="collapsed"
    )
    sim.set_scenario(scenario)

    st.markdown("---")
    refresh_rate = st.slider("Refresh (sec)", 0.5, 3.0, 1.0, 0.5)

    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("▶ Start" if not st.session_state.running else "⏸ Pause", use_container_width=True):
            st.session_state.running = not st.session_state.running
    with col2:
        if st.button("🗑 Clear log", use_container_width=True):
            st.session_state.alert_log = []

    if not st.session_state.engine_ok:
        st.error(f"Model not loaded:\n{st.session_state.engine_err}")
        st.info("Run: `python models/train.py`")

    st.markdown("---")
    st.markdown("**Model Info**")
    if engine:
        meta = engine.get_meta()
        st.markdown(f"""
        <div style='font-size:0.75rem;color:#6b7280;line-height:2'>
        Size: <b style='color:#d1d5db'>{meta['model_size_mb']} MB</b><br>
        Threshold: <b style='color:#d1d5db'>{meta['threshold']:.5f}</b><br>
        Train samples: <b style='color:#d1d5db'>{meta['training_samples']}</b>
        </div>
        """, unsafe_allow_html=True)

# ── main header ───────────────────────────────────────────────────────────────
st.markdown(f"""
<h1 style='font-size:1.6rem;font-weight:700;color:#f9fafb;margin-bottom:0.2rem'>
  Remote Patient Monitor
  <span class="header-tag">EDGE · {patient_id}</span>
</h1>
<p style='color:#6b7280;font-size:0.85rem;margin-top:0'>
  Patient: <b style='color:#9ca3af'>{patient_name}</b> &nbsp;·&nbsp;
  All inference runs on-device &nbsp;·&nbsp; No cloud APIs
</p>
""", unsafe_allow_html=True)

# ── model check ───────────────────────────────────────────────────────────────
if not st.session_state.engine_ok:
    st.error("⚠️ Model not trained yet. Run `python models/train.py` then restart.")
    st.stop()

# ── placeholders ──────────────────────────────────────────────────────────────
status_ph  = st.empty()
vitals_ph  = st.empty()
charts_ph  = st.empty()

# ── helpers ───────────────────────────────────────────────────────────────────
def vital_status(feat, val):
    lo, hi, norm_lo, norm_hi, _ = VITAL_RANGES[feat]
    if val < norm_lo or val > norm_hi:
        return 'danger' if (val < lo*1.1 or val > hi*0.9) else 'warning'
    return 'normal'

ICONS = {
    'heart_rate':'❤️', 'spo2':'🫁', 'temperature':'🌡️',
    'respiration_rate':'💨', 'systolic_bp':'🩺', 'diastolic_bp':'🩺'
}
LABELS = {
    'heart_rate':'Heart Rate', 'spo2':'SpO₂',
    'temperature':'Temperature', 'respiration_rate':'Resp Rate',
    'systolic_bp':'Systolic BP', 'diastolic_bp':'Diastolic BP'
}

def render_frame(vitals, result):
    # ── status bar ────────────────────────────────────────────────────────────
    with status_ph.container():
        if result['anomaly']:
            viols = result['rule_violations']
            msg   = ' · '.join(viols) if viols else 'ML anomaly detected'
            st.markdown(f"""
            <div class="alert-box">
              <b style='color:#ef4444;font-size:1.1rem'>🚨 ANOMALY DETECTED</b>
              <span class="latency-badge" style='margin-left:1rem'>
                score={result['score']:.4f} &nbsp;|&nbsp; {result['latency_ms']}ms &nbsp;|&nbsp; {result['severity']}
              </span><br>
              <span style='font-size:0.9rem;color:#fca5a5;font-weight:500'>{msg}</span>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="ok-box">
              <b style='color:#10b981;font-size:1.1rem'>✅ Monitoring: Vitals Normal</b>
              <span class="latency-badge" style='margin-left:1rem'>
                score={result['score']:.4f} &nbsp;|&nbsp; {result['latency_ms']}ms
              </span>
            </div>""", unsafe_allow_html=True)

    # ── vital cards ───────────────────────────────────────────────────────────
    with vitals_ph.container():
        cols = st.columns(6)
        for i, feat in enumerate(FEATURES):
            val  = vitals[feat]
            unit = VITAL_RANGES[feat][4]
            cls  = vital_status(feat, val)
            color = {'normal':'#10b981','warning':'#f59e0b','danger':'#ef4444'}[cls]
            with cols[i]:
                st.markdown(f"""
                <div class="vital-card {cls}">
                  <div class="vital-label">{ICONS[feat]} {LABELS[feat]}</div>
                  <div><span class="vital-value" style="color:{color}">{val}</span>
                  <span class="vital-unit">{unit}</span></div>
                </div>""", unsafe_allow_html=True)

    # ── charts ────────────────────────────────────────────────────────────────
    with charts_ph.container():
        hist = sim.get_history()
        st.markdown('<div class="section-title">Real-time Vitals Trend</div>', unsafe_allow_html=True)
        c1, c2 = st.columns([2, 1])
        with c1:
            chart_container = st.container()
            with chart_container:
                col_a, col_b = st.columns(2)
                with col_a:
                    st.line_chart(pd.DataFrame({'Heart Rate': hist['heart_rate']}), color=['#ef4444'], height=180)
                    st.line_chart(pd.DataFrame({'SpO₂': hist['spo2']}), color=['#3b82f6'], height=180)
                with col_b:
                    st.line_chart(pd.DataFrame({'Temp': hist['temperature']}), color=['#f59e0b'], height=180)
                    st.line_chart(pd.DataFrame({'Resp Rate': hist['respiration_rate']}), color=['#10b981'], height=180)
                
                st.line_chart(pd.DataFrame({
                    'Systolic':  hist['systolic_bp'],
                    'Diastolic': hist['diastolic_bp']
                }), color=['#f97316','#a78bfa'], height=200)

        with c2:
            st.markdown('<div class="section-title">Alert Log</div>', unsafe_allow_html=True)
            log_container = st.container()
            with log_container:
                log = st.session_state.alert_log[-12:]
                if log:
                    for entry in reversed(log):
                        color = '#ef4444' if entry['type']=='ANOMALY' else '#10b981'
                        st.markdown(f"""<div style='font-size:0.8rem;color:{color};
                            font-family:JetBrains Mono,monospace;margin:4px 0;
                            border-left:3px solid {color};padding-left:10px;
                            background: rgba(255,255,255,0.02); padding: 5px 10px; border-radius: 4px;'>
                            <b style='opacity:0.6'>{entry['time']}</b> &nbsp;{entry['msg']}</div>""",
                            unsafe_allow_html=True)
                else:
                    st.markdown("<span style='color:#4b5563;font-size:0.9rem'>Waiting for data...</span>",
                                unsafe_allow_html=True)

# ── live fragment ────────────────────────────────────────────────────────────
@st.fragment(run_every=refresh_rate if st.session_state.running else None)
def live_monitor():
    if st.session_state.running and engine:
        vitals = sim.step()
        result = engine.predict(vitals)
        st.session_state.last_result = result

        # log (cap at 50)
        if result['anomaly']:
            viols = result['rule_violations']
            msg   = viols[0] if viols else f"ML score={result['score']:.4f}"
            st.session_state.alert_log.append({
                'type': 'ANOMALY',
                'time': time.strftime('%H:%M:%S'),
                'msg':  f"🚨 {msg}"
            })
        else:
            st.session_state.alert_log.append({
                'type': 'OK',
                'time': time.strftime('%H:%M:%S'),
                'msg':  f"✅ Normal"
            })
        
        if len(st.session_state.alert_log) > 50:
            st.session_state.alert_log = st.session_state.alert_log[-50:]

        render_frame(vitals, result)
    
    elif st.session_state.last_result:
        vitals = {f: list(sim.history[f])[-1] if sim.history[f] else 0 for f in FEATURES}
        render_frame(vitals, st.session_state.last_result)
        st.info("⏸ Monitoring paused.")
    else:
        st.markdown("""
        <div style='text-align:center;padding:4rem 2rem;color:#4b5563'>
          <div style='font-size:4rem'>🫀</div>
          <h3 style='color:#cbd5e1'>Ready to Monitor</h3>
          <p>Select a scenario and press <b>▶ Start</b></p>
        </div>
        """, unsafe_allow_html=True)

# Start monitor
live_monitor()
