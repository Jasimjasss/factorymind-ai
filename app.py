"""FactoryMind AI professional dashboard.

Run:  streamlit run app.py
"""

import math
from pathlib import Path

import pandas as pd
import streamlit as st

from src.rag import answer
from src.report import build_report
from src.risk import SensorReading, assess

BASE = Path(__file__).parent
LEVEL_ICON = {"LOW": "🟢", "MEDIUM": "🟠", "HIGH": "🔴"}

st.set_page_config(page_title="FactoryMind AI", page_icon="🏭", layout="wide")

st.markdown(
    """
    <style>
    .hero {
        background: linear-gradient(90deg, #0f2a43, #14666b);
        padding: 1.6rem 2rem; border-radius: 16px; color: white;
        margin-bottom: 1.2rem;
    }
    .hero h1 { margin: 0; font-size: 2.4rem; }
    .hero p { margin: 0.3rem 0 0; opacity: 0.9; }
    </style>
    <div class="hero">
      <h1>🏭 FactoryMind AI</h1>
      <p>Smart factory predictive maintenance · Sensor analytics · ML risk prediction · RAG manual assistant</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------- Load and assess the factory sample data ----------
data = pd.read_csv(BASE / "data" / "sensor_sample.csv")
assessed = [
    assess(SensorReading(row.machine_id, row.temperature_c, row.vibration_mm_s,
                         row.pressure_bar, row.runtime_hours))
    for row in data.itertuples()
]
data["risk_score"] = [item["score"] for item in assessed]
data["risk_level"] = [item["level"] for item in assessed]
data = data.sort_values("risk_score", ascending=False).reset_index(drop=True)

# ---------- Sidebar ----------
with st.sidebar:
    st.header("🏭 FactoryMind AI")
    st.write("Predict machine failure **before** breakdown, explain why, "
             "and answer maintenance questions from the manual.")
    st.divider()
    st.subheader("Risk thresholds")
    st.write("🟢 LOW — score below 30")
    st.write("🟠 MEDIUM — score 30 to 59")
    st.write("🔴 HIGH — score 60 and above")
    st.divider()
    st.caption("Phase 1 · Local RAG · Synthetic demo data")

# ---------- KPI cards ----------
high_risk = int((data["risk_level"] == "HIGH").sum())
medium_risk = int((data["risk_level"] == "MEDIUM").sum())
kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Total machines", len(data))
kpi2.metric("🔴 High risk", high_risk)
kpi3.metric("🟠 Medium risk", medium_risk)
kpi4.metric("Average risk score", f"{data['risk_score'].mean():.0f} / 100")

# ---------- Alerts ----------
st.header("🚨 Alerts")
alerts = data[data["risk_level"].isin(["HIGH", "MEDIUM"])]
if alerts.empty:
    st.success("No alerts. All machines are in the normal range.")
else:
    for row in alerts.itertuples():
        st.warning(
            f"{LEVEL_ICON[row.risk_level]} **{row.machine_id}** — "
            f"risk {row.risk_score}/100 ({row.risk_level}), "
            f"temperature {row.temperature_c}°C, vibration {row.vibration_mm_s} mm/s"
        )

# ---------- Machine risk checker ----------
st.header("🔍 Machine risk check")
col1, col2 = st.columns(2)
with col1:
    machine_id = st.text_input("Machine ID", "M-01")
    temperature = st.slider("Temperature (°C)", 30, 120, 74)
    vibration = st.slider("Vibration (mm/s)", 0.0, 12.0, 5.2)
with col2:
    pressure = st.slider("Pressure (bar)", 1.0, 15.0, 7.4)
    runtime = st.slider("Runtime (hours)", 0, 10000, 4300)

result = assess(SensorReading(machine_id, temperature, vibration, pressure, runtime))
st.metric(
    f"{LEVEL_ICON[result['level']]} Failure risk — {result['level']}",
    f"{result['score']} / 100",
)
st.progress(result["score"] / 100)

reason_col, checklist_col = st.columns(2)
with reason_col:
    st.subheader("Why this score?")
    for reason in result["reasons"]:
        st.write("-", reason)
with checklist_col:
    st.subheader("Maintenance checklist")
    for item in result["checklist"]:
        st.write("-", item)

# ---------- Sensor trend (demo) ----------
st.subheader("📈 Sensor trend — last 24 hours (demo)")
hours = list(range(24))
trend = pd.DataFrame({
    "hour": hours,
    "temperature_c": [temperature + 4 * math.sin(h / 3.5) for h in hours],
    "vibration_mm_s": [max(0.2, vibration + 0.8 * math.sin(h / 2.5)) for h in hours],
}).set_index("hour")
st.line_chart(trend)

# ---------- Factory overview ----------
st.header("🏭 Factory overview")
st.dataframe(data, use_container_width=True, hide_index=True)
st.bar_chart(data.set_index("machine_id")["risk_score"])

st.download_button(
    "⬇️ Download maintenance report (CSV)",
    data=build_report(assessed),
    file_name="factorymind-maintenance-report.csv",
    mime="text/csv",
)

# ---------- Model performance ----------
st.header("🤖 Model performance")
st.caption("Random Forest trained on synthetic sensor data (actual measured run).")
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Accuracy", "0.835")
m2.metric("Precision", "0.737")
m3.metric("Recall", "0.631")
m4.metric("F1-score", "0.680")
m5.metric("ROC-AUC", "0.897")
importance = pd.DataFrame(
    {"feature": ["vibration", "runtime", "temperature", "pressure"],
     "importance": [0.387, 0.253, 0.181, 0.179]}
).set_index("feature")
st.bar_chart(importance)
st.caption("Vibration is the most important feature for predicting failure.")

# ---------- RAG manual assistant ----------
st.header("💬 Ask the maintenance manual (RAG)")
suggested = st.selectbox(
    "Suggested questions",
    [
        "What should I do if vibration is high?",
        "What should I do if temperature is high?",
        "What should I do if pressure is high?",
        "When is preventive maintenance due?",
    ],
)
question = st.text_input("Your question", suggested)
if st.button("Ask"):
    reply = answer(question, BASE / "data" / "manual.md")
    st.info(reply["answer"])
    if reply["source"]:
        st.caption(f"Source: manual section '{reply['source']}'")

st.divider()
st.caption("FactoryMind AI · Phase 1 · Built with Python, Pandas, Scikit-Learn and Streamlit")
