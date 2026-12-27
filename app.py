"""FactoryMind AI dashboard.

Run:  streamlit run app.py
"""

from pathlib import Path

import pandas as pd
import streamlit as st

from src.rag import answer
from src.risk import SensorReading, assess

BASE = Path(__file__).parent

st.set_page_config(page_title="FactoryMind AI", layout="wide")
st.title("FactoryMind AI")
st.caption("Smart factory predictive maintenance with a RAG manual assistant")

st.header("Machine risk check")
col1, col2 = st.columns(2)
with col1:
    machine_id = st.text_input("Machine ID", "M-01")
    temperature = st.slider("Temperature (C)", 30, 120, 74)
    vibration = st.slider("Vibration (mm/s)", 0.0, 12.0, 5.2)
with col2:
    pressure = st.slider("Pressure (bar)", 1.0, 15.0, 7.4)
    runtime = st.slider("Runtime (hours)", 0, 10000, 4300)

result = assess(SensorReading(machine_id, temperature, vibration, pressure, runtime))
st.metric("Failure risk score", f"{result['score']} / 100", result["level"])
st.subheader("Why this score?")
for reason in result["reasons"]:
    st.write("-", reason)
st.subheader("Maintenance checklist")
for item in result["checklist"]:
    st.write("-", item)

st.header("Factory overview")
data = pd.read_csv(BASE / "data" / "sensor_sample.csv")
data["risk_score"] = [
    assess(SensorReading(row.machine_id, row.temperature_c, row.vibration_mm_s,
                         row.pressure_bar, row.runtime_hours))["score"]
    for row in data.itertuples()
]
st.dataframe(data, use_container_width=True)
st.bar_chart(data.set_index("machine_id")["risk_score"])

st.header("Ask the maintenance manual (RAG)")
question = st.text_input("Question", "What should I do if vibration is high?")
if st.button("Ask"):
    reply = answer(question, BASE / "data" / "manual.md")
    st.write(reply["answer"])
    if reply["source"]:
        st.caption(f"Source: manual section '{reply['source']}'")
