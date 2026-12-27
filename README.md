# FactoryMind AI

Smart factory AI agent for predictive maintenance using sensor data,
machine learning, and a RAG manual assistant.

## Problem statement

Factories lose production when a machine breaks down suddenly. Sensor
data exists, but nobody sees the failure coming, and finding the right
fix in a large maintenance manual takes time.

## Solution

FactoryMind AI analyses machine sensor data (temperature, vibration,
pressure, runtime), predicts failure risk before breakdown, explains
why the risk is high, shows a maintenance checklist, and answers
maintenance questions from the machine manual using RAG
(Retrieval-Augmented Generation), with the manual section as source.

## Features

- **Risk scoring** (`src/risk.py`) — dependency-free scorer that turns
  sensor values into a 0-100 risk score with plain-word reasons.
- **ML model** (`src/train_model.py`) — Random Forest trained on
  synthetic sensor data; prints accuracy, precision, recall, F1,
  ROC-AUC, and feature importance from the actual run.
- **RAG manual assistant** (`src/rag.py`) — retrieves the relevant
  manual section for a question and answers with its source. Works
  locally without any API key.
- **Professional dashboard** (`app.py`) — Streamlit app with KPI cards,
  alerts panel, colour risk gauge with reasons and checklist, sensor
  trend chart, factory overview table and chart, model performance
  metrics, RAG manual chat with suggested questions, and a downloadable
  maintenance report (CSV).
- **Report builder** (`src/report.py`) — turns assessed machines into a
  CSV maintenance report.
- **Tests** (`tests/`) — unit tests for risk scoring, RAG retrieval,
  and the report builder.

## Model results (synthetic data, actual measured run)

| Metric | Score |
|---|---|
| Accuracy | 0.835 |
| Precision | 0.737 |
| Recall | 0.631 |
| F1-score | 0.680 |
| ROC-AUC | 0.897 |

Vibration was the most important feature (0.387), followed by runtime,
temperature, and pressure.

## Run locally (VS Code, Mac)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Run again later: `source .venv/bin/activate`, then `streamlit run app.py`.
Stop the dashboard with Ctrl + C.

## Run locally (VS Code, Windows)

```powershell
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Train the model:

```powershell
python src/train_model.py
```

Run tests (no extra packages needed):

```powershell
python -m unittest discover -s tests
```

## Project structure

```text
factorymind-ai/
  app.py                  Streamlit dashboard
  src/risk.py             Risk scoring with explanations
  src/rag.py              Manual retrieval (RAG)
  src/report.py           CSV maintenance report builder
  src/train_model.py      Random Forest training and metrics
  data/sensor_sample.csv  Sample machine sensor data
  data/manual.md          Sample maintenance manual
  tests/                  Unit tests
  docs/interview-guide.md How to explain this project
```

## Roadmap

- Phase 1: sensor data, risk prediction, dashboard, local RAG. (Done)
- Phase 2: embeddings-based RAG with an LLM, live sensor input,
  alert notifications, and deployment.
