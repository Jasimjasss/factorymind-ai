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
- **Dashboard** (`app.py`) — Streamlit app with a risk checker,
  factory overview chart, and manual chat.
- **Tests** (`tests/`) — unit tests for risk scoring and RAG retrieval.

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
