# Interview Guide — FactoryMind AI

## One-line explanation
"My project predicts machine failure from sensor data before breakdown,
explains why the risk is high, and uses a RAG assistant to answer
maintenance questions from the machine manual."

## Problem statement
Factories lose production when a machine breaks down suddenly. Sensor
data exists, but the failure is not predicted early, and finding the
fix in a large manual takes time.

## How it works
1. Sensor data comes in: temperature, vibration, pressure, runtime.
2. The risk scorer converts each value into a danger level and combines
   them with weights into a 0-100 score.
3. The Random Forest model learns failure patterns from historical
   sensor data and predicts failure probability.
4. The dashboard shows risk, reasons, and a maintenance checklist.
5. The RAG assistant retrieves the matching manual section and answers
   with that section as the source, instead of guessing.

## Key definitions
- **Predictive maintenance:** fixing a machine before it breaks, using data.
- **Random Forest:** many decision trees voting together for one prediction.
- **RAG:** Retrieval-Augmented Generation — retrieve the relevant document
  part first, then answer from it.
- **Feature importance:** which input influenced the model prediction most.
- **Precision:** of the machines flagged as failing, how many truly fail.
- **Recall:** of the machines that truly fail, how many we caught.

## Honest status
Phase 1 is built and tested: risk scoring, ML training script, local
RAG retrieval, dashboard, and unit tests. Phase 2 (embeddings RAG with
an LLM, live sensors, deployment) is planned, not yet built.
