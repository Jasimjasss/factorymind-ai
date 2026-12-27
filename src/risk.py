"""Predictive-maintenance risk scoring for FactoryMind AI.

This module is intentionally dependency-free so the core logic can be
tested anywhere. The machine-learning model in train_model.py learns
from historical sensor data; this rule-based scorer explains, in plain
words, why a machine looks risky right now.
"""

from dataclasses import dataclass


@dataclass
class SensorReading:
    machine_id: str
    temperature_c: float
    vibration_mm_s: float
    pressure_bar: float
    runtime_hours: float


def _band(value: float, warning: float, danger: float) -> float:
    """Return 0.0 (normal) to 1.0 (danger) for one sensor value."""
    if value <= warning:
        return 0.0
    if value >= danger:
        return 1.0
    return (value - warning) / (danger - warning)


def assess(reading: SensorReading) -> dict:
    """Score one machine and explain the score.

    Returns a dict with score (0-100), level (LOW/MEDIUM/HIGH),
    human-readable reasons, and a maintenance checklist.
    """
    parts = {
        "temperature": (_band(reading.temperature_c, 70, 95), 0.30,
                        "Temperature is high, so the motor may be overheating."),
        "vibration": (_band(reading.vibration_mm_s, 4.5, 9.0), 0.35,
                      "Vibration is high, so bearings or alignment may be worn."),
        "pressure": (_band(reading.pressure_bar, 8, 12), 0.20,
                     "Pressure is high, so valves or filters may be blocked."),
        "runtime": (_band(reading.runtime_hours, 4000, 8000), 0.15,
                    "Runtime is high, so scheduled maintenance is due."),
    }

    score = round(100 * sum(level * weight for level, weight, _ in parts.values()))
    reasons = [text for level, _, text in parts.values() if level > 0]

    if score >= 60:
        level = "HIGH"
    elif score >= 30:
        level = "MEDIUM"
    else:
        level = "LOW"

    checklist = []
    if parts["temperature"][0] > 0:
        checklist.append("Check cooling fan and ventilation.")
    if parts["vibration"][0] > 0:
        checklist.append("Inspect bearings and shaft alignment.")
    if parts["pressure"][0] > 0:
        checklist.append("Check valves and clean or replace filters.")
    if parts["runtime"][0] > 0:
        checklist.append("Schedule preventive maintenance and lubrication.")
    if not checklist:
        checklist.append("No action needed. Continue normal monitoring.")

    return {
        "machine_id": reading.machine_id,
        "score": score,
        "level": level,
        "reasons": reasons or ["All sensor values are in the normal range."],
        "checklist": checklist,
    }
