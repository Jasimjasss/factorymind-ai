import unittest
from pathlib import Path

from src.rag import answer
from src.report import build_report
from src.risk import SensorReading, assess

MANUAL = Path(__file__).parent.parent / "data" / "manual.md"


class RiskTest(unittest.TestCase):
    def test_healthy_machine_is_low_risk(self):
        result = assess(SensorReading("M-01", 60, 2.5, 6.0, 1000))
        self.assertEqual(result["level"], "LOW")
        self.assertEqual(result["score"], 0)

    def test_dangerous_machine_is_high_risk(self):
        result = assess(SensorReading("M-07", 98, 9.5, 12.5, 8500))
        self.assertEqual(result["level"], "HIGH")
        self.assertGreaterEqual(result["score"], 90)
        self.assertTrue(result["checklist"])


class RagTest(unittest.TestCase):
    def test_vibration_question_finds_vibration_section(self):
        reply = answer("What should I do if vibration is high?", MANUAL)
        self.assertEqual(reply["source"], "High Vibration")

    def test_unknown_question_says_not_found(self):
        reply = answer("What is the cafeteria menu today?", MANUAL)
        self.assertIsNone(reply["source"])


class ReportTest(unittest.TestCase):
    def test_report_has_header_and_machine_row(self):
        report = build_report([assess(SensorReading("M-07", 98, 9.5, 12.5, 8500))])
        self.assertIn("machine_id,risk_score,risk_level", report)
        self.assertIn("M-07", report)
        self.assertIn("HIGH", report)


if __name__ == "__main__":
    unittest.main()
