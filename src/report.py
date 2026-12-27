"""Build a downloadable maintenance report as CSV text."""

import csv
import io


def build_report(rows: list[dict]) -> str:
    """Turn assessed machine rows into CSV text.

    Each row needs machine_id, score, level, reasons and checklist,
    which is exactly what src.risk.assess returns.
    """
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["machine_id", "risk_score", "risk_level", "reasons", "checklist"])
    for row in rows:
        writer.writerow([
            row["machine_id"],
            row["score"],
            row["level"],
            " ".join(row["reasons"]),
            " ".join(row["checklist"]),
        ])
    return output.getvalue()
