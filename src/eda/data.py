"""Generate a compact data-quality and exploratory summary."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

LOGGER = logging.getLogger("session-risk.eda")


def _sensor_payload_is_valid(value: Any) -> bool:
    if pd.isna(value) or not str(value).strip():
        return True
    try:
        return isinstance(json.loads(str(value)), dict)
    except (TypeError, ValueError, json.JSONDecodeError):
        return False


def build_report(input_path: Path, output_dir: Path) -> dict[str, Any]:
    data = pd.read_csv(input_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "file": str(input_path),
        "rows": int(len(data)),
        "columns": int(len(data.columns)),
        "column_names": list(data.columns),
        "duplicate_session_ids": int(data["session_id"].duplicated().sum())
        if "session_id" in data else None,
        "missing_values": {
            column: int(count)
            for column, count in data.isna().sum().items()
            if int(count) > 0
        },
    }

    if "event_ts" in data:
        parsed_ts = pd.to_datetime(data["event_ts"], utc=True, errors="coerce")
        report["invalid_timestamps"] = int(parsed_ts.isna().sum())
        valid_ts = parsed_ts.dropna()
        report["event_time_min_utc"] = valid_ts.min().isoformat() if not valid_ts.empty else None
        report["event_time_max_utc"] = valid_ts.max().isoformat() if not valid_ts.empty else None

    if "sensor_payload" in data:
        report["malformed_sensor_payloads"] = int(
            (~data["sensor_payload"].map(_sensor_payload_is_valid)).sum()
        )

    numeric_columns = data.select_dtypes(include="number").columns.tolist()
    if numeric_columns:
        data[numeric_columns].describe().transpose().to_csv(output_dir / "numeric_summary.csv")

    categorical_columns = [
        column for column in ("connection_type", "os_family", "app_build_channel")
        if column in data.columns
    ]
    report["categorical_counts"] = {
        column: {str(key): int(value) for key, value in data[column].fillna("__missing__").value_counts().items()}
        for column in categorical_columns
    }

    if "label" in data:
        counts = data["label"].value_counts(dropna=False)
        report["label_counts"] = {str(key): int(value) for key, value in counts.items()}
        report["positive_rate"] = float(pd.to_numeric(data["label"], errors="coerce").mean())
        if numeric_columns:
            data.groupby("label")[numeric_columns].mean().transpose().to_csv(
                output_dir / "numeric_means_by_label.csv"
            )

    report_path = output_dir / "eda_summary.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    LOGGER.info("EDA summary written to %s", report_path)
    LOGGER.info("Rows: %s | columns: %s", report["rows"], report["columns"])
    LOGGER.info("Missing-value columns: %s", list(report["missing_values"]))
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect the session dataset.")
    parser.add_argument("--input", type=Path, default=Path("data/raw/sessions_train.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/eda"))
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    build_report(args.input, args.output_dir)


if __name__ == "__main__":
    main()
