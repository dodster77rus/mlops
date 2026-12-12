
"""Хранение истории прогнозирования в SQLite."""

import json
import os
import sqlite3
import numpy as np

from contextlib import closing
from datetime import datetime, timezone


DB_PATH = os.getenv(
    "PREDICTIONS_DB_PATH",
    "service/predictions.db",
)


def init_db():
    with closing(sqlite3.connect(DB_PATH)) as conn:
        with conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS prediction_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    model TEXT NOT NULL,
                    status TEXT NOT NULL,
                    raw_input TEXT NOT NULL,
                    features TEXT,
                    prediction INTEGER,
                    error TEXT,
                    latency_ms REAL NOT NULL
                )
            """)


def log_prediction(
    model,
    raw_input,
    features,
    prediction,
    status,
    latency_ms,
    error=None,
):
    with closing(sqlite3.connect(DB_PATH)) as conn:
        with conn:
            conn.execute(
                """
                INSERT INTO prediction_logs (
                    timestamp,
                    model,
                    status,
                    raw_input,
                    features,
                    prediction,
                    error,
                    latency_ms
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now(timezone.utc).isoformat(),
                    model,
                    status,
                    json.dumps(raw_input, ensure_ascii=False),
                    json.dumps(features, ensure_ascii=False)
                    if features is not None else None,
                    prediction,
                    error,
                    latency_ms,
                ),
            )

def get_dashboard_data(limit=100):
    with closing(sqlite3.connect(DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row

        stats_row = conn.execute("""
            SELECT
                COUNT(*) AS total,
                SUM(
                    CASE WHEN status = 'success'
                    THEN 1 ELSE 0 END
                ) AS ok_count,
                AVG(
                    CASE WHEN status = 'success'
                    THEN prediction END
                ) AS avg_price,
                AVG(latency_ms) AS avg_latency
            FROM prediction_logs
        """).fetchone()

        latencies = conn.execute("""
            SELECT latency_ms
            FROM prediction_logs
        """).fetchall()

        rows = conn.execute("""
            SELECT *
            FROM prediction_logs
            ORDER BY id DESC
            LIMIT ?
        """, (limit,)).fetchall()

    total = stats_row["total"]
    ok_count = stats_row["ok_count"] or 0
    error_count = total - ok_count

    stats = {
        "total": total,
        "ok_count": ok_count,
        "error_count": error_count,
        "error_rate": error_count / total * 100 if total else 0,
        "avg_price": stats_row["avg_price"] or 0,
        "avg_latency": stats_row["avg_latency"] or 0,
        "p95_latency": float(np.percentile(
            [row["latency_ms"] for row in latencies], 95
        )) if latencies else 0,
    }

    records = []

    for row in rows:
        record = dict(row)
        record["raw_input"] = json.loads(row["raw_input"])
        record["features"] = (
            json.loads(row["features"])
            if row["features"] else None
        )
        records.append(record)

    return records, stats
