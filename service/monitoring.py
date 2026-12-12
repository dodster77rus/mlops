
"""Хранение истории прогнозирования в SQLite."""

import json
import os
import sqlite3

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
