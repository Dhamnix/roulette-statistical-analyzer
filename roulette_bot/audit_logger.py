"""Session & audit logger persisting cycle data to SQLite and CSV."""

import csv
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import uuid

from .models import CycleRecord


class SessionAuditLogger:
    """Creates a unique Session ID and logs every cycle to SQLite and CSV."""

    def __init__(self, db_path: str = "roulette_sessions.db", log_dir: str = "logs") -> None:
        now = datetime.now(timezone.utc)
        self.session_id = f"sess_{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        self.db_path = Path(db_path)
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.log_dir / f"{self.session_id}.csv"

        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._init_db()
        self._init_csv()

    def _init_db(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS cycle_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                cycle_number INTEGER NOT NULL,
                bet_start_ts_ms INTEGER NOT NULL,
                spin_start_ts_ms INTEGER NOT NULL,
                result_ts_ms INTEGER NOT NULL,
                user_bets_json TEXT NOT NULL,
                predicted_json TEXT NOT NULL,
                actual_number INTEGER NOT NULL,
                hit_status TEXT NOT NULL,
                prng_algorithm TEXT,
                prng_anchor TEXT,
                prng_offset_ms INTEGER,
                model_loss REAL
            )
            """
        )
        self._conn.commit()

    def _init_csv(self) -> None:
        with self.csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "session_id",
                "cycle_number",
                "bet_start_ts_ms",
                "spin_start_ts_ms",
                "result_ts_ms",
                "user_bets_json",
                "predicted_numbers_json",
                "actual_number",
                "hit_status",
                "prng_algorithm",
                "prng_anchor",
                "prng_offset_ms",
                "model_loss",
            ])

    def log_cycle(self, record: CycleRecord) -> None:
        """Persist a completed CycleRecord to both SQLite and CSV."""
        bets_json = json.dumps([asdict(b) for b in record.user_bets])
        preds_json = json.dumps([asdict(p) for p in record.predicted_numbers])
        hit_status = "HIT" if record.is_hit else "MISS"
        prng_algo = record.prng_match.algorithm if record.prng_match else None
        prng_anchor = record.prng_match.anchor_name if record.prng_match else None
        prng_offset = record.prng_match.offset_ms if record.prng_match else None

        self._conn.execute(
            """
            INSERT INTO cycle_logs (
                session_id, cycle_number, bet_start_ts_ms, spin_start_ts_ms,
                result_ts_ms, user_bets_json, predicted_json, actual_number,
                hit_status, prng_algorithm, prng_anchor, prng_offset_ms, model_loss
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.session_id,
                record.cycle_number,
                record.bet_start_ts_ms,
                record.spin_start_ts_ms,
                record.result_ts_ms,
                bets_json,
                preds_json,
                record.actual_number,
                hit_status,
                prng_algo,
                prng_anchor,
                prng_offset,
                record.model_loss,
            ),
        )
        self._conn.commit()

        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                record.session_id,
                record.cycle_number,
                record.bet_start_ts_ms,
                record.spin_start_ts_ms,
                record.result_ts_ms,
                bets_json,
                preds_json,
                record.actual_number,
                hit_status,
                prng_algo or "",
                prng_anchor or "",
                prng_offset if prng_offset is not None else "",
                round(record.model_loss, 5) if record.model_loss is not None else "",
            ])

    def close(self) -> None:
        self._conn.close()
