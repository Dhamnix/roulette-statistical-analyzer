"""Session & audit logger persisting cycle data to SQLite and CSV."""

import csv
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Dict
import uuid

from .models import CycleRecord, get_color


def _ensure_schema(conn: sqlite3.Connection) -> None:
    """Create normalized SQLite tables (sessions + cycle_logs + indexes)."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY,
            started_at_utc TEXT NOT NULL,
            total_cycles INTEGER NOT NULL DEFAULT 0,
            hits INTEGER NOT NULL DEFAULT 0,
            hit_rate_pct REAL NOT NULL DEFAULT 0.0
        )
        """
    )
    conn.execute(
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
            actual_color TEXT,
            hit_status TEXT NOT NULL,
            prng_algorithm TEXT,
            prng_anchor TEXT,
            prng_offset_ms INTEGER,
            model_loss REAL
        )
        """
    )
    # Migrate existing table if actual_color column is missing
    cols = {row[1] for row in conn.execute("PRAGMA table_info(cycle_logs)").fetchall()}
    if "actual_color" not in cols:
        conn.execute("ALTER TABLE cycle_logs ADD COLUMN actual_color TEXT")
        conn.execute(
            """
            UPDATE cycle_logs
            SET actual_color = CASE
                WHEN actual_number = 0 THEN 'green'
                WHEN actual_number IN (1,3,5,7,9,12,14,16,18,19,21,23,25,27,30,32,34,36) THEN 'red'
                ELSE 'black'
            END
            WHERE actual_color IS NULL
            """
        )

    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_cycle_logs_session ON cycle_logs(session_id, cycle_number)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_cycle_logs_number ON cycle_logs(actual_number)"
    )
    conn.commit()


def refresh_sessions_summary(conn: sqlite3.Connection) -> None:
    """Rebuild/update sessions summary table from cycle_logs."""
    rows = conn.execute(
        """
        SELECT
            session_id,
            MIN(bet_start_ts_ms),
            COUNT(*),
            SUM(CASE WHEN hit_status = 'HIT' THEN 1 ELSE 0 END)
        FROM cycle_logs
        GROUP BY session_id
        """
    ).fetchall()
    for sess_id, min_ts, total, hits in rows:
        dt_str = datetime.fromtimestamp((min_ts or 0) / 1000.0, tz=timezone.utc).isoformat()
        hits_val = int(hits or 0)
        rate = round((hits_val / total) * 100.0, 2) if total > 0 else 0.0
        conn.execute(
            """
            INSERT INTO sessions (session_id, started_at_utc, total_cycles, hits, hit_rate_pct)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                total_cycles = excluded.total_cycles,
                hits = excluded.hits,
                hit_rate_pct = excluded.hit_rate_pct
            """,
            (sess_id, dt_str, int(total), hits_val, rate),
        )
    conn.commit()


def sync_csv_logs_to_sqlite(db_path: str = "roulette_sessions.db", log_dir: str = "logs") -> Dict[str, int]:
    """Import any CSV rows from log_dir that are not yet present in SQLite."""
    conn = sqlite3.connect(db_path)
    _ensure_schema(conn)

    existing = {
        (row[0], int(row[1]), int(row[2]))
        for row in conn.execute(
            "SELECT session_id, cycle_number, result_ts_ms FROM cycle_logs"
        ).fetchall()
    }

    inserted = 0
    files_scanned = 0
    d = Path(log_dir)
    if d.exists():
        for csv_path in sorted(d.glob("*.csv")):
            files_scanned += 1
            with csv_path.open("r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    sess_id = (row.get("session_id") or "").strip()
                    cyc_str = (row.get("cycle_number") or "").strip()
                    res_ts_str = (row.get("result_ts_ms") or "").strip()
                    num_str = (row.get("actual_number") or "").strip()
                    if not (sess_id and cyc_str.isdigit() and num_str.isdigit()):
                        continue
                    cyc = int(cyc_str)
                    res_ts = int(res_ts_str) if res_ts_str.isdigit() else 0
                    if (sess_id, cyc, res_ts) in existing:
                        continue
                    actual_num = int(num_str)
                    bet_ts = int(row["bet_start_ts_ms"]) if (row.get("bet_start_ts_ms") or "").isdigit() else res_ts
                    spin_ts = int(row["spin_start_ts_ms"]) if (row.get("spin_start_ts_ms") or "").isdigit() else res_ts
                    loss_val = float(row["model_loss"]) if (row.get("model_loss") or "").strip() else None
                    prng_off = int(row["prng_offset_ms"]) if (row.get("prng_offset_ms") or "").lstrip("-").isdigit() else None

                    conn.execute(
                        """
                        INSERT INTO cycle_logs (
                            session_id, cycle_number, bet_start_ts_ms, spin_start_ts_ms,
                            result_ts_ms, user_bets_json, predicted_json, actual_number,
                            actual_color, hit_status, prng_algorithm, prng_anchor,
                            prng_offset_ms, model_loss
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            sess_id,
                            cyc,
                            bet_ts,
                            spin_ts,
                            res_ts,
                            row.get("user_bets_json") or "[]",
                            row.get("predicted_numbers_json") or "[]",
                            actual_num,
                            get_color(actual_num),
                            row.get("hit_status") or "MISS",
                            row.get("prng_algorithm") or None,
                            row.get("prng_anchor") or None,
                            prng_off,
                            loss_val,
                        ),
                    )
                    existing.add((sess_id, cyc, res_ts))
                    inserted += 1

    conn.commit()
    refresh_sessions_summary(conn)
    total_rows = conn.execute("SELECT COUNT(*) FROM cycle_logs").fetchone()[0]
    total_sessions = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
    conn.close()
    return {
        "filesScanned": files_scanned,
        "insertedRows": inserted,
        "totalRows": int(total_rows),
        "totalSessions": int(total_sessions),
    }


class SessionAuditLogger:
    """Creates a unique Session ID and logs every cycle to SQLite and CSV."""

    def __init__(self, db_path: str = "roulette_sessions.db", log_dir: str = "logs") -> None:
        now = datetime.now(timezone.utc)
        self.session_id = f"sess_{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        self._started_at_utc = now.isoformat()
        self.db_path = Path(db_path)
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.log_dir / f"{self.session_id}.csv"

        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        _ensure_schema(self._conn)
        self._init_csv()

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
                actual_color, hit_status, prng_algorithm, prng_anchor,
                prng_offset_ms, model_loss
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                get_color(record.actual_number),
                hit_status,
                prng_algo,
                prng_anchor,
                prng_offset,
                record.model_loss,
            ),
        )
        self._conn.commit()
        refresh_sessions_summary(self._conn)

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
