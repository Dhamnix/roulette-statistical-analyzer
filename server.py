"""Lightweight HTTP server connecting the Python Online ML & Ensemble backend to index.html."""

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from typing import Any, Dict

import numpy as np

from roulette_bot import (
    InteractiveRouletteAdvisor,
    OnlineRouletteLearner,
    PRNGHunter,
    SessionAuditLogger,
    UserBet,
)
from roulette_bot.models import get_color, get_dozen, get_parity

BASE_DIR = Path(__file__).resolve().parent
INDEX_PATH = BASE_DIR / "index.html"


class BackendController:
    """Thread-safe controller wrapping InteractiveRouletteAdvisor for HTTP requests."""

    def __init__(self, db_path: str = "roulette_sessions.db", log_dir: str = "logs", resume: bool = False) -> None:
        self.db_path = db_path
        self.log_dir = log_dir
        self._lock = threading.Lock()
        self._cycle_counter = 1
        self._last_loss: float | None = None
        self._last_prng: str | None = None
        self._live_bets: list[UserBet] = []
        self._init_session()
        if resume:
            self._warm_from_db()

    def _init_session(self) -> None:
        self.learner = OnlineRouletteLearner()
        self.prng_hunter = PRNGHunter(tolerance_ms=300, step_ms=10, min_confirmations=3)
        self.logger = SessionAuditLogger(db_path=self.db_path, log_dir=self.log_dir)
        self.advisor = InteractiveRouletteAdvisor(
            learner=self.learner,
            prng_hunter=self.prng_hunter,
            logger=self.logger,
        )

    def _warm_from_db(self) -> int:
        import sqlite3
        path = Path(self.db_path)
        if not path.exists():
            return 0
        conn = sqlite3.connect(str(path))
        try:
            rows = conn.execute(
                "SELECT actual_number, result_ts_ms FROM cycle_logs ORDER BY id ASC"
            ).fetchall()
        except sqlite3.OperationalError:
            return 0
        finally:
            conn.close()

        for actual_num, ts_ms in rows:
            feats = self.learner.build_features(timestamp_ms=ts_ms, cycle_elapsed_sec=0.0, user_bets=[])
            _, ml_probs = self.learner.predict_top3(feats)
            self.learner.learn_from_outcome(feats, int(actual_num), ml_probs)
            self.advisor.history.append(int(actual_num))
        self._cycle_counter = len(rows) + 1
        return len(rows)

    def _build_state_payload(self) -> Dict[str, Any]:
        pred = self.advisor.predict_next(user_bets=self._live_bets)
        probs = pred["probs"]
        outside_ranked = pred["outside_ranked"]
        leader = pred["leader"]
        history = list(self.advisor.history)
        n = len(history)

        outside_map = {b["key"]: b["prob"] for b in outside_ranked}

        top4_idx = np.argsort(probs)[::-1][:4]
        br_stats = self.advisor.get_bankroll_stats()
        cur_chips = br_stats["chips"]
        stop_loss_hit = br_stats["betsPlaced"] >= 5 and br_stats["roiPct"] <= self.advisor.MAX_SESSION_LOSS_PCT
        p0_num = 1.0 / 37.0
        se_num = ((p0_num * (1.0 - p0_num)) / max(1, n)) ** 0.5
        top4 = []
        for idx in top4_idx:
            num = int(idx)
            p_num = float(probs[num])
            ev_num = p_num * 36.0 - 1.0
            ev_num_pct = ev_num * 100.0
            z_num = (p_num - p0_num) / se_num if n > 0 and se_num > 0 else 0.0
            if (
                n >= self.advisor.MIN_SPINS_FOR_BET
                and ev_num >= self.advisor.MIN_EV_EDGE
                and z_num >= self.advisor.MIN_Z_SCORE
                and not stop_loss_hit
                and cur_chips > 0
            ):
                kelly_num = min(0.03, (ev_num / 35.0) * 0.25)
                num_chips = max(1, min(cur_chips, int(round(cur_chips * kelly_num))))
            else:
                num_chips = 0
            top4.append({
                "num": num,
                "prob": p_num,
                "evPct": round(ev_num_pct, 1),
                "zScore": round(z_num, 2),
                "chips": num_chips,
                "color": get_color(num),
                "tag": f"Put {num_chips} chip{'s' if num_chips != 1 else ''}" if num_chips > 0 else ("0 chips" if n > 0 else "Baseline"),
            })

        # Compute simple RNG deviation tier on current history
        rng_tier = "normal"
        rng_label = "Random / Normal"
        if n >= 15:
            c_red = sum(1 for x in history if get_color(x) == "red")
            c_blk = sum(1 for x in history if get_color(x) == "black")
            c_grn = n - c_red - c_blk
            chi_color = (
                ((c_red - n * 18 / 37) ** 2) / (n * 18 / 37)
                + ((c_blk - n * 18 / 37) ** 2) / (n * 18 / 37)
                + ((c_grn - n * 1 / 37) ** 2) / (n * 1 / 37)
            )
            d_counts = [sum(1 for x in history if get_dozen(x) == d) for d in (1, 2, 3)]
            chi_dozen = sum(((c - n * 12 / 37) ** 2) / (n * 12 / 37) for c in d_counts)
            if self._last_prng or chi_color > 9.2 or chi_dozen > 11.3:
                rng_tier = "broken"
                rng_label = "Strong Pattern / Broken RNG"
            elif chi_color > 5.0 or chi_dozen > 6.5:
                rng_tier = "slight"
                rng_label = "Slight Bias Detected"

        return {
            "backend": "python-ml",
            "sessionId": self.logger.session_id,
            "N": n,
            "history": history,
            "outside": outside_map,
            "rankedBets": outside_ranked,
            "shouldSkip": pred["should_skip"],
            "skipReason": pred["skip_reason"],
            "wheelZone": pred["wheel_zone"],
            "insideCombo": pred["inside_combo"],
            "betPortfolio": pred["portfolio"],
            "bankroll": br_stats,
            "totalChips": self.advisor.total_chips,
            "top4": top4,
            "rngTier": rng_tier,
            "rngLabel": rng_label,
            "activeLeader": leader,
            "mlLoss": self._last_loss,
            "driftDetected": self.learner.drift_detected,
            "prngMatch": self._last_prng,
        }

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            return self._build_state_payload()

    def add_spin(self, number: int, ts_ms: int | None = None) -> Dict[str, Any]:
        with self._lock:
            pred = self.advisor.predict_next(now_ms=ts_ms, user_bets=self._live_bets)
            self.advisor.record_outcome(number, pred, self._cycle_counter)
            self._live_bets.clear()
            self._cycle_counter += 1
            self._last_loss = self.learner.loss_history[-1] if self.learner.loss_history else None
            self._last_prng = self.advisor.last_prng_match_str
            return self._build_state_payload()

    def push_live_event(self, event: Dict[str, Any]) -> Dict[str, Any]:
        ev_type = str(event.get("type", "")).lower()
        if ev_type == "bet":
            with self._lock:
                self._live_bets.append(
                    UserBet(
                        user_id=str(event.get("user_id", "anon")),
                        number=int(event["number"]),
                        timestamp_ms=int(event.get("timestamp_ms") or 0),
                    )
                )
                return {"ok": True, "bufferedBets": len(self._live_bets)}
        if ev_type == "result":
            num = int(event["number"])
            ts_ms = int(event["timestamp_ms"]) if event.get("timestamp_ms") else None
            return self.add_spin(num, ts_ms=ts_ms)
        raise ValueError("Unsupported live_event type; expected 'bet' or 'result'")

    def undo(self) -> Dict[str, Any]:
        with self._lock:
            self.advisor.undo_last()
            return self._build_state_payload()

    def set_chips(self, chips: int) -> Dict[str, Any]:
        with self._lock:
            self.advisor.set_total_chips(chips)
            return self._build_state_payload()

    def clear(self) -> Dict[str, Any]:
        with self._lock:
            kept_chips = self.advisor.total_chips
            self.logger.close()
            self._cycle_counter = 1
            self._last_loss = None
            self._last_prng = None
            self._init_session()
            self.advisor.set_total_chips(kept_chips)
            return self._build_state_payload()


def make_handler(controller: BackendController):
    class RouletteHandler(BaseHTTPRequestHandler):
        def _send_json(self, payload: Dict[str, Any], status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                html = INDEX_PATH.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if self.path == "/api/state":
                self._send_json(controller.get_state())
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

        def do_POST(self) -> None:
            if self.path == "/api/spin":
                try:
                    data = self._read_json()
                    num = int(data["number"])
                    if not (0 <= num <= 36):
                        raise ValueError("Number must be 0..36")
                except (KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return
                self._send_json(controller.add_spin(num))
                return

            if self.path == "/api/undo":
                self._send_json(controller.undo())
                return

            if self.path == "/api/chips":
                try:
                    data = self._read_json()
                    chips = int(data["chips"])
                    if chips < 1 or chips > 1000000:
                        raise ValueError("Chips must be between 1 and 1,000,000")
                except (KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return
                self._send_json(controller.set_chips(chips))
                return

            if self.path == "/api/live_event":
                try:
                    data = self._read_json()
                    res = controller.push_live_event(data)
                except (KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
                    self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return
                self._send_json(res)
                return

            if self.path == "/api/clear":
                self._send_json(controller.clear())
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

        def log_message(self, format: str, *args: Any) -> None:
            # Keep terminal output clean
            return

    return RouletteHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Web UI + Python ML Server for Roulette Analyzer")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on (default: 8000)")
    parser.add_argument("--db-path", default="roulette_sessions.db", help="SQLite database path.")
    parser.add_argument("--log-dir", default="logs", help="CSV session logs directory.")
    args = parser.parse_args()

    controller = BackendController(db_path=args.db_path, log_dir=args.log_dir)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(controller))
    print(f"Roulette ML Web Dashboard running at: http://{args.host}:{args.port}")
    print(f"Session ID: {controller.logger.session_id} | Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
    finally:
        controller.logger.close()
        server.server_close()


if __name__ == "__main__":
    main()
