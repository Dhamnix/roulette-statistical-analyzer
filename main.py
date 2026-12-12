"""Main entrypoint: launches the localhost Web Dashboard + Python Online ML backend."""

import argparse
from http.server import ThreadingHTTPServer
from pathlib import Path
import sqlite3
import threading
import webbrowser

from roulette_bot import (
    InteractiveRouletteAdvisor,
    LiveCycleEngine,
    OnlineRouletteLearner,
    PRNGHunter,
    SessionAuditLogger,
    SessionBacktester,
    SimulatedDataSource,
    load_spins_from_csv_dir,
    load_spins_from_db,
    print_backtest_report,
    sync_csv_logs_to_sqlite,
)
from server import BackendController, make_handler


def _warm_from_db(advisor: InteractiveRouletteAdvisor, db_path: str) -> int:
    path = Path(db_path)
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
        feats = advisor.learner.build_features(timestamp_ms=ts_ms, cycle_elapsed_sec=0.0, user_bets=[])
        _, ml_probs = advisor.learner.predict_top3(feats)
        advisor.learner.learn_from_outcome(feats, int(actual_num), ml_probs)
        advisor.history.append(int(actual_num))
    return len(rows)


def _run_web_server(host: str, port: int, db_path: str, log_dir: str, resume: bool, open_browser: bool) -> None:
    controller = BackendController(db_path=db_path, log_dir=log_dir, resume=resume)
    try:
        httpd = ThreadingHTTPServer((host, port), make_handler(controller))
    except OSError:
        # Fallback to an ephemeral free port if requested port is already in use
        httpd = ThreadingHTTPServer((host, 0), make_handler(controller))

    actual_port = httpd.server_address[1]
    url = f"http://{host}:{actual_port}"

    print("=" * 64)
    print(f"Roulette ML Web Dashboard is LIVE at: {url}")
    print(f"Session ID : {controller.logger.session_id}")
    print(f"SQLite DB  : {controller.logger.db_path}")
    print(f"CSV Log    : {controller.logger.csv_path}")
    if resume:
        print(f"Resumed    : {len(controller.advisor.history)} historical spins loaded")
    print("Press Ctrl+C to stop.")
    print("=" * 64)

    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open_new_tab(url)).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        controller.logger.close()
        httpd.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Adaptive Roulette Analyzer (Web UI + Python ML)")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port for localhost web UI (default: 8000)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open the browser.")
    parser.add_argument("--fresh", action="store_true", help="Start fresh without loading past session logs.")
    parser.add_argument("--resume", action="store_true", help="(Default) Warm-start Python ML from past logs.")
    parser.add_argument("--cli", action="store_true", help="Run in terminal interactive mode instead of Web UI.")
    parser.add_argument("--backtest", action="store_true", help="Backtest models on recorded CSV/SQLite logs.")
    parser.add_argument("--sync-db", action="store_true", help="Sync all CSV logs in logs/ into SQLite database.")
    parser.add_argument("--csv", default=None, help="[Backtest] Specific CSV log path (defaults to all logs/*.csv).")
    parser.add_argument("--simulate", action="store_true", help="Run automated 35s simulated cycle mode.")
    parser.add_argument("--cycles", type=int, default=5, help="[Simulate] Number of 35s cycles (0=infinite).")
    parser.add_argument("--time-scale", type=float, default=1.0, help="[Simulate] Time multiplier.")
    parser.add_argument(
        "--rng-mode",
        choices=["time_lcg", "time_mt", "time_xorshift", "time_sha256", "fair"],
        default="time_lcg",
        help="[Simulate] Simulated server RNG mode.",
    )
    parser.add_argument("--db-path", default="roulette_sessions.db", help="SQLite database path.")
    parser.add_argument("--log-dir", default="logs", help="Directory for CSV session logs.")
    args = parser.parse_args()

    if args.sync_db:
        stats = sync_csv_logs_to_sqlite(db_path=args.db_path, log_dir=args.log_dir)
        print(
            f"SQLite Sync Complete ({args.db_path}): "
            f"scanned {stats['filesScanned']} CSV(s), inserted {stats['insertedRows']} new row(s), "
            f"total {stats['totalRows']} cycle(s) across {stats['totalSessions']} session(s)."
        )
        return

    if args.backtest:
        spins = load_spins_from_csv_dir(log_dir=args.log_dir, csv_file=args.csv)
        if not spins:
            spins = load_spins_from_db(db_path=args.db_path)
        report = SessionBacktester(spins, starting_chips=100).run()
        print_backtest_report(report)
        return

    if not args.cli and not args.simulate:
        _run_web_server(
            host=args.host,
            port=args.port,
            db_path=args.db_path,
            log_dir=args.log_dir,
            resume=not args.fresh,
            open_browser=not args.no_browser,
        )
        return

    learner = OnlineRouletteLearner()
    prng_hunter = PRNGHunter(tolerance_ms=300, step_ms=10, min_confirmations=2)
    logger = SessionAuditLogger(db_path=args.db_path, log_dir=args.log_dir)
    print(f"Session: {logger.session_id} | DB: {logger.db_path} | CSV: {logger.csv_path}")

    if args.simulate:
        data_source = SimulatedDataSource(rng_mode=args.rng_mode, seed_offset_ms=120)
        engine = LiveCycleEngine(
            data_source=data_source,
            learner=learner,
            prng_hunter=prng_hunter,
            logger=logger,
            time_scale=args.time_scale,
        )
        engine.run(max_cycles=None if args.cycles == 0 else args.cycles)
    else:
        raw_chips = input("How many equal chips do you have? [100]: ").strip()
        start_chips = int(raw_chips) if raw_chips.isdigit() and int(raw_chips) > 0 else 100
        advisor = InteractiveRouletteAdvisor(
            learner=learner,
            prng_hunter=prng_hunter,
            logger=logger,
            total_chips=start_chips,
        )
        if not args.fresh:
            loaded = _warm_from_db(advisor, args.db_path)
            print(f"Loaded {loaded} historical spins from {args.db_path}.")
        advisor.run_interactive()


if __name__ == "__main__":
    main()
