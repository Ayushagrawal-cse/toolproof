import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from toolproof.models import TestResult


class HistoryStore:
    """Local SQLite store for saving test runs and diffing regressions."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or Path(".toolproof") / "history.db"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    agent_ref TEXT NOT NULL,
                    total INTEGER NOT NULL,
                    passed INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id INTEGER NOT NULL,
                    case_id TEXT NOT NULL,
                    passed INTEGER NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES runs(id)
                );
                """
            )

    def save_run(self, agent_ref: str, results: list[TestResult]) -> int:
        """Persist a full test run and return its run_id."""
        total = len(results)
        passed = sum(1 for r in results if r.passed)
        created_at = datetime.now(timezone.utc).isoformat()

        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO runs (created_at, agent_ref, total, passed) VALUES (?, ?, ?, ?)",
                (created_at, agent_ref, total, passed),
            )
            if cur.lastrowid is None:
                raise RuntimeError("Failed to retrieve run_id from SQLite.")
            run_id = cur.lastrowid
            conn.executemany(
                "INSERT INTO results (run_id, case_id, passed) VALUES (?, ?, ?)",
                [(run_id, r.case_id, int(r.passed)) for r in results],
            )
        return run_id

    def diff_latest_two(self) -> dict[str, Any] | None:
        """Compare the two most recent runs and return fixed/regressed test IDs."""
        with self._connect() as conn:
            runs = conn.execute(
                "SELECT id, agent_ref, total, passed FROM runs ORDER BY id DESC LIMIT 2"
            ).fetchall()
            if len(runs) < 2:
                return None

            curr, prev = runs[0], runs[1]

            prev_rows = {
                row["case_id"]: bool(row["passed"])
                for row in conn.execute(
                    "SELECT case_id, passed FROM results WHERE run_id = ?", (prev["id"],)
                ).fetchall()
            }
            curr_rows = {
                row["case_id"]: bool(row["passed"])
                for row in conn.execute(
                    "SELECT case_id, passed FROM results WHERE run_id = ?", (curr["id"],)
                ).fetchall()
            }

        shared = sorted(set(prev_rows) & set(curr_rows))
        fixed = [cid for cid in shared if not prev_rows[cid] and curr_rows[cid]]
        regressed = [cid for cid in shared if prev_rows[cid] and not curr_rows[cid]]

        prev_rate = round((prev["passed"] / prev["total"]) * 100) if prev["total"] else 0
        curr_rate = round((curr["passed"] / curr["total"]) * 100) if curr["total"] else 0

        return {
            "agent_ref": curr["agent_ref"],
            "prev_run_id": prev["id"],
            "curr_run_id": curr["id"],
            "prev_rate": prev_rate,
            "curr_rate": curr_rate,
            "fixed": fixed,
            "regressed": regressed,
        }